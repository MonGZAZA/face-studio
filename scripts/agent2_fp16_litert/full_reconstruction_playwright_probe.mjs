import { chromium } from 'playwright';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

const root = process.cwd();
const modelPath = resolve(root, 'public/models/glr_head_small_fp16.tflite');
const modelSha256 = createHash('sha256').update(readFileSync(modelPath)).digest('hex');
const manifestPath = resolve(root, 'research-data/realdenseface-face-studio-landmarks.json');
const manifestBytes = readFileSync(manifestPath);
const sourceManifestSha256 = createHash('sha256').update(manifestBytes).digest('hex');
const manifest = JSON.parse(manifestBytes.toString('utf8'));
const subject = manifest.rows.find((row) => row.detected)?.subject;
const rows = manifest.rows
  .filter((row) => row.detected && row.subject === subject)
  .sort((a, b) => a.view - b.view)
  .slice(0, 5)
  .map((row, slot) => ({
    ...row,
    slot,
    // The manifest stores no pose metadata. These are the guided five-slot pose labels used
    // only by scan selection/prior routing; fuseShape estimates poses from the landmark geometry.
    yawDeg: [-40, -20, 0, 20, 40][slot],
    pitchDeg: 0,
    rollDeg: 0,
    timestamp: slot * 500,
    image: readFileSync(resolve(root, 'research-data/realdenseface-av256-validation/captures', String(row.subject), `${row.view}.png`)).toString('base64'),
  }));
if (rows.length !== 5) throw new Error(`Expected five detected views for subject ${subject}, got ${rows.length}`);

const browser = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=swiftshader'] });
const page = await browser.newPage();
page.setDefaultTimeout(120_000);
const workerEvents = [];
page.on('pageerror', (error) => workerEvents.push(`pageerror: ${error.message}`));
page.on('requestfailed', (request) => workerEvents.push(`requestfailed: ${request.url()} ${request.failure()?.errorText}`));
await page.goto('http://127.0.0.1:5189/scripts/agent2_fp16_litert/browser_harness/minimal.html?engine=cgf-net-v10', { waitUntil: 'domcontentloaded' });

try {
  const result = await page.evaluate(async ({ capturedRows, digest }) => {
    const [{ GlrLiteRtWorkerClient }, { reconstructOffThread }] = await Promise.all([
      import('/src/reconstruct/glrLiteRtWorkerClient.ts'),
      import('/src/reconstruct/runReconstruct.ts'),
    ]);
    const views = [];
    const rgbaSlots = [];
    for (const row of capturedRows) {
      const bytes = Uint8Array.from(atob(row.image), (char) => char.charCodeAt(0));
      const bitmap = await createImageBitmap(new Blob([bytes], { type: 'image/png' }));
      const canvas = document.createElement('canvas');
      canvas.width = row.width;
      canvas.height = row.height;
      const context = canvas.getContext('2d', { willReadFrequently: true });
      if (!context) throw new Error('Could not create capture canvas context');
      context.drawImage(bitmap, 0, 0);
      bitmap.close();
      const image = context.getImageData(0, 0, row.width, row.height);
      const rgba = new Uint8Array(image.data.buffer.slice(0));
      rgbaSlots.push(rgba);
      views.push({
        id: `subject-${row.subject}-view-${row.view}`,
        image: { width: row.width, height: row.height, data: image.data },
        landmarks: Float32Array.from(row.landmarks.flat()),
        transform: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
        yawDeg: row.yawDeg,
        pitchDeg: row.pitchDeg,
        rollDeg: row.rollDeg,
        sharpness: 100,
        brightness: 128,
        timestamp: row.timestamp,
      });
    }
    const scan = { views, frontalIndex: 2, source: 'scan' };
    const runs = [];
    for (let trial = 0; trial < 3; trial += 1) {
      const client = new GlrLiteRtWorkerClient({
        wasmPath: '/litert/wasm/',
        modelUrl: '/models/glr_head_small_fp16.tflite',
        modelSha256: digest,
        backend: 'wasm',
        wasmThreads: true,
        numThreads: 4,
      });
      const initStart = performance.now();
      await client.ready;
      const initMs = performance.now() - initStart;
      const warmupMs = await client.warmup();
      const slots = [];
      for (let slot = 0; slot < capturedRows.length; slot += 1) {
        const row = capturedRows[slot];
        const points = row.landmarks.slice(0, 468).flatMap((point) => [point[0] * row.width, point[1] * row.height]);
        slots.push(client.onPhotoSlotCaptured(slot, rgbaSlots[slot], row.width, row.height, points));
        if (slot < capturedRows.length - 1) await new Promise((resolvePromise) => setTimeout(resolvePromise, 500));
      }
      const afterPhoto5 = performance.now();
      const slotResults = await Promise.all(slots);
      const glrQueueWaitMs = performance.now() - afterPhoto5;
      const reconstructStart = performance.now();
      const reconstructionProgress = [];
      const model = await reconstructOffThread(scan, (stage, fraction) => {
        reconstructionProgress.push({ stage, fraction, elapsedMs: performance.now() - reconstructStart });
      });
      const reconstructWorkerMs = performance.now() - reconstructStart;
      const stageBounds = {};
      for (const event of reconstructionProgress) {
        const bounds = stageBounds[event.stage] ??= { firstMs: event.elapsedMs, lastMs: event.elapsedMs };
        bounds.lastMs = event.elapsedMs;
      }
      const reconstructionStageMs = Object.fromEntries(Object.entries(stageBounds).map(([stage, bounds]) => [stage, bounds.lastMs - bounds.firstMs]));
      const totalAfterPhoto5Ms = performance.now() - afterPhoto5;
      client.dispose();
      runs.push({
        trial: trial + 1,
        initMs,
        warmupMs,
        glrSlotInferenceMs: slotResults.map((entry) => entry.inferenceMs),
        glrQueueWaitMs,
        reconstructWorkerMs,
        reconstructionStageMs,
        reconstructionProgress,
        totalAfterPhoto5Ms,
        result: {
          source: model.source,
          vertexCount: model.positions.length / 3,
          textureWidth: model.texture.width,
          textureHeight: model.texture.height,
          viewsUsed: model.stats.viewsUsed,
          engine: model.stats.engine ?? 'baseline',
          finitePositions: model.positions.every(Number.isFinite),
        },
      });
    }
    return {
      subject: capturedRows[0].subject,
      slots: capturedRows.length,
      crossOriginIsolated: self.crossOriginIsolated,
      hardwareConcurrency: navigator.hardwareConcurrency,
      runs,
    };
  }, { capturedRows: rows, digest: modelSha256 });

  const times = result.runs.map((run) => run.totalAfterPhoto5Ms).sort((a, b) => a - b);
  const artifact = {
    measuredUtc: new Date().toISOString(),
    modelSha256,
    sourceManifestSha256,
    dataset: 'local RealDenseFace cached five-view subject; photos and landmarks never leave this machine',
    imageRows: rows.map(({ subject: rowSubject, view, sha256, width, height }) => ({ subject: rowSubject, view, sha256, width, height })),
    poseLabels: 'guided slot labels [-40,-20,0,20,40] degrees; pose is estimated by production fusion from landmarks; source manifest has no pose fields',
    backend: 'LiteRT XNNPACK WASM, four threads; reconstruction worker uses default CGF-Net v11.2 production selection',
    fullTextureBake: true,
    repetitions: result.runs.length,
    afterPhoto5TotalP50Ms: times[Math.floor(times.length / 2)],
    afterPhoto5MaxMs: times[times.length - 1],
    ...result,
    workerEvents,
  };
  const output = resolve(root, 'artifacts/agent2_fp16_litert/full_reconstruction_playwright_metrics.json');
  writeFileSync(output, `${JSON.stringify(artifact, null, 2)}\n`);
  console.log(JSON.stringify({ output, ...artifact }, null, 2));
} finally {
  await browser.close();
}
