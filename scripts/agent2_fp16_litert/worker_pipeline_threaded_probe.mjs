import { chromium } from 'playwright';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

const root = process.cwd();
const modelPath = resolve(root, 'public/models/glr_head_small_fp16.tflite');
const modelSha256 = createHash('sha256').update(readFileSync(modelPath)).digest('hex');
const wasmThreads = process.env.GLR_WASM_THREADS !== '0';
const numThreads = wasmThreads ? 4 : 1;
const manifest = JSON.parse(readFileSync(resolve(root, 'research-data/realdenseface-face-studio-landmarks.json'), 'utf8'));
const rows = manifest.rows.filter((row) => row.detected).slice(0, 5).map((row) => ({
  ...row,
  image: readFileSync(resolve(root, 'research-data/realdenseface-av256-validation/captures', String(row.subject), `${row.view}.png`)).toString('base64'),
}));

const browser = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=swiftshader'] });
const page = await browser.newPage();
page.setDefaultTimeout(90_000);
const workerEvents = [];
page.on('console', (message) => workerEvents.push(`${message.type()}: ${message.text()}`));
page.on('pageerror', (error) => workerEvents.push(`pageerror: ${error.message}`));
page.on('requestfailed', (request) => workerEvents.push(`requestfailed: ${request.url()} ${request.failure()?.errorText}`));
await page.goto('http://127.0.0.1:5189/scripts/agent2_fp16_litert/browser_harness/minimal.html', { waitUntil: 'domcontentloaded' });

try {
  const result = await page.evaluate(async ({ capturedRows, digest, wasmThreads, numThreads }) => {
    const { GlrLiteRtWorkerClient } = await import('/src/reconstruct/glrLiteRtWorkerClient.ts');
    const client = new GlrLiteRtWorkerClient({
      wasmPath: '/litert/wasm/',
      modelUrl: '/models/glr_head_small_fp16.tflite',
      modelSha256: digest,
      backend: 'wasm',
      wasmThreads,
      numThreads,
    });
    const workerMessages = [];
    client.worker.addEventListener('message', (event) => {
      const message = event.data;
      workerMessages.push({
        type: message.type,
        id: message.id,
        slot: message.slot,
        backend: message.backend ?? message.result?.backend,
        landmarkCount: message.result?.count,
        error: message.message,
      });
    });
    client.worker.addEventListener('error', (event) => workerMessages.push({ type: 'worker-error', message: event.message }));
    const initStart = performance.now();
    const readyResult = await Promise.race([
      client.ready.then(() => ({ ok: true })),
      new Promise((resolvePromise) => setTimeout(() => resolvePromise({ ok: false, error: 'worker init timed out after 45000 ms' }), 45_000)),
    ]);
    const initMs = performance.now() - initStart;
    if (!readyResult.ok) {
      client.dispose();
      return { ready: false, initMs, error: readyResult.error, workerMessages, wasmThreads, numThreads, crossOriginIsolated: self.crossOriginIsolated, hardwareConcurrency: navigator.hardwareConcurrency };
    }
    const warmStart = performance.now();
    const warmupMs = await client.warmup();
    const warmWallMs = performance.now() - warmStart;
    const submitted = [];
    let afterPhoto5 = 0;

    for (let slot = 0; slot < capturedRows.length; slot += 1) {
      const row = capturedRows[slot];
      const bytes = Uint8Array.from(atob(row.image), (char) => char.charCodeAt(0));
      const bitmap = await createImageBitmap(new Blob([bytes], { type: 'image/png' }));
      const canvas = document.createElement('canvas');
      canvas.width = row.width;
      canvas.height = row.height;
      const context = canvas.getContext('2d', { willReadFrequently: true });
      if (!context) throw new Error('Could not create capture canvas context');
      context.drawImage(bitmap, 0, 0);
      bitmap.close();
      const rgba = context.getImageData(0, 0, row.width, row.height).data;
      const points = row.landmarks.slice(0, 468).flatMap((point) => [point[0] * row.width, point[1] * row.height]);
      submitted.push(client.onPhotoSlotCaptured(slot, rgba, row.width, row.height, points));
      if (slot < capturedRows.length - 1) await new Promise((resolvePromise) => setTimeout(resolvePromise, 500));
      else afterPhoto5 = performance.now();
    }

    const all = await Promise.all(submitted);
    const afterPhoto5WaitMs = performance.now() - afterPhoto5;
    client.dispose();
    return {
      backend: all[0]?.backend,
      initMs,
      warmupMs,
      warmWallMs,
      slots: all.length,
      perSlotInferenceMs: all.map((entry) => entry.inferenceMs),
      postPhoto5WaitMs: afterPhoto5WaitMs,
      simulatedCaptureSpacingMs: 500,
      wasmThreads,
      numThreads,
      crossOriginIsolated: self.crossOriginIsolated,
      hardwareConcurrency: navigator.hardwareConcurrency,
      workerMessages,
    };
  }, { capturedRows: rows, digest: modelSha256, wasmThreads, numThreads });

  const artifact = { measuredUtc: new Date().toISOString(), fiveRealImageSlots: true, backgroundWorker: true, modelSha256, ...result, workerEvents };
  const outputName = wasmThreads ? 'worker_pipeline_threaded_metrics.json' : 'worker_pipeline_singlethread_metrics.json';
  const output = resolve(root, 'artifacts/agent2_fp16_litert', outputName);
  writeFileSync(output, `${JSON.stringify(artifact, null, 2)}\n`);
  console.log(JSON.stringify({ output, ...artifact }, null, 2));
} finally {
  await browser.close();
}
