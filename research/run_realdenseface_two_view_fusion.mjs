/** Fuse a fixed pair of RealDenseFace views with Face Studio's current mesh code. */
import { createServer } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const root = resolve('research-data');
const specs = [
  { split: 'train', capture: 'realdenseface-two-view-train', original: 'realdenseface-av256-train-all',
    landmarks: 'realdenseface-train-face-studio-landmarks.json', refs: 'realdenseface-av256-train/reference-ratios.json' },
  { split: 'validation', capture: 'realdenseface-two-view-validation', original: 'realdenseface-av256-validation-all',
    landmarks: 'realdenseface-face-studio-landmarks.json', refs: 'realdenseface-av256-validation/reference-ratios.json' },
];
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { thaiProfilePrior, THIN_PRIOR_DEPTH } = await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const { LM } = await server.ssrLoadModule('/src/core/landmarks.ts');
  const measure = points => {
    const d = (a, b) => Math.hypot(points[a * 3] - points[b * 3], points[a * 3 + 1] - points[b * 3 + 1], points[a * 3 + 2] - points[b * 3 + 2]);
    const width = d(LM.alaRight, LM.alaLeft), eye = d(LM.eyeInnerRight, LM.eyeInnerLeft);
    const length = d(LM.noseBridgeTop, LM.noseTipLower), height = d(LM.noseBridgeTop, LM.subnasale);
    const depth = Math.abs(points[LM.noseTipLower * 3 + 2] - points[LM.noseBridgeTop * 3 + 2]);
    return { alarWidthCm: width, innerCanthalDistanceCm: eye, noseWidthOverInnerCanthal: width / eye,
      noseLengthCm: length, noseLengthOverInnerCanthal: length / eye,
      nasalHeightCm: height, nasalHeightOverInnerCanthal: height / eye,
      noseDepthCm: depth, noseDepthOverInnerCanthal: depth / eye };
  };
  const datasets = {};
  for (const spec of specs) {
    const runDir = resolve(root, `dense-benchmark/uvfacefusion/${spec.capture}-all`);
    const runBytes = await readFile(resolve(runDir, 'inputs.json'));
    const run = JSON.parse(runBytes);
    if (run.view_count !== 2) throw new Error(`${spec.split}: UVFaceFusion run is not two-view`);
    const cap = JSON.parse(await readFile(resolve(root, spec.capture, 'input-manifest.json'), 'utf8'));
    const orig = JSON.parse(await readFile(resolve(root, 'dense-benchmark/uvfacefusion', spec.original, 'inputs.json'), 'utf8'));
    const originalHash = new Map(orig.input_images.map(([s, v, h]) => [`${s}/${v}`, h]));
    const selected = new Map(cap.rows.map(row => [row.subject, row.photos]));
    const actual = new Map(run.input_images.map(([s, v, h]) => [`${s}/${v}`, h]));
    const detector = JSON.parse(await readFile(resolve(root, spec.landmarks), 'utf8'));
    const targetData = JSON.parse(await readFile(resolve(root, 'realdenseface-shape-correction-targets.json'), 'utf8'));
    const allowedSubjects = new Set(targetData.datasets[spec.split].rows.map(row => Number(row.subject)));
    const expectedDetectorManifest = hash(await readFile(resolve(root, 'dense-benchmark/uvfacefusion', spec.original, 'inputs.json')));
    if (detector.inputManifestSha256 !== expectedDetectorManifest) throw new Error(`${spec.split}: detector replay does not match original frozen inputs`);
    const bySubject = new Map();
    for (const row of detector.rows) {
      if (!allowedSubjects.has(row.subject) || ![0, 4].includes(row.view)) continue;
      const expected = originalHash.get(`${row.subject}/${row.view}`);
      if (!row.detected || row.sha256 !== expected) throw new Error(`${spec.split}: detector/image hash mismatch ${row.subject}/${row.view}`);
      const views = bySubject.get(row.subject) ?? [];
      views.push(row); bySubject.set(row.subject, views);
    }
    const references = JSON.parse(await readFile(resolve(root, spec.refs), 'utf8')).subjects;
    const rows = [];
    for (const [subject, viewsUnsorted] of [...bySubject].sort((a, b) => a[0] - b[0])) {
      const views = viewsUnsorted.sort((a, b) => a.view - b.view);
      if (views.length !== 2) continue;
      const capRows = selected.get(subject);
      if (!capRows || capRows.map(p => p.originalView).join(',') !== '0,4') throw new Error(`${spec.split}: unexpected selected views for ${subject}`);
      for (let i = 0; i < 2; i++) {
        if (actual.get(`${subject}/${i}`) !== capRows[i].sha256 || capRows[i].sha256 !== views[i].sha256) throw new Error(`${spec.split}: two-view UV/Face Studio input mismatch for ${subject}/${i}`);
      }
      const ref = references[String(subject)];
      if (!ref) throw new Error(`${spec.split}: missing scan anchor reference for ${subject}`);
      const observations = views.map((row, i) => ({ landmarks: Float32Array.from(row.landmarks.flat()), width: row.width,
        height: row.height, weight: i === 0 ? 1.5 : 1 }));
      const result = fuseShape(observations, { perspective: false, priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH });
      rows.push({ subject, sourceSubject: ref.source_subject, sourceFrame: ref.source_frame,
        referencePointsWorld: ref.reference_points_world, referenceRatio: ref.ratio,
        originalViews: [0, 4], inputSha256: capRows.map(row => row.sha256), positionsCm: Array.from(result.positions),
        measurements: measure(result.positions), views: 2 });
    }
    datasets[spec.split] = { subjects: rows.length, sourceRunInputsSha256: hash(runBytes), rows };
  }
  if (datasets.train.subjects !== 232 || datasets.validation.subjects !== 11) throw new Error(`Unexpected two-view complete-subject intersection: train=${datasets.train.subjects}, validation=${datasets.validation.subjects}`);
  const output = { dataset: 'RealDenseFace-Ava256', protocol: 'Fixed original images 0 and 4 per identity; Face Studio current fusion/prior; no scan data in fusion. Scan anchors and surfaces are used only for correction supervision and evaluation.',
    viewCount: 2, datasets };
  const out = resolve(root, 'realdenseface-two-view-shape-inputs.json');
  await writeFile(out, JSON.stringify(output) + '\n');
  console.log(JSON.stringify({ output: out, train: datasets.train.subjects, validation: datasets.validation.subjects }, null, 2));
} finally { await server.close(); }
