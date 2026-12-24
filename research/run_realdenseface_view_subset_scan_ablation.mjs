/** Re-fuse every >=2-view subset with identical landmarks and the production prior. */
import { createServer } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const root = resolve('research-data');
const digest = b => createHash('sha256').update(b).digest('hex');
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { thaiProfilePrior, THIN_PRIOR_DEPTH } = await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const targetBytes = await readFile(resolve(root, 'realdenseface-shape-correction-targets.json'));
  const targets = JSON.parse(targetBytes);
  const targetSets = {};
  for (const split of ['train', 'validation']) {
    targetSets[split] = new Map(targets.datasets[split].rows.map(row => [Number(row.subject), row]));
  }
  const subsets = [];
  for (let mask = 1; mask < 32; mask++) {
    const views = Array.from({ length: 5 }, (_, i) => i).filter(i => mask & (1 << i));
    if (views.length >= 2) subsets.push({ id: views.join('-'), views });
  }
  const rows = { train: [], validation: [] };
  const manifestHashes = {};
  for (const split of ['train', 'validation']) {
    const inputName = split === 'train' ? 'realdenseface-av256-train-all' : 'realdenseface-av256-validation-all';
    const landmarkName = split === 'train' ? 'realdenseface-train-face-studio-landmarks.json' : 'realdenseface-face-studio-landmarks.json';
    const inputBytes = await readFile(resolve(root, `dense-benchmark/uvfacefusion/${inputName}/inputs.json`));
    const landmarks = JSON.parse(await readFile(resolve(root, landmarkName), 'utf8'));
    if (landmarks.inputManifestSha256 !== digest(inputBytes)) throw new Error(`${split}: detector replay does not match frozen five-view input manifest`);
    manifestHashes[split] = landmarks.inputManifestSha256;
    const inputs = JSON.parse(inputBytes);
    const imageHashes = new Map(inputs.input_images.map(([subject, view, hash]) => [`${subject}/${view}`, hash]));
    const grouped = new Map();
    for (const row of landmarks.rows) {
      const expected = imageHashes.get(`${row.subject}/${row.view}`);
      if (!expected || expected !== row.sha256) throw new Error(`${split}: detector/image hash mismatch ${row.subject}/${row.view}`);
      if (!row.detected || row.landmarks.length < 468) continue;
      const list = grouped.get(Number(row.subject)) ?? [];
      list.push(row); grouped.set(Number(row.subject), list);
    }
    for (const [subject, target] of [...targetSets[split]].sort((a, b) => a[0] - b[0])) {
      const available = (grouped.get(subject) ?? []).sort((a, b) => a.view - b.view);
      if (available.length !== 5) throw new Error(`${split}/${subject}: expected five valid detector views, got ${available.length}`);
      const byView = new Map(available.map(v => [v.view, v]));
      const predictions = [];
      for (const subset of subsets) {
        const observations = subset.views.map(view => {
          const row = byView.get(view);
          return { landmarks: Float32Array.from(row.landmarks.flat()), width: row.width, height: row.height, weight: view === 0 ? 1.5 : 1 };
        });
        const positionsCm = Array.from(fuseShape(observations, {
          perspective: false, priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH,
        }).positions);
        predictions.push({ ...subset, positionsCm });
      }
      rows[split].push({ subject, sourceSubject: target.sourceSubject, sourceFrame: target.sourceFrame,
        referenceRatio: target.referenceRatio, viewHashes: available.map(v => v.sha256), predictions });
    }
  }
  const output = {
    dataset: 'RealDenseFace-Ava256',
    protocol: 'All 26 subsets with >=2 of the same five views, production Face Studio fuseShape, photo mode, perspective off, Thai prior, priorDepth current, frontal observation weight 1.5 and other included views weight 1. No scans used in fusion.',
    targetProtocolSha256: digest(targetBytes), landmarkManifestSha256: manifestHashes,
    candidateCount: subsets.length, datasets: Object.fromEntries(Object.entries(rows).map(([k, v]) => [k, { subjects: v.length, rows: v }])),
  };
  const out = resolve(root, 'realdenseface-view-subset-scan-ablation.json');
  await writeFile(out, JSON.stringify(output) + '\n');
  console.log(JSON.stringify({ output: out, candidateCount: subsets.length,
    trainingSubjects: rows.train.length, validationSubjects: rows.validation.length }, null, 2));
} finally { await server.close(); }
