/** Evaluate five-photo alternatives from all 24 calibrated RealDenseFace views. */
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
  const inputBytes = await readFile(resolve(root, 'realdenseface-av256-validation-24/input-manifest.json'));
  const landmarkBytes = await readFile(resolve(root, 'realdenseface-validation-24-face-studio-landmarks.json'));
  const targetBytes = await readFile(resolve(root, 'realdenseface-shape-correction-targets.json'));
  const referenceBytes = await readFile(resolve(root, 'realdenseface-av256-validation/reference-ratios.json'));
  const inputs = JSON.parse(inputBytes);
  const landmarks = JSON.parse(landmarkBytes);
  const targets = JSON.parse(targetBytes).datasets.validation.rows;
  const references = JSON.parse(referenceBytes).subjects;
  const targetMap = new Map(targets.map(row => [String(row.subject), row]));
  const inputMap = new Map(inputs.rows.map(row => [String(row.subject), row]));
  const landmarkMap = new Map();
  for (const row of landmarks.rows) {
    if (row.detected && row.landmarks.length >= 468) landmarkMap.set(`${row.subject}/${row.view}`, row);
  }
  const outputRows = [];
  for (const target of targets) {
    const sid = String(target.subject);
    const input = inputMap.get(sid);
    if (!input) throw new Error(`missing 24-view input ${sid}`);
    const byCamera = new Map(input.photos.map(photo => [String(photo.camera_id), photo]));
    // Preserve the original five-photo ordering, which also identifies the
    // production frontal weight. The reference manifest is authoritative.
    const reference = references[sid];
    const baseViews = reference.camera_views.map(view => byCamera.get(String(view.camera_id)).view);
    const valid = input.photos.map(photo => photo.view).filter(view => landmarkMap.has(`${sid}/${view}`));
    if (baseViews.some(view => !valid.includes(view))) throw new Error(`${sid}: baseline view has no detector landmark`);
    const alternativePool = valid.filter(view => !baseViews.includes(view));
    if (alternativePool.length < 6) throw new Error(`${sid}: fewer than six valid alternative views`);
    // Strict five-photo protocol: four baseline views plus one alternative.
    const contexts = [];
    for (let drop = 0; drop < 5; drop++) contexts.push({ id: `drop${drop}`, views: baseViews.filter((_, i) => i !== drop) });
    const candidates = [{ id: 'baseline', views: baseViews }];
    for (const context of contexts) {
      const pool = alternativePool;
      for (let k = 0; k < 6; k++) candidates.push({ id: `${context.id}-alt${k}`, views: [...context.views, pool[k]] });
    }
    const predictions = candidates.map(candidate => {
      const observations = candidate.views.map(view => {
        const row = landmarkMap.get(`${sid}/${view}`);
        const originalIndex = baseViews.indexOf(view);
        return { landmarks: Float32Array.from(row.landmarks.flat()), width: row.width, height: row.height,
          weight: originalIndex === 0 ? 1.5 : 1 };
      });
      const fused = fuseShape(observations, {
        perspective: false, priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH,
      });
      return { ...candidate, positionsCm: Array.from(fused.positions), meanResidualCm: fused.meanResidualCm };
    });
    outputRows.push({ subject: Number(sid), sourceSubject: target.sourceSubject, sourceFrame: target.sourceFrame,
      referenceRatio: target.referenceRatio, predictions });
    console.log(`evaluated ${sid}: ${predictions.length} five-view candidates`);
  }
  const output = { dataset: 'RealDenseFace-Ava256',
    protocol: 'Strict five-photo counterfactual alternatives from 24 synchronized views. Five four-view baseline contexts each receive six alternative fifth views. Face Studio detector with calibrated bbox retry; production fuseShape; no scan data in fusion.',
    inputManifestSha256: digest(inputBytes), landmarkManifestSha256: digest(landmarkBytes), targetProtocolSha256: digest(targetBytes),
    candidateCount: 31, datasets: { validation: { subjects: outputRows.length, rows: outputRows } } };
  const out = resolve(root, 'realdenseface-validation-alternative-five.json');
  await writeFile(out, JSON.stringify(output) + '\n');
  console.log(JSON.stringify({ output: out, subjects: outputRows.length, candidateCount: 31 }, null, 2));
} finally { await server.close(); }
