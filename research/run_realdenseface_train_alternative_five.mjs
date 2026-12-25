/** Generate target-free five-photo candidate reconstructions for the train fold. */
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
  const inputBytes = await readFile(resolve(root, 'realdenseface-av256-train-alt/input-manifest.json'));
  const landmarkBytes = await readFile(resolve(root, 'realdenseface-train-alt-face-studio-landmarks.json'));
  const targetBytes = await readFile(resolve(root, 'realdenseface-shape-correction-targets.json'));
  const inputs = JSON.parse(inputBytes), landmarks = JSON.parse(landmarkBytes);
  const targetRows = JSON.parse(targetBytes).datasets.train.rows;
  const inputMap = new Map(inputs.rows.map(row => [String(row.subject), row]));
  const targetMap = new Map(targetRows.map(row => [String(row.subject), row]));
  const landmarkMap = new Map();
  for (const row of landmarks.rows) if (row.detected && row.landmarks.length >= 468) landmarkMap.set(`${row.subject}/${row.view}`, row);
  const outputRows = [];
  for (const target of targetRows) {
    const sid = String(target.subject), input = inputMap.get(sid);
    if (!input) continue;
    const valid = input.photos.map(photo => photo.view).filter(view => landmarkMap.has(`${sid}/${view}`));
    const baseViews = [0, 1, 2, 3, 4];
    if (baseViews.some(view => !valid.includes(view))) continue;
    const alternativePool = valid.filter(view => !baseViews.includes(view));
    if (!alternativePool.length) continue;
    // Every context has exactly four baseline views. Each candidate appends
    // exactly one non-baseline alternative, so every reconstruction remains a
    // strict five-photo input.
    const contexts = [];
    for (let drop = 0; drop < 5; drop++) contexts.push({ id: `drop${drop}`, views: baseViews.filter((_, i) => i !== drop) });
    const candidates = [{ id: 'baseline', views: baseViews }];
    for (const context of contexts) {
      const pool = alternativePool;
      for (let k = 0; k < Math.min(6, pool.length); k++) candidates.push({ id: `${context.id}-alt${k}`, views: [...context.views, pool[k]] });
    }
    const predictions = candidates.map(candidate => {
      const observations = candidate.views.map(view => {
        const row = landmarkMap.get(`${sid}/${view}`);
        return { landmarks: Float32Array.from(row.landmarks.flat()), width: row.width, height: row.height,
          weight: view === 0 ? 1.5 : 1 };
      });
      const fused = fuseShape(observations, {
        perspective: false, priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH,
      });
      return { ...candidate, positionsCm: Array.from(fused.positions), meanResidualCm: fused.meanResidualCm };
    });
    outputRows.push({ subject: Number(sid), sourceSubject: target.sourceSubject, sourceFrame: target.sourceFrame,
      referenceRatio: target.referenceRatio, predictions });
    if (outputRows.length % 10 === 0) console.log(`evaluated ${outputRows.length} train subjects`);
  }
  const output = { dataset: 'RealDenseFace-Ava256',
    protocol: 'Strict five-photo alternatives from five four-view baseline contexts; each candidate appends one of six staged non-baseline cameras. No scan data in fusion.',
    inputManifestSha256: digest(inputBytes), landmarkManifestSha256: digest(landmarkBytes), targetProtocolSha256: digest(targetBytes),
    candidateCount: '1 + up to 30 per subject', datasets: { train: { subjects: outputRows.length, rows: outputRows } } };
  const out = resolve(root, 'realdenseface-train-alternative-five.json');
  await writeFile(out, JSON.stringify(output) + '\n');
  console.log(JSON.stringify({ output: out, subjects: outputRows.length }, null, 2));
} finally { await server.close(); }
