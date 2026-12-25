/** Run five-photo counterfactual candidates on the independent Multiface set. */
import { createServer } from 'vite';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { createHash } from 'node:crypto';

const root = resolve('research-data');
const dataset = process.argv[2] ?? 'multiface-expansion';
const digest = b => createHash('sha256').update(b).digest('hex');
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { thaiProfilePrior, THIN_PRIOR_DEPTH } = await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const landmarkBytes = await readFile(resolve(root, `${dataset}/eight-view-landmarks.json`));
  const inputBytes = await readFile(resolve(root, `${dataset}/input-manifest.json`));
  const marks = JSON.parse(landmarkBytes), inputs = JSON.parse(inputBytes);
  const bySubject = new Map();
  for (const row of marks.rows) bySubject.set(`${row.subject}/${row.view}`, row);
  const outputRows = [];
  for (const input of inputs.rows) {
    const sid = Number(input.subject), base = [0, 1, 2, 3, 4], candidates = [{ id: 'baseline', views: base }];
    if (!bySubject.has(`${sid}/0`)) continue;
    for (let drop = 0; drop < 5; drop++) {
      const context = base.filter((_, i) => i !== drop);
      for (let extra = 5; extra < 8; extra++) candidates.push({ id: `drop${drop}-alt${extra - 5}`, views: [...context, extra] });
    }
    const predictions = candidates.map(candidate => {
      const observations = candidate.views.map(view => {
        const row = bySubject.get(`${sid}/${view}`);
        return { landmarks: Float32Array.from(row.landmarks.flat()), width: row.width, height: row.height,
          weight: view === 0 ? 1.5 : 1 };
      });
      const fused = fuseShape(observations, { perspective: false,
        priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH });
      return { ...candidate, positionsCm: Array.from(fused.positions), meanResidualCm: fused.meanResidualCm };
    });
    outputRows.push({ subject: sid, identity: input.identity, predictions });
    console.log(`evaluated Multiface subject ${sid}`);
  }
  const output = { dataset, candidateCount: 16,
    protocol: 'Five base photos plus three input-exclusive held-out real cameras; every candidate has exactly five photos; production Face Studio fuseShape; no reference marks in fusion.',
    landmarkManifestSha256: digest(landmarkBytes), inputManifestSha256: digest(inputBytes),
    rows: outputRows };
  const out = resolve(root, `${dataset}/counterfactual-five.json`);
  await writeFile(out, JSON.stringify(output) + '\n');
  console.log(JSON.stringify({ output: out, subjects: outputRows.length, candidateCount: 16 }, null, 2));
} finally { await server.close(); }
