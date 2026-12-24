/** Apply the frozen five-view RealDenseFace model to independent Multiface. */
import { createServer } from 'vite';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const data = resolve('research-data');
const outputPath = resolve(data, 'realdenseface-rank100-multiface-raw.json');
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { thaiProfilePrior, THIN_PRIOR_DEPTH } = await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const { estimatePose } = await server.ssrLoadModule('/src/scan/pose.ts');
  const dataRows = [];
  for (const dataset of ['multiface-holdout', 'multiface-expansion', 'multiface-fresh-v2']) {
    const root = resolve(data, dataset);
    const manifest = JSON.parse(await readFile(resolve(root, 'input-manifest.json'), 'utf8'));
    const replay = JSON.parse(await readFile(resolve(root, 'face-studio-replay.json'), 'utf8'));
    const weights = JSON.parse(await readFile(resolve(data, 'multiface-production-view-weights.json'), 'utf8'));
    const replayById = new Map(replay.rows.map(row => [String(row.subject), row]));
    const weightsById = new Map(weights.rows.filter(row => row.dataset === dataset).map(row => [String(row.subject), row]));
    for (const item of manifest.rows) {
      const id = String(item.subject), row = replayById.get(id), quality = weightsById.get(id);
      if (!row || row.landmarks?.length !== 5 || !quality) continue;
      const poses = row.landmarks.map(values => estimatePose(Float32Array.from(values), 640, 640));
      const nearFront = poses.map((pose, index) => ({ pose, index })).filter(({ pose }) => Math.abs(pose.yawDeg) <= 8 && Math.abs(pose.pitchDeg) <= 10);
      const ref = nearFront.length
        ? nearFront.sort((a, b) => quality.sharpness[b.index] - quality.sharpness[a.index])[0].index
        : poses.map((pose, index) => ({ pose, index, sharpness: quality.sharpness[index] }))
          .sort((a, b) => Math.hypot(a.pose.yawDeg, a.pose.pitchDeg) - Math.hypot(b.pose.yawDeg, b.pose.pitchDeg) || b.sharpness - a.sharpness)[0].index;
      const observations = row.landmarks.map((values, view) => ({ landmarks: Float32Array.from(values), width: 640, height: 640,
        weight: quality.quality[view] * (view === ref ? 1.5 : 1) }));
      const positions = fuseShape(observations, { perspective: false, priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH }).positions;
      dataRows.push({ dataset, subject: id, identity: item.identity, positionsCm: Array.from(positions), photoSha256: row.sha256 });
    }
  }
  await writeFile(outputPath, JSON.stringify({ method: 'current Face Studio five-view fuseShape; exact replay inputs', rows: dataRows }, null, 2) + '\n');
  process.stdout.write(JSON.stringify({ output: outputPath, subjects: dataRows.length }, null, 2) + '\n');
} finally { await server.close(); }
