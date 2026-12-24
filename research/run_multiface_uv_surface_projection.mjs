/** Rebuild Face Studio fusion meshes for the frozen, scan-referenced MultiFace cohorts. */
import { createServer } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const data = resolve('research-data');
const datasets = ['multiface-holdout', 'multiface-expansion', 'multiface-fresh-v1'];
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const digest = bytes => createHash('sha256').update(bytes).digest('hex');
  const rows = [];
  for (const dataset of datasets) {
    const root = resolve(data, dataset);
    const manifestBytes = await readFile(resolve(root, 'input-manifest.json'));
    const manifest = JSON.parse(manifestBytes);
    const replay = JSON.parse(await readFile(resolve(root, 'face-studio-replay.json'), 'utf8'));
    if (replay.manifestSha256 !== digest(manifestBytes)) throw new Error(`${dataset}: replay manifest hash mismatch`);
    const replayById = new Map(replay.rows.map(row => [String(row.subject), row]));
    for (const item of manifest.rows) {
      const id = String(item.subject), row = replayById.get(id);
      if (!row || row.landmarks?.length !== 5 || item.photos?.length !== 5) continue;
      const observations = [];
      for (let view = 0; view < 5; view++) {
        const bytes = await readFile(resolve(root, 'captures', id, `${view}.png`));
        const hash = digest(bytes);
        if (hash !== row.sha256[view] || (item.photos[view].sha256 && hash !== item.photos[view].sha256))
          throw new Error(`${dataset}/${id}/${view}: capture hash mismatch`);
        const width = bytes.readUInt32BE(16), height = bytes.readUInt32BE(20);
        observations.push({ landmarks: Float32Array.from(row.landmarks[view]), width, height,
          weight: view === 0 ? 1.5 : 1 });
      }
      const positions = fuseShape(observations, { perspective: false }).positions;
      rows.push({ dataset, subject: Number(id), manifestSha256: digest(manifestBytes),
        photoSha256: row.sha256, positionsCm: Array.from(positions) });
    }
  }
  const output = resolve(data, 'multiface-uv-surface-projection-inputs.json');
  await writeFile(output, JSON.stringify({ protocol: 'Face Studio fuseShape, five exact replay views, capture dimensions from PNG headers, perspective disabled as in prior MultiFace surface studies', rows }));
  process.stdout.write(JSON.stringify({ output, rows: rows.length,
    subjectsByDataset: Object.fromEntries(datasets.map(name => [name, rows.filter(row => row.dataset === name).length])) }, null, 2) + '\n');
} finally { await server.close(); }
