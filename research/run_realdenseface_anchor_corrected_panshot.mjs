/** Transfer scan-anchor-corrected mesh supervision to untouched phone cohorts. */
import { createServer } from 'vite';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const data = resolve('research-data');
const python = resolve('research-data/dense-cuda-build-venv/Scripts/python.exe');
execFileSync(python, [resolve('research/export_realdenseface_anchor_training_targets.py')], { stdio: 'inherit' });
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
const digest = b => createHash('sha256').update(b).digest('hex');
const ratio = points => {
  const p = points;
  const distance = (a, b) => Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1], p[a * 3 + 2] - p[b * 3 + 2]);
  return distance(129, 358) / distance(133, 362);
};
try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { thaiProfilePrior, THIN_PRIOR_DEPTH } = await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const datasets = {};
  for (const [name, refsFile] of [
    ['pan-shot-final', 'pan-shot-final/ratio-results.json'],
    ['pan-shot-fresh', 'pan-shot-fresh/reference-results.json'],
  ]) {
    const manifestBytes = await readFile(resolve(data, name, 'input-manifest.json'));
    const manifest = JSON.parse(manifestBytes);
    const replay = JSON.parse(await readFile(resolve(data, name, 'face-studio-replay.json'), 'utf8'));
    const refs = JSON.parse(await readFile(resolve(data, refsFile), 'utf8')).subjects;
    if (replay.manifestSha256 !== digest(manifestBytes)) throw new Error(`${name}: replay/manifest hash mismatch`);
    const byId = new Map(manifest.rows.map(row => [String(row.subject), row]));
    const rows = [];
    for (const item of replay.rows) {
      const ref = refs[String(item.subject)]?.reference ?? refs[String(item.subject)];
      if (!ref?.ratio || item.landmarks?.length !== 5) continue;
      const manifestRow = byId.get(String(item.subject));
      if (!manifestRow || manifestRow.photos.length !== 5) throw new Error(`${name}/${item.subject}: not five-view`);
      const observations = [];
      for (let view = 0; view < 5; view++) {
        const bytes = await readFile(resolve(data, name, 'captures', String(item.subject), `${view}.png`));
        if (digest(bytes) !== item.sha256[view]) throw new Error(`${name}/${item.subject}/${view}: image hash mismatch`);
        const expected = typeof manifestRow.photos[view] === 'string' ? null : manifestRow.photos[view].sha256;
        if (expected && digest(bytes) !== expected) throw new Error(`${name}/${item.subject}/${view}: manifest image hash mismatch`);
        observations.push({ landmarks: Float32Array.from(item.landmarks[view]), width: bytes.readUInt32BE(16), height: bytes.readUInt32BE(20), weight: view === 0 ? 1.5 : 1 });
      }
      const raw = fuseShape(observations, { perspective: false, priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH }).positions;
      const rawRatio = ratio(raw);
      rows.push({ subject: Number(item.subject), rawPositionsCm: Array.from(raw),
        replayRatio: item.ratio, reconstructedRatio: rawRatio,
        referenceRatio: ref.ratio, referenceInterval: ref.ratio_interval ?? ref.ratioInterval ?? null });
    }
    if (!rows.length) throw new Error(`${name}: no reference-matched rows`);
    datasets[name] = rows;
  }
  const output = { dataset: 'Pan Shot five-view Face Studio replay', rows: datasets,
    inputProtocol: 'Exact five-view fusion from the hash-checked replay and capture PNGs; downstream scorer fits the selected Python PCA/ridge model from scan-anchor-corrected RealDenseFace targets.' };
  const outputPath = resolve(data, 'realdenseface-anchor-corrected-panshot-raw-inputs.json');
  await writeFile(outputPath, JSON.stringify(output, null, 2) + '\n');
  process.stdout.write(JSON.stringify({ output: outputPath, subjects: Object.fromEntries(
    Object.entries(datasets).map(([key, value]) => [key, value.length])) }, null, 2) + '\n');
} finally {
  await server.close();
}
