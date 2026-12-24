/** Test whether stronger nasal evidence can preserve the nose under robust fusion. */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const root = path.resolve(import.meta.dirname, '..');
const data = path.join(root, 'research-data');
const input = path.join(data, 'ast-face-five-photo-ratio-replay.json');
const output = path.join(data, 'ast-fusion-regional-robustness-predictions.json');
const buildDir = path.join(root, 'work', 'ast-fusion-regional-tsc');
const noseIds = [168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327];
const factors = [1, 2, 4, 8, 16, 32, 64, 128];
const globalThreshold = 0.01;

fs.mkdirSync(buildDir, { recursive: true });
execFileSync(process.execPath, [
  path.join(root, 'node_modules', 'typescript', 'bin', 'tsc'),
  path.join(root, 'src', 'reconstruct', 'fusion.ts'),
  '--ignoreConfig', '--target', 'es2020', '--module', 'es2020', '--moduleResolution', 'bundler',
  '--rootDir', path.join(root, 'src'), '--outDir', buildDir,
  '--esModuleInterop', '--skipLibCheck',
], { cwd: root, stdio: 'inherit' });
fs.writeFileSync(path.join(buildDir, 'package.json'), '{"type":"module"}\n');
function patchImports(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const target = path.join(dir, entry.name);
    if (entry.isDirectory()) patchImports(target);
    else if (entry.name.endsWith('.js')) {
      const source = fs.readFileSync(target, 'utf8');
      const updated = source.replace(/((?:from\s*|import\s*\()(['"]))((?:\.{1,2}\/)[^'"]+)(['"])/g,
        (match, prefix, quote, specifier, suffix) => `${prefix}${path.extname(specifier) ? specifier : `${specifier}.js`}${suffix}`);
      fs.writeFileSync(target, updated);
    }
  }
}
patchImports(buildDir);
const { fuseShape } = await import(pathToFileURL(path.join(buildDir, 'reconstruct', 'fusion.js')).href);
const replay = JSON.parse(fs.readFileSync(input, 'utf8'));
const rows = replay.rows.filter(row => row.landmarks?.length === 5 && row.landmarks.every(v => v.length === 468 * 3));
const results = [];
for (let index = 0; index < rows.length; index++) {
  const row = rows[index];
  const outputs = {};
  const baseObservations = row.landmarks.map((values, view) => ({
    landmarks: Float32Array.from(values), width: 640, height: 640,
    distanceCm: 35, weight: view === 0 ? 1.5 : 1,
  }));
  const baseline = fuseShape(baseObservations).positions;
  outputs.default = Array.from(baseline);
  for (const factor of factors) {
    const weights = new Float32Array(468).fill(1);
    for (const id of noseIds) weights[id] = factor;
    const observations = baseObservations.map(view => ({ ...view, landmarkWeights: weights }));
    const fitted = fuseShape(observations, { robustThresholdScale: globalThreshold }).positions;
    outputs[`noseWeight${factor}`] = Array.from(fitted);
  }
  results.push({ subject: row.subject, outputs });
  if ((index + 1) % 20 === 0) console.log(`processed ${index + 1}/${rows.length} subjects`);
}
const report = {
  dataset: 'AST-Face exact-frame five-photo replay',
  reference: 'registered 468-point meshes; subject IDs and image hashes come from the frozen replay manifest',
  implementation: 'src/reconstruct/fusion.ts::fuseShape',
  globalRobustThresholdScale: globalThreshold,
  noseIds,
  noseWeightFactors: factors,
  outerSplit: 'subject ID modulo 7; factor selected within each fold by training-only mean whole-mesh error',
  rows: results,
};
fs.writeFileSync(output, JSON.stringify(report));
console.log(JSON.stringify({ output, subjects: results.length, globalRobustThresholdScale: globalThreshold,
  factors }, null, 2));
