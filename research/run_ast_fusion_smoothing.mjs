/** Generate exact-frame AST-Face outputs over a mesh-smoothing grid. */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const root = path.resolve(import.meta.dirname, '..');
const data = path.join(root, 'research-data');
const input = path.join(data, 'ast-face-five-photo-ratio-replay.json');
const output = path.join(data, 'ast-fusion-smoothing-predictions.json');
const buildDir = path.join(root, 'work', 'ast-fusion-smoothing-tsc');
const smoothingValues = [0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1];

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
const { CANONICAL_TRIANGLES } = await import(pathToFileURL(path.join(buildDir, 'data', 'canonicalFace.js')).href);
const noseIds = [168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327];
const adjacency = Array.from({ length: 468 }, () => new Set());
for (let i = 0; i < CANONICAL_TRIANGLES.length; i += 3) {
  const tri = [CANONICAL_TRIANGLES[i], CANONICAL_TRIANGLES[i + 1], CANONICAL_TRIANGLES[i + 2]];
  for (let a = 0; a < 3; a++) for (let b = a + 1; b < 3; b++) {
    adjacency[tri[a]].add(tri[b]); adjacency[tri[b]].add(tri[a]);
  }
}
const regionalSpecs = [];
for (const rings of [0, 1, 2]) for (const alpha of [0, 0.25, 0.5, 0.75]) regionalSpecs.push({ rings, alpha });
function regionMask(rings) {
  const mask = new Set(noseIds);
  for (let ring = 0; ring < rings; ring++) {
    for (const id of [...mask]) for (const neighbor of adjacency[id]) mask.add(neighbor);
  }
  return mask;
}
const replay = JSON.parse(fs.readFileSync(input, 'utf8'));
const rows = replay.rows.filter(row => row.landmarks?.length === 5 && row.landmarks.every(v => v.length === 468 * 3));
const results = [];
for (let index = 0; index < rows.length; index++) {
  const row = rows[index];
  const observations = row.landmarks.map((values, view) => ({
    landmarks: Float32Array.from(values), width: 640, height: 640,
    distanceCm: 35, weight: view === 0 ? 1.5 : 1,
  }));
  const outputs = {};
  for (const smoothing of smoothingValues) {
    outputs[String(smoothing)] = Array.from(fuseShape(observations, { smoothing }).positions);
  }
  const regionalOutputs = {};
  const maskCache = new Map(regionalSpecs.map(spec => [spec.rings, regionMask(spec.rings)]));
  for (const spec of regionalSpecs) {
    const key = `rings${spec.rings}_alpha${spec.alpha}`;
    const mask = maskCache.get(spec.rings);
    const perVertexSmoothing = new Float64Array(468).fill(1);
    for (const id of mask) perVertexSmoothing[id] = spec.alpha;
    regionalOutputs[key] = Array.from(fuseShape(observations, { smoothing: perVertexSmoothing }).positions);
  }
  results.push({ subject: row.subject, outputs, regionalOutputs });
  if ((index + 1) % 20 === 0) console.log(`processed ${index + 1}/${rows.length} subjects`);
}
const report = {
  dataset: 'AST-Face exact-frame five-photo replay',
  reference: 'registered 468-point meshes; subject IDs and image hashes come from the frozen replay manifest',
  implementation: 'src/reconstruct/fusion.ts::fuseShape',
  smoothingValues,
  defaultSmoothing: 0.5,
  regionalSpecs,
  regionalSmoothingDefinition: 'directly pass a per-vertex alpha array to fuseShape: smoothing 1.0 outside the specified landmark-neighborhood graph rings and the selected alpha at each included vertex; the final gauge alignment is recomputed for each regional candidate',
  split: 'subject-level outer folds assigned by subject ID modulo 7; candidate selected on other six folds by mean of whole-mesh and nose-region vertex errors',
  rows: results,
};
fs.writeFileSync(output, JSON.stringify(report));
console.log(JSON.stringify({ output, subjects: results.length, smoothingValues }, null, 2));
