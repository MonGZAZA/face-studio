/** Export Face Studio meshes from each two-camera pair in 3DWF Marker1. */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { pathToFileURL } from 'node:url';

const root = path.resolve(import.meta.dirname, '..');
const input = path.join(root, 'research-data', '3dwf-mark1-mediapipe-landmarks.json');
const fullMesh = path.join(root, 'research-data', '3dwf-full-fusion-meshes.json');
const outputDir = path.join(root, 'research-data');
const buildDir = path.join(root, 'work', '3dwf-two-view-tsc');
fs.mkdirSync(buildDir, { recursive: true });
execFileSync(process.execPath, [
  path.join(root, 'node_modules', 'typescript', 'bin', 'tsc'),
  path.join(root, 'src', 'reconstruct', 'fusion.ts'), '--ignoreConfig',
  '--target', 'es2020', '--module', 'es2020', '--moduleResolution', 'bundler',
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
      const updated = source.replace(/((?:from\s*|import\s*\()(['"]))((?:\.\/|\.\.\/)[^'"]+)(['"])/g,
        (match, a, quote, specifier, end) => `${a}${path.extname(specifier) ? specifier : `${specifier}.js`}${end}`);
      fs.writeFileSync(target, updated);
    }
  }
}
patchImports(buildDir);
const { fuseShape } = await import(pathToFileURL(path.join(buildDir, 'reconstruct', 'fusion.js')).href);
const payload = JSON.parse(fs.readFileSync(input, 'utf8'));
const validSubjects = new Set(JSON.parse(fs.readFileSync(fullMesh, 'utf8')).rows.map((row) => row.subject));
const sourceManifest = fs.readFileSync(path.join(root, 'research-data', '3dwf-dense-capture', 'input-manifest.json'));
const sourceLandmarks = fs.readFileSync(input);
const sourceManifestSha256 = createHash('sha256').update(sourceManifest).digest('hex');
const sourceLandmarksSha256 = createHash('sha256').update(sourceLandmarks).digest('hex');

function observation(view, weight) {
  return { landmarks: Float32Array.from(view.landmarks.flat()), width: view.width,
    height: view.height, weight };
}

const pairs = [[0, 1], [0, 2]];
const pairIndex = Number(process.argv[2]);
if (!Number.isInteger(pairIndex) || pairIndex < 0 || pairIndex >= pairs.length) {
  throw new Error('Pass pair index 0 (cameras 1+2) or 1 (cameras 1+3).');
}
const selectedPairs = [pairs[pairIndex]];
for (const pair of selectedPairs) {
  const rows = [];
  for (const row of payload.rows) {
    if (!validSubjects.has(row.subject)) continue;
    const views = pair.map((index) => row.views[index]);
    if (views.some((view) => !view?.detected || view.landmarks.length !== 478)) continue;
    const weights = pair.map((index) => index === 0 ? 1.5 : 1.0);
    const prediction = fuseShape(views.map((view, i) => observation(view, weights[i])),
      { perspective: false });
    const inputDigest = createHash('sha256').update(JSON.stringify({
      subject: row.subject,
      pair: pair.map((index) => row.views[index].camera),
      landmarks: views.map((view) => view.landmarks),
    })).digest('hex');
    rows.push({ subject: row.subject, positionsCm: Array.from(prediction.positions),
      inputSha256: inputDigest, cameras: pair.map((index) => row.views[index].camera),
      meanResidualCm: prediction.meanResidualCm });
  }
  const cameraPair = pair.map((index) => index + 1).join('-');
  const result = { dataset: '3DWF Marker1', viewCount: 2, cameraPair,
    sourceManifestSha256, sourceLandmarksSha256,
    inference: 'Face Studio fuseShape on only the selected two raw RGB landmark views; no sensor targets enter inference.',
    rows };
  const destination = path.join(outputDir, `3dwf-two-view-${cameraPair}-fusion-meshes.json`);
  fs.writeFileSync(destination, JSON.stringify(result));
  console.log(JSON.stringify({ output: destination, cameraPair, subjects: rows.length }));
}
