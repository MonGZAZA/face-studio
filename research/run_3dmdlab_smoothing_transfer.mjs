/** Transfer a frozen smoothing choice to exact two-view iBUG 3dMDLab photos. */
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const root = path.resolve(import.meta.dirname, '..');
const data = path.join(root, 'research-data');
const inputsPath = path.join(data, '3dmdlab-face-studio-landmarks.json');
const baselinePath = path.join(data, '3dmdlab-face-studio-meshes.json');
const astScorePath = path.join(data, 'ast-fusion-smoothing-results.json');
const outputPath = path.join(data, '3dmdlab-smoothing-transfer-predictions.json');
const buildDir = path.join(root, 'work', '3dmdlab-fusion-smoothing-tsc');
const smoothingValues = [0, 0.5, 1.0];

const inputsBytes = fs.readFileSync(inputsPath);
const inputsHash = createHash('sha256').update(inputsBytes).digest('hex');
const detector = JSON.parse(inputsBytes);
const baseline = JSON.parse(fs.readFileSync(baselinePath, 'utf8'));
const astSelection = JSON.parse(fs.readFileSync(astScorePath, 'utf8')).frozenSelectionForExternalTransfer;
if (detector.inputsSha256 !== baseline.detectorInputManifestSha256 || detector.rows.length !== 8 || baseline.rows.length !== 4) {
  throw new Error('Input provenance or subject coverage changed');
}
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
      fs.writeFileSync(target, source.replace(/((?:from\s*|import\s*\()(['"]))((?:\.{1,2}\/)[^'"]+)(['"])/g,
        (match, prefix, quote, specifier, suffix) => `${prefix}${path.extname(specifier) ? specifier : `${specifier}.js`}${suffix}`));
    }
  }
}
patchImports(buildDir);
const { fuseShape } = await import(pathToFileURL(path.join(buildDir, 'reconstruct', 'fusion.js')).href);
const noseIds = [168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327];
const bySubject = new Map();
for (const row of detector.rows) bySubject.set(row.subject, [...(bySubject.get(row.subject) ?? []), row]);
const rows = [];
for (const base of baseline.rows) {
  const subject = base.subject;
  const views = (bySubject.get(subject) ?? []).sort((a, b) => a.view - b.view);
  if (views.length !== 2 || JSON.stringify(base.inputSha256) !== JSON.stringify(views.map(row => row.imageSha256))) {
    throw new Error(`Exact input hashes do not match frozen subject ${subject}`);
  }
  const observations = views.map(row => ({ landmarks: Float32Array.from(row.landmarks.flat()),
    width: row.width, height: row.height, weight: 1 }));
  const outputs = {};
  for (const smoothing of smoothingValues) {
    const fit = fuseShape(observations, { perspective: false, smoothing });
    outputs[String(smoothing)] = Array.from(fit.positions);
  }
  let selectedOutput;
  if (astSelection.type === 'scalar') {
    selectedOutput = outputs[String(astSelection.smoothing)];
  } else if (astSelection.type === 'regional' && astSelection.rings === 0) {
    const localSmoothing = new Float64Array(468).fill(1);
    for (const id of noseIds) localSmoothing[id] = astSelection.localSmoothing;
    selectedOutput = Array.from(fuseShape(observations, { perspective: false, smoothing: localSmoothing }).positions);
  } else {
    throw new Error(`Unsupported frozen AST smoothing candidate ${JSON.stringify(astSelection)}`);
  }
  const baselinePositions = Float64Array.from(base.geometry.positionsCm);
  const recomputedDefault = Float64Array.from(outputs['0.5']);
  let maxDefaultDifferenceCm = 0;
  for (let i = 0; i < baselinePositions.length; i++) maxDefaultDifferenceCm = Math.max(maxDefaultDifferenceCm, Math.abs(baselinePositions[i] - recomputedDefault[i]));
  if (maxDefaultDifferenceCm > 1e-6) throw new Error(`Default fusion parity failed for ${subject}: ${maxDefaultDifferenceCm}`);
  rows.push({ subject, inputSha256: base.inputSha256, outputs, selectedOutput,
    maxDefaultDifferenceCm });
}
fs.writeFileSync(outputPath, JSON.stringify({ dataset: 'iBUG 3dMDLab real',
  protocol: 'Frozen current 0.5 and AST-selected fusion smoothing; exact two detector views; scan excluded from reconstruction and selection',
  inputManifestSha256: inputsHash, sourceDetectorInputsSha256: detector.inputsSha256,
  frozenAstSelection: astSelection,
  smoothingValues, rows }, null, 2) + '\n');
console.log(JSON.stringify({ output: outputPath, subjects: rows.length,
  maxDefaultDifferenceCm: Math.max(...rows.map(row => row.maxDefaultDifferenceCm)) }, null, 2));
