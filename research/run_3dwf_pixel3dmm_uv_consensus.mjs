/** Score a Pixel3DMM UV-consensus landmark correction through production fuseShape. */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const root = path.resolve(import.meta.dirname, '..');
const input = path.join(root, 'research-data', 'pixel3dmm-3dwf-uv-consensus.json');
const output = path.join(root, 'research-data', '3dwf-pixel3dmm-uv-consensus-predictions.json');
const buildDir = path.join(root, 'work', '3dwf-tsc');
fs.mkdirSync(buildDir, { recursive: true });
execFileSync(process.execPath, [path.join(root, 'node_modules', 'typescript', 'bin', 'tsc'),
  path.join(root, 'src', 'reconstruct', 'fusion.ts'), '--ignoreConfig', '--target', 'es2020', '--module', 'es2020',
  '--moduleResolution', 'bundler', '--rootDir', path.join(root, 'src'), '--outDir', buildDir,
  '--esModuleInterop', '--skipLibCheck'], { cwd: root, stdio: 'inherit' });
fs.writeFileSync(path.join(buildDir, 'package.json'), '{"type":"module"}\n');
function patchImports(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const target = path.join(dir, entry.name);
    if (entry.isDirectory()) patchImports(target);
    else if (entry.name.endsWith('.js')) {
      const source = fs.readFileSync(target, 'utf8');
      fs.writeFileSync(target, source.replace(/((?:from\s*|import\s*\()(['"]))(\.{1,2}\/[^'"]+)(['"])/g,
        (match, a, quote, specifier, end) => `${a}${path.extname(specifier) ? specifier : `${specifier}.js`}${end}`));
    }
  }
}
patchImports(buildDir);
const { fuseShape } = await import(pathToFileURL(path.join(buildDir, 'reconstruct', 'fusion.js')).href);
const payload = JSON.parse(fs.readFileSync(input, 'utf8'));
const alphas = [0, 0.25, 0.5, 0.75, 1];
const radii = [4, 8, 12, 20, 32];

function observation(view, camera) {
  return { landmarks: Float32Array.from(view.landmarks.flat()), width: view.width, height: view.height,
    weight: camera === 1 ? 1.5 : 1 };
}
function semanticPoints(positions) {
  const at = (i) => [positions[3*i], positions[3*i+1], positions[3*i+2]];
  const mean = (a,b) => at(a).map((v,d)=>(v+at(b)[d])/2);
  return [mean(33,133), mean(362,263), at(1), at(61), at(291)];
}

const rows = [];
for (const row of payload.rows) {
  const methods = {};
  const faroMeshes = {};
  for (const radius of radii) for (const alpha of alphas) {
    const views = row.views.map((v) => {
      const raw = v.rawLandmarks;
      const uv = v.uvLandmarksByRadius[String(radius)];
      const landmarks = raw.map((p, i) => [p[0] + alpha * (uv[i][0] - p[0]),
        p[1] + alpha * (uv[i][1] - p[1]), p[2]]);
      return observation({ ...v, landmarks }, v.camera);
    });
    const result = fuseShape(views, { perspective: false });
    methods[`${radius}:${alpha}`] = semanticPoints(result.positions);
    if (Number(row.subject) === 1 && ((alpha === 0 && radius === 4) || (alpha === 0.5 && radius === 32))) {
      faroMeshes[`${radius}:${alpha}`] = Array.from(result.positions);
    }
  }
  rows.push({ subject: row.subject, sourceJpegSha256: row.sourceJpegSha256,
    inputPngSha256: row.inputPngSha256, ground_truth_landmarks_3d: row.ground_truth_landmarks_3d,
    uvMatchErrorMedian: row.views.map(v => v.uvMatchErrorMean), methods,
    ...(Object.keys(faroMeshes).length ? { faroMeshes } : {}) });
}
const result = { dataset: '3DWF Marker1, complete three-view intersection of 90 identities',
  method: payload.method, correctionInputSha256: payload.trainingDataSourceSha256,
  radii, alphas, rows };
fs.writeFileSync(output, JSON.stringify(result));
console.log(JSON.stringify({ subjects: rows.length, alphas, output }, null, 2));
