/** Run the production fuseShape implementation on synchronized 3DWF views. */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const root = path.resolve(import.meta.dirname, '..');
const input = path.join(root, 'research-data', '3dwf-mark1-mediapipe-landmarks.json');
const output = path.join(root, 'research-data', '3dwf-fusion-predictions.json');
const buildDir = path.join(root, 'work', '3dwf-tsc');
fs.mkdirSync(buildDir, { recursive: true });
execFileSync(process.execPath, [
  path.join(root, 'node_modules', 'typescript', 'bin', 'tsc'),
  path.join(root, 'src', 'reconstruct', 'fusion.ts'),
  '--ignoreConfig',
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
      const updated = source.replace(/((?:from\s*|import\s*\()(['"]))(\.{1,2}\/[^'"]+)(['"])/g, (match, a, quote, specifier, end) => `${a}${path.extname(specifier) ? specifier : `${specifier}.js`}${end}`);
      fs.writeFileSync(target, updated);
    }
  }
}
patchImports(buildDir);
const { fuseShape } = await import(pathToFileURL(path.join(buildDir, 'reconstruct', 'fusion.js')).href);
const payload = JSON.parse(fs.readFileSync(input, 'utf8'));

function observation(view, weight, landmarkWeights) {
  return {
    landmarks: Float32Array.from(view.landmarks.flat()),
    width: view.width,
    height: view.height,
    weight,
    landmarkWeights,
  };
}

function semanticPoints(positions) {
  const at = (i) => [positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]];
  const mean = (a, b) => at(a).map((v, d) => (v + at(b)[d]) / 2);
  return [mean(33, 133), mean(362, 263), at(1), at(61), at(291)];
}

const rows = [];
const grid = [0, 0.05, 0.1, 0.25, 0.5, 1].flatMap((depthWeight) => [0, 0.5, 1].map((smoothing) => ({ depthWeight, smoothing })));
const endpointWeights = [1, 2, 4, 8, 16];
const viewConfigs = [0.05, 0.1, 0.25, 0.5, 1, 1.5, 2].flatMap((sideWeight) => [
  { cameras: [0, 1], sideWeight },
  { cameras: [0, 2], sideWeight },
  { cameras: [0, 1, 2], sideWeight },
]);
for (const row of payload.rows) {
  const valid = row.views.filter((view) => view.detected && view.landmarks.length === 478);
  if (valid.length !== 3) continue;
  try {
    const single = fuseShape([observation(valid[0], 1.5)], { perspective: false });
    const multi = fuseShape(valid.map((view, i) => observation(view, i === 0 ? 1.5 : 1)), { perspective: false });
    const multiPerspective = fuseShape(valid.map((view, i) => observation(view, i === 0 ? 1.5 : 1)), { perspective: true });
    const tuned = grid.map((parameters) => {
      const prediction = fuseShape(valid.map((view, i) => observation(view, i === 0 ? 1.5 : 1)), { perspective: false, ...parameters });
      return { ...parameters, landmarks_3d: semanticPoints(prediction.positions) };
    });
    const endpointTuned = endpointWeights.map((endpointWeight) => {
      const weights = new Float32Array(478).fill(1);
      weights[61] = endpointWeight;
      weights[291] = endpointWeight;
      const prediction = fuseShape(valid.map((view, i) => observation(view, i === 0 ? 1.5 : 1, weights)), { perspective: false });
      return { endpointWeight, landmarks_3d: semanticPoints(prediction.positions) };
    });
    const viewTuned = viewConfigs.map(({ cameras, sideWeight }) => {
      const selectedViews = cameras.map((cameraIndex) => observation(valid[cameraIndex], cameraIndex === 0 ? 1.5 : sideWeight));
      const prediction = fuseShape(selectedViews, { perspective: false });
      return { cameras: cameras.map((i) => i + 1), sideWeight, landmarks_3d: semanticPoints(prediction.positions) };
    });
    rows.push({
      subject: row.subject,
      ground_truth_landmarks_3d: row.ground_truth_landmarks_3d,
      single_view_landmarks_3d: semanticPoints(single.positions),
      three_view_landmarks_3d: semanticPoints(multi.positions),
      three_view_perspective_landmarks_3d: semanticPoints(multiPerspective.positions),
      grid_landmarks_3d: tuned,
      endpoint_weight_landmarks_3d: endpointTuned,
      view_weight_landmarks_3d: viewTuned,
      single_mean_residual_cm: single.meanResidualCm,
      three_view_mean_residual_cm: multi.meanResidualCm,
      three_view_yaw_pitch_deg: multi.alignments.map(({ yawDeg, pitchDeg, rollDeg }) => ({ yawDeg, pitchDeg, rollDeg })),
    });
  } catch (error) {
    rows.push({ subject: row.subject, error: String(error) });
  }
}
const result = {
  dataset: '3DWF Marker1 cameras 1-3',
  implementation: 'src/reconstruct/fusion.ts::fuseShape',
  inference_inputs: 'MediaPipe 478-point landmarks from raw RGB only; scan landmarks are scoring references only',
  methods: ['camera-1 single-view fuseShape', 'three-view fuseShape with camera 1 weight 1.5 and cameras 2/3 weight 1'],
  tuning_grid: grid,
  endpoint_weight_grid: endpointWeights,
  view_configs: viewConfigs,
  rows,
};
fs.writeFileSync(output, JSON.stringify(result));
console.log(JSON.stringify({
  subjects_with_three_detections: payload.summary.complete_three_view_subjects,
  subjects_fused: rows.filter((row) => !row.error).length,
  errors: rows.filter((row) => row.error),
  output,
}, null, 2));
