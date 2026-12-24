/** Train a frozen correction from two same-side oblique views, selected at yaw nearest +37 deg. */
import { createServer } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const data = resolve('research-data');
const landmarksPath = resolve(data, 'realdenseface-train-face-studio-landmarks.json');
const targetsPath = resolve(data, 'realdenseface-shape-correction-targets.json');
const outputPath = resolve(data, 'realdenseface-shape-correction-oblique.json');
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { thaiProfilePrior, THIN_PRIOR_DEPTH } = await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const { estimatePose } = await server.ssrLoadModule('/src/scan/pose.ts');
  const { trainSingleImageCorrection, correctSingleImage } = await server.ssrLoadModule('/src/research/singleImageCorrection.ts');
  const landmarkBytes = await readFile(landmarksPath);
  const targetBytes = await readFile(targetsPath);
  const landmarkData = JSON.parse(landmarkBytes.toString('utf8'));
  const targetData = JSON.parse(targetBytes.toString('utf8'));
  const bySubjectHash = new Map();
  for (const row of landmarkData.rows) bySubjectHash.set(`${row.subject}/${row.sha256}`, row);
  const inputX = [], inputY = [], metadata = [];
  for (const target of targetData.datasets.train.rows) {
    const views = target.viewHashes.map(hash => bySubjectHash.get(`${target.subject}/${hash}`));
    if (views.length !== 5 || views.some(view => !view?.detected)) continue;
    const posed = views.map((view, index) => {
      const flat = Float32Array.from(view.landmarks.flat());
      const pose = estimatePose(flat, view.width, view.height);
      return { index, view, flat, pose, distance: Math.abs(pose.yawDeg - 37) };
    }).filter(item => item.pose.yawDeg > 5).sort((a, b) => a.distance - b.distance).slice(0, 2);
    if (posed.length !== 2) continue;
    const reference = posed.reduce((best, item) => Math.abs(item.pose.yawDeg) < Math.abs(best.pose.yawDeg) ? item : best);
    const observations = posed.map(item => ({ landmarks: item.flat, width: item.view.width, height: item.view.height,
      weight: item.index === reference.index ? 1.5 : 1 }));
    const raw = fuseShape(observations, { perspective: false, priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH }).positions;
    inputX.push(Float64Array.from(raw));
    inputY.push(Float64Array.from(target.targetPositionsCm));
    metadata.push({ subject: String(target.subject), viewIndices: posed.map(item => item.index),
      yaws: posed.map(item => item.pose.yawDeg), referenceView: reference.index });
  }
  if (inputX.length < 200) throw new Error(`Expected at least 200 supported training subjects, got ${inputX.length}`);
  const errorMm = (prediction, target) => {
    let sum = 0;
    for (let i = 0; i < prediction.length; i += 3) sum += Math.hypot(prediction[i] - target[i], prediction[i + 1] - target[i + 1], prediction[i + 2] - target[i + 2]);
    return sum / (prediction.length / 3) * 10;
  };
  const folds = [0, 1, 2, 3, 4], candidates = [];
  for (const rank of [10, 20, 30, 50]) for (const lambda of [0.1, 1, 10]) {
    const oof = new Array(inputX.length);
    for (const fold of folds) {
      const train = metadata.map((row, i) => Number(row.subject) % 5 !== fold ? i : -1).filter(i => i >= 0);
      const test = metadata.map((row, i) => Number(row.subject) % 5 === fold ? i : -1).filter(i => i >= 0);
      const model = trainSingleImageCorrection(train.map(i => inputX[i]), train.map(i => inputY[i]), rank, lambda);
      for (const i of test) oof[i] = correctSingleImage(model, inputX[i]);
    }
    const rawMeanVertexErrorMm = inputX.reduce((sum, x, i) => sum + errorMm(x, inputY[i]), 0) / inputX.length;
    const correctedMeanVertexErrorMm = oof.reduce((sum, x, i) => sum + errorMm(x, inputY[i]), 0) / inputX.length;
    candidates.push({ rank, lambda, rawMeanVertexErrorMm, correctedMeanVertexErrorMm });
  }
  candidates.sort((a, b) => a.correctedMeanVertexErrorMm - b.correctedMeanVertexErrorMm);
  const selected = candidates[0];
  const model = trainSingleImageCorrection(inputX, inputY, selected.rank, selected.lambda);
  const result = { dataset: 'RealDenseFace-Ava256 train split', trainingSubjects: inputX.length,
    targetYawDeg: 37, trainingProtocol: 'Two detected views with positive yaw selected by proximity to +37 degrees; fusion and Thai profile prior match two-view photo mode; five-fold subject-disjoint selection on mean vertex error.',
    selection: selected, candidates,
    pairYawSummary: { meanFirst: metadata.reduce((s, row) => s + row.yaws[0], 0) / metadata.length,
      meanSecond: metadata.reduce((s, row) => s + row.yaws[1], 0) / metadata.length,
      min: Math.min(...metadata.flatMap(row => row.yaws)), max: Math.max(...metadata.flatMap(row => row.yaws)) },
    inputSha256: { landmarks: createHash('sha256').update(landmarkBytes).digest('hex'), targets: createHash('sha256').update(targetBytes).digest('hex') },
    runtimeModel: { shape: { dim: model.shape.dim, mean: Array.from(model.shape.mean),
      comps: model.shape.comps.map(component => Array.from(component)), sigma: Array.from(model.shape.sigma) },
      head: model.head.map(row => Array.from(row)) }, trainingPairs: metadata };
  await writeFile(outputPath, JSON.stringify(result) + '\n');
  process.stdout.write(JSON.stringify({ output: outputPath, trainingSubjects: result.trainingSubjects,
    selection: result.selection, pairYawSummary: result.pairYawSummary }, null, 2) + '\n');
} finally { await server.close(); }
