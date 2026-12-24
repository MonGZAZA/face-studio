/** Compare a shape corrector trained on AST-Face plus RealDenseFace scan targets. */
import { createServer } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const data = resolve('research-data');
const outputPath = resolve(data, 'realdenseface-shape-correction-mixed-predictions.json');
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { thaiProfilePrior, THIN_PRIOR_DEPTH } = await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const { trainSingleImageCorrection, correctSingleImage } = await server.ssrLoadModule('/src/research/singleImageCorrection.ts');
  const sha = bytes => createHash('sha256').update(bytes).digest('hex');
  const N3 = 468 * 3;
  const errorMm = (prediction, target) => {
    let sum = 0;
    for (let i = 0; i < prediction.length; i += 3) sum += Math.hypot(prediction[i] - target[i], prediction[i + 1] - target[i + 1], prediction[i + 2] - target[i + 2]);
    return sum / (prediction.length / 3) * 10;
  };
  const observations = landmarks => landmarks.map((values, index) => ({
    landmarks: Float32Array.from(values), width: 640, height: 640, weight: index === 0 ? 1.5 : 1,
  }));
  const phoneFuse = landmarks => fuseShape(observations(landmarks), {
    perspective: false, priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH,
  }).positions;

  const astReplayBytes = await readFile(resolve(data, 'ast-face-five-photo-ratio-replay.json'));
  const astReplay = JSON.parse(astReplayBytes);
  const denseInputs = JSON.parse(await readFile(resolve(data, 'dense-benchmark/uvfacefusion/all/inputs.json'), 'utf8'));
  if (astReplay.manifestSha256 !== denseInputs.baseline_sha256) throw new Error('AST replay does not match frozen AST image manifest');
  const frozenHashes = new Map(denseInputs.input_images.map(([subject, view, digest]) => [`${subject}/${view}`, digest]));
  for (const row of astReplay.rows) for (let view = 0; view < (row.sha256?.length ?? 0); view++) {
    if (frozenHashes.get(`${row.subject}/${view}`) !== row.sha256[view]) throw new Error(`AST detector replay hash mismatch: ${row.subject}/${view}`);
  }
  const astTruthBytes = await readFile(resolve(data, 'ast-face/registered.f32'));
  if (astTruthBytes.byteLength % 4) throw new Error('AST registered mesh file is not float32 aligned');
  const astTruth = new Float32Array(astTruthBytes.buffer, astTruthBytes.byteOffset, astTruthBytes.byteLength / 4);
  const trainX = [], trainY = [], groups = [];
  for (const row of astReplay.rows) {
    if (row.landmarks?.length !== 5 || row.landmarks.some(view => view.length < N3)) continue;
    const start = Number(row.subject) * N3;
    if (start < 0 || start + N3 > astTruth.length) throw new Error(`AST target missing for ${row.subject}`);
    trainX.push(Float64Array.from(phoneFuse(row.landmarks)));
    trainY.push(Float64Array.from(astTruth.subarray(start, start + N3)));
    groups.push({ dataset: 'ast-face', subject: String(row.subject) });
  }
  if (trainX.length !== 96) throw new Error(`Expected 96 complete AST identities, got ${trainX.length}`);

  const targetData = JSON.parse(await readFile(resolve(data, 'realdenseface-shape-correction-targets.json'), 'utf8'));
  const realRows = targetData.datasets.train.rows;
  for (const row of realRows) {
    trainX.push(Float64Array.from(row.positionsCm));
    trainY.push(Float64Array.from(row.targetPositionsCm));
    groups.push({ dataset: 'realdenseface', subject: String(row.subject) });
  }
  const folds = [0, 1, 2, 3, 4];
  const candidates = [];
  for (const rank of [10, 20, 30, 50]) for (const lambda of [0.1, 1, 10]) {
    const oof = new Array(trainX.length);
    for (const fold of folds) {
      const fit = groups.map((g, i) => ({ g, i })).filter(x => Number(x.g.subject) % 5 !== fold).map(x => x.i);
      const test = groups.map((g, i) => ({ g, i })).filter(x => Number(x.g.subject) % 5 === fold).map(x => x.i);
      const model = trainSingleImageCorrection(fit.map(i => trainX[i]), fit.map(i => trainY[i]), rank, lambda);
      for (const i of test) oof[i] = correctSingleImage(model, trainX[i]);
    }
    const perDomain = {};
    for (const domain of ['ast-face', 'realdenseface']) {
      const indices = groups.map((g, i) => g.dataset === domain ? i : -1).filter(i => i >= 0);
      const raw = indices.reduce((sum, i) => sum + errorMm(trainX[i], trainY[i]), 0) / indices.length;
      const corrected = indices.reduce((sum, i) => sum + errorMm(oof[i], trainY[i]), 0) / indices.length;
      perDomain[domain] = { subjects: indices.length, rawMeanVertexErrorMm: raw, correctedMeanVertexErrorMm: corrected };
    }
    candidates.push({ rank, lambda, perDomain,
      equalDomainOofMeanVertexErrorMm: (perDomain['ast-face'].correctedMeanVertexErrorMm + perDomain.realdenseface.correctedMeanVertexErrorMm) / 2,
      oof });
  }
  candidates.sort((a, b) => a.equalDomainOofMeanVertexErrorMm - b.equalDomainOofMeanVertexErrorMm);
  const selected = candidates[0];
  const model = trainSingleImageCorrection(trainX, trainY, selected.rank, selected.lambda);
  const validation = targetData.datasets.validation.rows.map(row => {
    const raw = Float64Array.from(row.positionsCm);
    const corrected = correctSingleImage(model, raw);
    return { ...row, correctedPositionsCm: Array.from(corrected), blendedPositionsCm: Array.from(corrected) };
  });
  const result = {
    dataset: 'RealDenseFace validation, mixed AST-Face and RealDenseFace training',
    trainingSubjects: { astFace: 96, realDenseFace: realRows.length, total: trainX.length },
    targetProtocols: { astFace: 'official registered AST-Face mesh', realDenseFace: targetData.protocol },
    selectionProtocol: 'Five-fold subject-disjoint OOF per-vertex error; candidate ranking is the unweighted mean of AST-Face and RealDenseFace domain OOF errors. Validation subjects and phone references are excluded from selection.',
    selected: { rank: selected.rank, lambda: selected.lambda, blend: 1, perDomainOof: selected.perDomain,
      equalDomainOofMeanVertexErrorMm: selected.equalDomainOofMeanVertexErrorMm },
    runtimeModel: { shape: { dim: model.shape.dim, mean: Array.from(model.shape.mean),
      comps: model.shape.comps.map(component => Array.from(component)), sigma: Array.from(model.shape.sigma) },
      head: model.head.map(row => Array.from(row)) },
    candidates: candidates.map(({ rank, lambda, perDomain, equalDomainOofMeanVertexErrorMm }) => ({ rank, lambda, perDomain, equalDomainOofMeanVertexErrorMm })),
    rows: validation,
  };
  await writeFile(outputPath, JSON.stringify(result) + '\n');
  process.stdout.write(JSON.stringify({ output: outputPath, trainingSubjects: result.trainingSubjects, selected: result.selected,
    candidates: result.candidates }, null, 2) + '\n');
} finally { await server.close(); }
