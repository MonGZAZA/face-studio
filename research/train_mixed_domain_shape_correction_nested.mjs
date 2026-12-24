/** Nested subject-held-out evaluation for a mixed-domain five-view shape correction. */
import { createServer } from 'vite';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const data = resolve('research-data');
const outputPath = resolve(data, 'realdenseface-shape-correction-mixed-nested.json');
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { thaiProfilePrior, THIN_PRIOR_DEPTH } = await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const { trainSingleImageCorrection, correctSingleImage } = await server.ssrLoadModule('/src/research/singleImageCorrection.ts');
  const { buildShapeModel } = await server.ssrLoadModule('/src/research/shapeModel.ts');
  const { solveLinear } = await server.ssrLoadModule('/src/reconstruct/math.ts');
  const N3 = 468 * 3;
  const NOSE = [168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327];
  const errorMm = (p, t, ids = null) => {
    const indices = ids ?? Array.from({ length: 468 }, (_, i) => i);
    let sum = 0;
    for (const vertex of indices) {
      const d = vertex * 3;
      sum += Math.hypot(p[d] - t[d], p[d + 1] - t[d + 1], p[d + 2] - t[d + 2]);
    }
    return sum / indices.length * 10;
  };
  const observations = landmarks => landmarks.map((values, index) => ({
    landmarks: Float32Array.from(values), width: 640, height: 640, weight: index === 0 ? 1.5 : 1,
  }));
  const phoneFuse = landmarks => fuseShape(observations(landmarks), {
    perspective: false, priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH,
  }).positions;
  const trainWithShape = (observed, target, shape, lambda) => {
    const k = shape.comps.length, m = observed.length, dim = shape.dim;
    const project = x => {
      const a = new Float64Array(k);
      for (let c = 0; c < k; c++) for (let d = 0; d < dim; d++) a[c] += shape.comps[c][d] * (x[d] - shape.mean[d]);
      return a;
    };
    const A = observed.map(project), B = target.map(project);
    const G = new Float64Array((k + 1) * (k + 1));
    for (let i = 0; i <= k; i++) for (let j = i; j <= k; j++) {
      let sum = 0;
      for (let r = 0; r < m; r++) sum += (i < k ? A[r][i] : 1) * (j < k ? A[r][j] : 1);
      G[i * (k + 1) + j] = G[j * (k + 1) + i] = sum;
    }
    for (let i = 0; i < k; i++) G[i * (k + 1) + i] += lambda * (m / 100);
    const head = [];
    for (let o = 0; o < k; o++) {
      const rhs = new Float64Array(k + 1);
      for (let i = 0; i <= k; i++) for (let r = 0; r < m; r++) rhs[i] += (i < k ? A[r][i] : 1) * B[r][o];
      head.push(solveLinear(G, rhs, k + 1) ?? new Float64Array(k + 1));
    }
    return { shape, head };
  };
  const astReplay = JSON.parse(await readFile(resolve(data, 'ast-face-five-photo-ratio-replay.json'), 'utf8'));
  const denseInputs = JSON.parse(await readFile(resolve(data, 'dense-benchmark/uvfacefusion/all/inputs.json'), 'utf8'));
  if (astReplay.manifestSha256 !== denseInputs.baseline_sha256) throw new Error('AST replay does not match the frozen image manifest');
  const frozenHashes = new Map(denseInputs.input_images.map(([subject, view, digest]) => [`${subject}/${view}`, digest]));
  const truthBytes = await readFile(resolve(data, 'ast-face/registered.f32'));
  const truth = new Float32Array(truthBytes.buffer, truthBytes.byteOffset, truthBytes.byteLength / 4);
  const rows = [];
  for (const row of astReplay.rows) {
    if (row.landmarks?.length !== 5 || row.landmarks.some(view => view.length < N3)) continue;
    for (let view = 0; view < 5; view++) {
      if (frozenHashes.get(`${row.subject}/${view}`) !== row.sha256?.[view]) throw new Error(`AST subject ${row.subject} view ${view} hash mismatch`);
    }
    const targetStart = Number(row.subject) * N3;
    if (targetStart < 0 || targetStart + N3 > truth.length) throw new Error(`AST target missing for ${row.subject}`);
    rows.push({ dataset: 'ast-face', subject: String(row.subject),
      x: Float64Array.from(phoneFuse(row.landmarks)),
      y: Float64Array.from(truth.subarray(targetStart, targetStart + N3)) });
  }
  const targetData = JSON.parse(await readFile(resolve(data, 'realdenseface-shape-correction-targets.json'), 'utf8'));
  for (const row of targetData.datasets.train.rows) rows.push({
    dataset: 'realdenseface', subject: String(row.subject),
    x: Float64Array.from(row.positionsCm), y: Float64Array.from(row.targetPositionsCm),
  });
  if (rows.filter(r => r.dataset === 'ast-face').length !== 96 || rows.filter(r => r.dataset === 'realdenseface').length !== 232) {
    throw new Error(`Unexpected paired data counts: ${JSON.stringify(rows.reduce((a,r) => (a[r.dataset]=(a[r.dataset]||0)+1,a),{}))}`);
  }

  // Shuffle identities independently within each domain, then keep each identity in one fold.
  let rngState = 20261223;
  const random = () => { rngState = (1664525 * rngState + 1013904223) >>> 0; return rngState / 2 ** 32; };
  const foldOf = new Map();
  for (const domain of ['ast-face', 'realdenseface']) {
    const indices = rows.map((r, i) => r.dataset === domain ? i : -1).filter(i => i >= 0);
    for (let i = indices.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [indices[i], indices[j]] = [indices[j], indices[i]]; }
    indices.forEach((idx, position) => foldOf.set(idx, position % 5));
  }
  const ranks = [10, 20, 30, 50], lambdas = [0.1, 1, 10];
  const predictions = new Array(rows.length), selectedByOuterFold = [];
  const domainMeanError = (indices, output) => {
    const ast = indices.filter(i => rows[i].dataset === 'ast-face');
    const real = indices.filter(i => rows[i].dataset === 'realdenseface');
    const one = (subset) => subset.reduce((s, i) => s + errorMm(output.get(i), rows[i].y), 0) / subset.length;
    return { ast: one(ast), realdenseface: one(real), equalDomainMean: (one(ast) + one(real)) / 2 };
  };
  for (let outer = 0; outer < 5; outer++) {
    const outerTrain = rows.map((_, i) => i).filter(i => foldOf.get(i) !== outer);
    const outerTest = rows.map((_, i) => i).filter(i => foldOf.get(i) === outer);
    const innerFold = new Map();
    for (const domain of ['ast-face', 'realdenseface']) {
      const indices = outerTrain.filter(i => rows[i].dataset === domain);
      for (let i = indices.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [indices[i], indices[j]] = [indices[j], indices[i]]; }
      indices.forEach((idx, position) => innerFold.set(idx, position % 4));
    }
    const innerSplits = [];
    for (let inner = 0; inner < 4; inner++) {
      const fit = outerTrain.filter(i => innerFold.get(i) !== inner);
      const valid = outerTrain.filter(i => innerFold.get(i) === inner);
      const maxShape = buildShapeModel(fit.map(i => rows[i].y), Math.min(Math.max(...ranks), fit.length - 1));
      innerSplits.push({ fit, valid, maxShape });
    }
    const scores = [];
    for (const rank of ranks) for (const lambda of lambdas) {
      const innerPredictions = new Map();
      for (const { fit, valid, maxShape } of innerSplits) {
        const shape = { ...maxShape, comps: maxShape.comps.slice(0, rank), sigma: maxShape.sigma.slice(0, rank) };
        const model = trainWithShape(fit.map(i => rows[i].x), fit.map(i => rows[i].y), shape, lambda);
        for (const i of valid) innerPredictions.set(i, correctSingleImage(model, rows[i].x));
      }
      const error = domainMeanError(outerTrain, innerPredictions);
      scores.push({ rank, lambda, ...error });
    }
    scores.sort((a, b) => a.equalDomainMean - b.equalDomainMean);
    const selected = scores[0];
    const maxShape = buildShapeModel(outerTrain.map(i => rows[i].y), Math.min(Math.max(...ranks), outerTrain.length - 1));
    const shape = { ...maxShape, comps: maxShape.comps.slice(0, selected.rank), sigma: maxShape.sigma.slice(0, selected.rank) };
    const model = trainWithShape(outerTrain.map(i => rows[i].x), outerTrain.map(i => rows[i].y), shape, selected.lambda);
    for (const i of outerTest) predictions[i] = correctSingleImage(model, rows[i].x);
    selectedByOuterFold.push({ outerFold: outer, heldOut: outerTest.length, selected: { rank: selected.rank, lambda: selected.lambda, innerEqualDomainMeanMm: selected.equalDomainMean },
      innerCandidateCount: scores.length, innerBestByDomainMm: { ast: selected.ast, realdenseface: selected.realdenseface } });
    process.stdout.write(`Nested mixed-domain outer fold ${outer + 1}/5 complete; selected rank=${selected.rank}, lambda=${selected.lambda}\n`);
  }

  const summaries = {};
  for (const domain of ['ast-face', 'realdenseface']) {
    const indices = rows.map((r, i) => r.dataset === domain ? i : -1).filter(i => i >= 0);
    const baselineWhole = indices.map(i => errorMm(rows[i].x, rows[i].y));
    const correctedWhole = indices.map(i => errorMm(predictions[i], rows[i].y));
    const baselineNose = indices.map(i => errorMm(rows[i].x, rows[i].y, NOSE));
    const correctedNose = indices.map(i => errorMm(predictions[i], rows[i].y, NOSE));
    const paired = (base, cand, seed) => {
      const delta = cand.map((v, i) => v - base[i]);
      let state = seed >>> 0;
      const randIndex = n => { state = (1664525 * state + 1013904223) >>> 0; return state % n; };
      const draws = new Float64Array(30000);
      for (let b = 0; b < draws.length; b++) { let s = 0; for (let j = 0; j < delta.length; j++) s += delta[randIndex(delta.length)]; draws[b] = s / delta.length; }
      draws.sort();
      return { meanDeltaMm: delta.reduce((a, v) => a + v, 0) / delta.length,
        ci95: [draws[Math.floor(draws.length * 0.025)], draws[Math.floor(draws.length * 0.975)]],
        subjectsImproved: delta.filter(v => v < 0).length, subjectsWorse: delta.filter(v => v > 0).length };
    };
    summaries[domain] = { subjects: indices.length,
      baselineWholeMeanVertexErrorMm: baselineWhole.reduce((a, v) => a + v, 0) / indices.length,
      nestedCorrectedWholeMeanVertexErrorMm: correctedWhole.reduce((a, v) => a + v, 0) / indices.length,
      wholeVertexPaired: paired(baselineWhole, correctedWhole, 20261223 + indices.length),
      baselineNose12MeanErrorMm: baselineNose.reduce((a, v) => a + v, 0) / indices.length,
      nestedCorrectedNose12MeanErrorMm: correctedNose.reduce((a, v) => a + v, 0) / indices.length,
      nose12Paired: paired(baselineNose, correctedNose, 20261280 + indices.length) };
  }
  // Final fit uses only the 328 train identities; report the separate official
  // RealDenseFace validation identities as a second, fixed external check.
  const finalModel = trainSingleImageCorrection(rows.map(r => r.x), rows.map(r => r.y), 50, 1);
  const validationRows = targetData.datasets.validation.rows.map(r => ({
    subject: String(r.subject), x: Float64Array.from(r.positionsCm), y: Float64Array.from(r.targetPositionsCm),
  }));
  const validationOut = validationRows.map(r => correctSingleImage(finalModel, r.x));
  const validationMetric = ids => {
    const baseline = validationRows.map(r => errorMm(r.x, r.y, ids));
    const corrected = validationRows.map((r, i) => errorMm(validationOut[i], r.y, ids));
    const delta = corrected.map((v, i) => v - baseline[i]);
    let state = 20261223 >>> 0;
    const rand = n => { state = (1664525 * state + 1013904223) >>> 0; return state % n; };
    const draws = new Float64Array(50000);
    for (let b = 0; b < draws.length; b++) { let s = 0; for (let j = 0; j < delta.length; j++) s += delta[rand(delta.length)]; draws[b] = s / delta.length; }
    draws.sort();
    return { baselineMeanMm: baseline.reduce((a, v) => a + v, 0) / baseline.length,
      correctedMeanMm: corrected.reduce((a, v) => a + v, 0) / corrected.length,
      meanDeltaMm: delta.reduce((a, v) => a + v, 0) / delta.length,
      ci95: [draws[Math.floor(draws.length * 0.025)], draws[Math.floor(draws.length * 0.975)]],
      subjectsImproved: delta.filter(v => v < 0).length, subjectsWorse: delta.filter(v => v > 0).length };
  };
  const realDenseValidation = {
    subjects: validationRows.length,
    selection: 'rank 50 and lambda 1 were selected in all five nested outer folds; final model refit on 96 AST plus 232 RealDenseFace train identities; validation targets excluded from model selection and fitting',
    wholeVertex: validationMetric(null),
    nose12: validationMetric(NOSE),
    perSubject: validationRows.map((r, i) => ({ subject: r.subject,
      baselineWholeErrorMm: errorMm(r.x, r.y), correctedWholeErrorMm: errorMm(validationOut[i], r.y),
      baselineNose12ErrorMm: errorMm(r.x, r.y, NOSE), correctedNose12ErrorMm: errorMm(validationOut[i], r.y, NOSE) })),
  };
  const result = {
    dataset: 'AST-Face controlled five-view renders plus RealDenseFace-Ava256 five-view scan pairs',
    subjects: { astFace: 96, realDenseFace: 232 },
    method: 'PCA identity-shape correction trained on the fused five-view Face Studio mesh; rank and ridge selected by inner subject-held-out cross-validation, then evaluated on an outer subject-held-out fold',
    splitProtocol: 'Five outer folds stratified independently by dataset; each identity appears in exactly one outer test fold. Four inner folds within outer training select rank/lambda by equal-domain mean whole-vertex error. Outer test identities and targets are excluded from model selection.',
    candidates: { ranks, lambdas, countPerOuterFold: ranks.length * lambdas.length },
    selectedByOuterFold, summaries, realDenseValidation,
    limitations: ['Both cohorts have prior project use and this is exploratory cross-validation, not a pristine external test.',
      'AST inputs are controlled renders; neither cohort establishes phone-photo performance.',
      'The method is an offline shape correction research baseline, not a product-path change.'],
    rows: rows.map((r, i) => ({ dataset: r.dataset, subject: r.subject, outerFold: foldOf.get(i),
      baselineWholeErrorMm: errorMm(r.x, r.y), correctedWholeErrorMm: errorMm(predictions[i], r.y),
      baselineNose12ErrorMm: errorMm(r.x, r.y, NOSE), correctedNose12ErrorMm: errorMm(predictions[i], r.y, NOSE) })),
  };
  await writeFile(outputPath, JSON.stringify(result, null, 2) + '\n');
  process.stdout.write(JSON.stringify({ output: outputPath, summaries, selectedByOuterFold }, null, 2) + '\n');
} finally { await server.close(); }
