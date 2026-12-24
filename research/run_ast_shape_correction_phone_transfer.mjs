/**
 * Apply the AST-Face scan-supervised whole-shape correction to separate phone
 * photo cohorts. Hyperparameters are frozen from the earlier AST outer-fold
 * experiment; phone references are read only for scoring.
 */
import { createServer } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const root = resolve('.');
const data = resolve('research-data');
const outputPath = resolve(data, 'ast-shape-correction-phone-transfer.json');
const server = await createServer({
  configFile: resolve('vite.config.ts'),
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'error',
});

try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { trainSingleImageCorrection, correctSingleImage } =
    await server.ssrLoadModule('/src/research/singleImageCorrection.ts');
  const { thaiProfilePrior, THIN_PRIOR_DEPTH } =
    await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');

  const N = 468, N3 = N * 3;
  const ALA_R = 129, ALA_L = 358, EYE_R = 133, EYE_L = 362;
  const dist = (p, a, b) => Math.hypot(
    p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1], p[a * 3 + 2] - p[b * 3 + 2]);
  const ratio = p => dist(p, ALA_R, ALA_L) / dist(p, EYE_R, EYE_L);
  const sha = b => createHash('sha256').update(b).digest('hex');
  const f32 = (buffer, count) => new Float32Array(buffer.buffer, buffer.byteOffset, count);
  const observations = (landmarks, dimensions) => landmarks.map((values, index) => ({
    landmarks: Float32Array.from(values), width: dimensions[index][0], height: dimensions[index][1],
    weight: index === 0 ? 1.5 : 1,
  }));
  const phoneFuse = views => fuseShape(views, {
    perspective: false,
    priorShape: thaiProfilePrior(),
    priorDepth: THIN_PRIOR_DEPTH,
  }).positions;
  const dimsFromPng = async path => {
    const b = await readFile(path);
    return { width: b.readUInt32BE(16), height: b.readUInt32BE(20), sha256: sha(b) };
  };

  const baseManifestBytes = await readFile(resolve(data, 'ast-face-five-photo-ratio-baseline.json'));
  const baseManifestSha = sha(baseManifestBytes);
  const denseInputs = JSON.parse(await readFile(resolve(data, 'dense-benchmark/uvfacefusion/all/inputs.json'), 'utf8'));
  const astReplayBytes = await readFile(resolve(data, 'ast-face-five-photo-ratio-replay.json'));
  const astReplay = JSON.parse(astReplayBytes);
  if (astReplay.manifestSha256 !== denseInputs.baseline_sha256) {
    throw new Error('AST replay and frozen dense inputs refer to different source manifests');
  }
  const frozenImageHashes = new Map(denseInputs.input_images.map(([subject, view, digest]) => [`${subject}/${view}`, digest]));
  for (const [key, expected] of frozenImageHashes) {
    const [subject, view] = key.split('/');
    const image = await dimsFromPng(resolve(data, 'ratio-original-frames', subject, `${view}.png`));
    if (image.sha256 !== expected) throw new Error(`Frozen AST frame changed: ${key}`);
  }
  for (const row of astReplay.rows) {
    for (let view = 0; view < row.sha256.length; view++) {
      if (frozenImageHashes.get(`${row.subject}/${view}`) !== row.sha256[view]) {
        throw new Error(`AST detector replay hash differs from frozen pixels: ${row.subject}/${view}`);
      }
    }
  }
  const astTruthRaw = await readFile(resolve(data, 'ast-face/registered.f32'));
  const astTruth = f32(astTruthRaw, astTruthRaw.byteLength / 4);

  const trainX = [], trainY = [], trainSubjects = [];
  let astUsable = 0;
  for (const row of astReplay.rows) {
    if (row.landmarks?.length !== 5 || row.landmarks.some(v => v.length < N3)) continue;
    const pred = phoneFuse(observations(row.landmarks, Array(5).fill([640, 640])));
    trainX.push(Float64Array.from(pred));
    trainY.push(Float64Array.from(astTruth.subarray(row.subject * N3, (row.subject + 1) * N3)));
    trainSubjects.push(row.subject);
    astUsable++;
  }
  if (astUsable !== 96) throw new Error(`Expected 96 complete AST training subjects, found ${astUsable}`);
  // Select rank/lambda by subject-disjoint AST CV under the same app photo prior.
  // No Pan Shot references or features participate in this selection.
  const candidates = [10, 20, 30].flatMap(rank => [0.1, 1, 10].map(lambda => ({ rank, lambda, errors: [] })));
  const folds = [...new Set(trainSubjects.map(id => id % 5))].sort((a, b) => a - b);
  for (const candidate of candidates) {
    for (const fold of folds) {
      const train = trainSubjects.map((id, i) => ({ id, i })).filter(x => x.id % 5 !== fold).map(x => x.i);
      const test = trainSubjects.map((id, i) => ({ id, i })).filter(x => x.id % 5 === fold).map(x => x.i);
      const model = trainSingleImageCorrection(train.map(i => trainX[i]), train.map(i => trainY[i]), candidate.rank, candidate.lambda);
      for (const i of test) candidate.errors.push(Math.abs(ratio(correctSingleImage(model, trainX[i])) /
        ratio(trainY[i]) - 1) * 100);
    }
  }
  candidates.sort((a, b) => a.errors.reduce((x, y) => x + y, 0) / a.errors.length -
    b.errors.reduce((x, y) => x + y, 0) / b.errors.length);
  const selected = candidates[0];
  const blendAlphaGrid = [0, 0.25, 0.5, 0.75, 1];
  const blendOof = [];
  for (const fold of folds) {
    const train = trainSubjects.map((id, i) => ({ id, i })).filter(x => x.id % 5 !== fold).map(x => x.i);
    const test = trainSubjects.map((id, i) => ({ id, i })).filter(x => x.id % 5 === fold).map(x => x.i);
    const foldModel = trainSingleImageCorrection(train.map(i => trainX[i]), train.map(i => trainY[i]), selected.rank, selected.lambda);
    for (const i of test) blendOof.push({ raw: trainX[i], corrected: correctSingleImage(foldModel, trainX[i]), truth: ratio(trainY[i]) });
  }
  const blendScores = Object.fromEntries(blendAlphaGrid.map(alpha => [String(alpha), blendOof.reduce((sum, row) => {
    const mixed = Float64Array.from(row.raw, (value, i) => value + alpha * (row.corrected[i] - value));
    return sum + Math.abs(ratio(mixed) / row.truth - 1) * 100;
  }, 0) / blendOof.length]));
  const blendAlpha = Number(Object.keys(blendScores).sort((a, b) => blendScores[a] - blendScores[b])[0]);
  const model = trainSingleImageCorrection(trainX, trainY, selected.rank, selected.lambda);

  const results = {};
  for (const [dataset, manifestFile, replayFile, refsFile] of [
    ['pan-shot-final', 'pan-shot-final/input-manifest.json', 'pan-shot-final/face-studio-replay.json', 'pan-shot-final/ratio-results.json'],
    ['pan-shot-fresh', 'pan-shot-fresh/input-manifest.json', 'pan-shot-fresh/face-studio-replay.json', 'pan-shot-fresh/reference-results.json'],
  ]) {
    const manifest = JSON.parse(await readFile(resolve(data, manifestFile), 'utf8'));
    const replay = JSON.parse(await readFile(resolve(data, replayFile), 'utf8'));
    const refs = JSON.parse(await readFile(resolve(data, refsFile), 'utf8')).subjects;
    const manifestSha256 = sha(await readFile(resolve(data, manifestFile)));
    if (replay.manifestSha256 !== manifestSha256) throw new Error(`${dataset}: replay/manifest mismatch`);
    const manifestRows = new Map(manifest.rows.map(r => [String(r.subject), r]));
    const rows = [];
    for (const r of replay.rows) {
      const id = String(r.subject), subjectRef = refs[id]?.reference ?? refs[id];
      if (subjectRef?.ratio == null || !subjectRef.ratio_interval || r.landmarks?.length !== 5) continue;
      const original = manifestRows.get(id);
      if (!original || original.photos.length !== 5) throw new Error(`${dataset}/${id}: incomplete manifest row`);
      const dimensions = [];
      for (let i = 0; i < 5; i++) {
        const png = await dimsFromPng(resolve(data, dataset, 'captures', id, `${i}.png`));
        if (png.sha256 !== r.sha256[i] || png.sha256 !== original.photos[i].sha256) {
          throw new Error(`${dataset}/${id}/${i}: capture hash mismatch`);
        }
        dimensions.push([png.width, png.height]);
      }
      const input = phoneFuse(observations(r.landmarks, dimensions));
      const corrected = correctSingleImage(model, input);
      const blended = Float64Array.from(input, (value, i) => value + blendAlpha * (corrected[i] - value));
      const inputRatio = ratio(input), correctedRatio = ratio(corrected), blendedRatio = ratio(blended);
      rows.push({ subject: Number(id), reference: subjectRef.ratio,
        referenceInterval: subjectRef.ratio_interval, storedFaceStudioRatio: r.ratio,
        recomputedAppPipelineRatio: inputRatio, correctedRatio, astCvSelectedBlendedRatio: blendedRatio,
        rawApePercent: Math.abs(inputRatio / subjectRef.ratio - 1) * 100,
        correctedApePercent: Math.abs(correctedRatio / subjectRef.ratio - 1) * 100,
        blendedApePercent: Math.abs(blendedRatio / subjectRef.ratio - 1) * 100 });
    }
    if (!rows.length) throw new Error(`${dataset}: no scan-reference rows matched the five-view replay`);
    const values = rows.map(r => r.reference), raw = rows.map(r => r.recomputedAppPipelineRatio), corrected = rows.map(r => r.astCvSelectedBlendedRatio);
    const mape = (p, t) => p.reduce((sum, v, i) => sum + Math.abs(v / t[i] - 1) * 100, 0) / p.length;
    const delta = rows.map(r => r.blendedApePercent - r.rawApePercent);
    let state = 20261222;
    const random = () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 4294967296; };
    const boot = Array.from({ length: 20000 }, () => {
      let sum = 0;
      for (let i = 0; i < delta.length; i++) sum += delta[Math.floor(random() * delta.length)];
      return sum / delta.length;
    }).sort((a, b) => a - b);
    const intervalSamples = [];
    let intervalState = 20261223;
    const intervalRandom = () => { intervalState = (Math.imul(intervalState, 1664525) + 1013904223) >>> 0; return intervalState / 4294967296; };
    for (let draw = 0; draw < 20000; draw++) {
      let sum = 0;
      for (const row of rows) {
        const [lo, hi] = row.referenceInterval;
        const truth = lo + (hi - lo) * intervalRandom();
        sum += (Math.abs(row.astCvSelectedBlendedRatio / truth - 1) - Math.abs(row.recomputedAppPipelineRatio / truth - 1)) * 100;
      }
      intervalSamples.push(sum / rows.length);
    }
    intervalSamples.sort((a, b) => a - b);
    results[dataset] = {
      subjects: rows.length,
      rawMapePercent: mape(raw, values),
      fullCorrectionMapePercent: mape(rows.map(r => r.correctedRatio), values),
      astCvBlendedMapePercent: mape(corrected, values),
      astCvBlendedMinusRawMapePp: delta.reduce((a, b) => a + b, 0) / delta.length,
      pairedSubjectBootstrapCi95Pp: [boot[Math.floor(boot.length * .025)], boot[Math.floor(boot.length * .975)]],
      referenceIntervalSampledMeanDeltaPp: intervalSamples.reduce((a, b) => a + b, 0) / intervalSamples.length,
      referenceIntervalSampledCi95Pp: [intervalSamples[Math.floor(intervalSamples.length * .025)], intervalSamples[Math.floor(intervalSamples.length * .975)]],
      storedRatioParityMeanAbsolutePercent: rows.reduce((sum, row) => sum + Math.abs(row.recomputedAppPipelineRatio / row.storedFaceStudioRatio - 1) * 100, 0) / rows.length,
      subjectsImprovedAtMidpoint: rows.filter(r => r.blendedApePercent < r.rawApePercent).length,
      rows,
    };
  }

  const output = {
    method: 'AST-Face trained full-shape PCA/ridge correction, applied to Pan Shot replay meshes',
    astTrainingSubjects: astUsable,
    modelHyperparameters: { pcaRank: selected.rank, ridgeLambda: selected.lambda, selection: 'minimum five-fold subject-disjoint AST MAPE under the app photo prior; phone labels were not used' },
    astFiveFoldRatioMapePercentByCandidate: Object.fromEntries(candidates.map(c => [`${c.rank}/${c.lambda}`,
      c.errors.reduce((a, b) => a + b, 0) / c.errors.length])),
    astCvSelectedGeometryBlendAlpha: blendAlpha,
    astFiveFoldBlendMapePercentByAlpha: blendScores,
    fusionProtocol: 'Re-fused detector landmarks with five views, frontal weight 1.5, measured PNG dimensions, orthographic photo mode, and the app Thai thin-profile depth prior. The replay does not retain detector transformation matrices or original sharpness weights, so stored-ratio parity is reported as an implementation fidelity check.',
    references: 'Pan Shot Kinect-derived ratio midpoints and reference intervals; no Pan Shot labels enter the AST correction fit.',
    astBaselineManifestSha256: baseManifestSha,
    denseBenchmarkFrozenSourceManifestSha256: denseInputs.baseline_sha256,
    panShotFinalManifestSha256: sha(await readFile(resolve(data, 'pan-shot-final/input-manifest.json'))),
    panShotFreshManifestSha256: sha(await readFile(resolve(data, 'pan-shot-fresh/input-manifest.json'))),
    results,
  };
  await writeFile(outputPath, JSON.stringify(output, null, 2) + '\n');
  console.log(JSON.stringify({ output: outputPath, results: Object.fromEntries(Object.entries(results).map(([k, v]) => [k, Object.fromEntries(Object.entries(v).filter(([key]) => key !== 'rows'))])) }, null, 2));
} finally {
  await server.close();
}
