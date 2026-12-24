/** Apply a frozen mixed-domain shape correction to independent Multiface captures. */
import { createServer } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const data = resolve('research-data');
const modelPath = resolve(data, 'realdenseface-shape-correction-mixed-predictions.json');
const outputPath = resolve(data, 'realdenseface-shape-correction-multiface-predictions.json');
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { thaiProfilePrior, THIN_PRIOR_DEPTH } = await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const { estimatePose } = await server.ssrLoadModule('/src/scan/pose.ts');
  const { correctSingleImage, trainSingleImageCorrection } = await server.ssrLoadModule('/src/research/singleImageCorrection.ts');
  const modelJson = JSON.parse(await readFile(modelPath, 'utf8'));
  const model = {
    shape: { ...modelJson.runtimeModel.shape,
      mean: Float64Array.from(modelJson.runtimeModel.shape.mean),
      comps: modelJson.runtimeModel.shape.comps.map(row => Float64Array.from(row)),
      sigma: Float64Array.from(modelJson.runtimeModel.shape.sigma) },
    head: modelJson.runtimeModel.head.map(row => Float64Array.from(row)),
  };
  const digest = bytes => createHash('sha256').update(bytes).digest('hex');
  const distance = (p, a, b) => Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1], p[a * 3 + 2] - p[b * 3 + 2]);
  const ratio = p => distance(p, 129, 358) / distance(p, 133, 362);
  const fuse = landmarks => fuseShape(landmarks.map((values, view) => ({ landmarks: Float32Array.from(values),
    width: 640, height: 640, weight: view === 0 ? 1.5 : 1 })),
    { perspective: false, priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH }).positions;

  const astReplayBytes = await readFile(resolve(data, 'ast-face-five-photo-ratio-replay.json'));
  const astReplay = JSON.parse(astReplayBytes);
  const frozenInputs = JSON.parse(await readFile(resolve(data, 'dense-benchmark/uvfacefusion/all/inputs.json'), 'utf8'));
  if (astReplay.manifestSha256 !== frozenInputs.baseline_sha256) throw new Error('AST replay/frozen-input mismatch');
  const frozenHashes = new Map(frozenInputs.input_images.map(([subject, view, hash]) => [`${subject}/${view}`, hash]));
  const astBytes = await readFile(resolve(data, 'ast-face/registered.f32'));
  const astTruth = new Float32Array(astBytes.buffer, astBytes.byteOffset, astBytes.byteLength / 4);
  const astX = [], astY = [];
  for (const row of astReplay.rows) {
    if (row.landmarks?.length !== 5 || row.landmarks.some(view => view.length < 468 * 3)) continue;
    for (let view = 0; view < 5; view++) if (frozenHashes.get(`${row.subject}/${view}`) !== row.sha256[view]) throw new Error(`AST hash mismatch ${row.subject}/${view}`);
    const start = Number(row.subject) * 468 * 3;
    astX.push(Float64Array.from(fuse(row.landmarks)));
    astY.push(Float64Array.from(astTruth.subarray(start, start + 468 * 3)));
  }
  if (astX.length !== 96) throw new Error(`Expected 96 AST identities, got ${astX.length}`);
  const realRows = JSON.parse(await readFile(resolve(data, 'realdenseface-shape-correction-targets.json'), 'utf8')).datasets.train.rows;
  const realModel = trainSingleImageCorrection(realRows.map(row => Float64Array.from(row.positionsCm)),
    realRows.map(row => Float64Array.from(row.targetPositionsCm)), 50, 1);
  const astModel = trainSingleImageCorrection(astX, astY, 30, 1);
  const results = [];
  const viewWeights = JSON.parse(await readFile(resolve(data, 'multiface-production-view-weights.json'), 'utf8'));
  for (const dataset of ['multiface-holdout', 'multiface-expansion', 'multiface-fresh-v2']) {
    const root = resolve(data, dataset);
    const manifestBytes = await readFile(resolve(root, 'input-manifest.json'));
    const manifest = JSON.parse(manifestBytes);
    const replay = JSON.parse(await readFile(resolve(root, 'face-studio-replay.json'), 'utf8'));
    const production = JSON.parse(await readFile(resolve(root, 'face-studio-production.json'), 'utf8'));
    const productionById = new Map(production.rows.map(row => [String(row.subject), row]));
    const weightsById = new Map(viewWeights.rows.filter(row => row.dataset === dataset).map(row => [row.subject, row]));
    if (replay.manifestSha256 !== digest(manifestBytes)) throw new Error(`${dataset}: replay/manifest mismatch`);
    const replayById = new Map(replay.rows.map(row => [String(row.subject), row]));
    for (const item of manifest.rows) {
      const id = String(item.subject), row = replayById.get(id);
      if (!row || row.landmarks?.length !== 5 || item.photos?.length !== 5) continue;
      const observations = [];
      const poses = [];
      for (let view = 0; view < 5; view++) {
        const bytes = await readFile(resolve(root, 'captures', id, `${view}.png`));
        const hash = digest(bytes);
        if (hash !== row.sha256[view] || (item.photos[view].sha256 && hash !== item.photos[view].sha256)) {
          throw new Error(`${dataset}/${id}/${view}: capture hash mismatch`);
        }
        const landmarks = Float32Array.from(row.landmarks[view]);
        const width = bytes.readUInt32BE(16), height = bytes.readUInt32BE(20);
        observations.push({ landmarks, width, height });
        poses.push(estimatePose(landmarks, width, height));
      }
      const productionRow = productionById.get(id);
      const qualityRow = weightsById.get(id);
      if (!productionRow || !qualityRow) throw new Error(`${dataset}/${id}: missing production record or quality weights`);
      const nearFront = poses.map((pose, index) => ({ pose, index })).filter(({ pose }) =>
        Math.abs(pose.yawDeg) <= 8 && Math.abs(pose.pitchDeg) <= 10);
      const ref = nearFront.length
        ? nearFront.sort((a, b) => qualityRow.sharpness[b.index] - qualityRow.sharpness[a.index])[0].index
        : poses.map((pose, index) => ({ pose, index, sharpness: qualityRow.sharpness[index] }))
          .sort((a, b) => Math.hypot(a.pose.yawDeg, a.pose.pitchDeg) - Math.hypot(b.pose.yawDeg, b.pose.pitchDeg)
            || b.sharpness - a.sharpness)[0].index;
      const raw = fuseShape(observations.map((view, index) => ({ ...view,
        weight: qualityRow.quality[index] * (index === ref ? 1.5 : 1),
      })), { perspective: false, priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH }).positions;
      const corrected = correctSingleImage(model, raw);
      const astCorrected = correctSingleImage(astModel, raw);
      const realCorrected = correctSingleImage(realModel, raw);
      results.push({ dataset, subject: id, identity: item.identity,
        storedFaceStudioRatio: row.ratio, rawRatio: ratio(raw), astCorrectedRatio: ratio(astCorrected),
        currentProductionPhotoSettingsRatio: productionRow.estimates['Five views, photo settings'].ratio,
        realDenseCorrectedRatio: ratio(realCorrected), mixedCorrectedRatio: ratio(corrected), correctedRatio: ratio(corrected),
        rawPositionsCm: Array.from(raw), mixedCorrectedPositionsCm: Array.from(corrected),
        inputManifestSha256: digest(manifestBytes), photoSha256: row.sha256 });
    }
  }
  const output = { method: modelJson.dataset, protocol: 'Frozen mixed AST-Face/RealDenseFace model; exact five-view Face Studio fusion with Thai profile and depth-1 prior; all three Multiface cohorts held out from model training and selection.', rows: results };
  await writeFile(outputPath, JSON.stringify(output, null, 2) + '\n');
  process.stdout.write(JSON.stringify({ output: outputPath, subjects: results.length,
    datasets: Object.fromEntries(['multiface-holdout', 'multiface-expansion', 'multiface-fresh-v2'].map(name => [name, results.filter(row => row.dataset === name).length])) }, null, 2) + '\n');
} finally { await server.close(); }
