/**
 * Freeze the AST-Face-trained nasal patch model and transfer it to the
 * independent four-subject 3dMDLab photo/scan pilot without scan adaptation.
 * Hyperparameters come only from nested AST outer-fold selections.
 */
import { createServer } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const root = resolve('.');
const data = resolve('research-data');
const outputPath = resolve(data, '3dmdlab-face-studio-nasal-patch-transfer.json');
const server = await createServer({
  configFile: resolve('vite.config.ts'),
  server: { middlewareMode: true }, appType: 'custom', logLevel: 'error',
});

try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { trainSingleImageCorrection, correctSingleImage } =
    await server.ssrLoadModule('/src/research/singleImageCorrection.ts');
  const { trainNasalPatchCorrection, correctNasalPatch } =
    await server.ssrLoadModule('/src/research/nasalPatchCorrection.ts');
  const N3 = 468 * 3;
  const hash = bytes => createHash('sha256').update(bytes).digest('hex');
  const replayBytes = await readFile(resolve(data, 'ast-face-five-photo-ratio-replay.json'));
  const replay = JSON.parse(replayBytes);
  const truthBytes = await readFile(resolve(data, 'ast-face/registered.f32'));
  const allTruth = new Float32Array(truthBytes.buffer, truthBytes.byteOffset, truthBytes.byteLength / 4);
  const subjectCount = allTruth.length / N3;
  if (!Number.isInteger(subjectCount)) throw new Error('AST registered shape file has invalid length');

  const usable = replay.rows.filter(row => row.landmarks?.length === 5 && row.landmarks.every(view => view.length === N3));
  if (usable.length !== 96) throw new Error(`Expected 96 AST training rows; found ${usable.length}`);
  const observed = usable.map(row => {
    if (row.subject < 0 || row.subject >= subjectCount) throw new Error(`Invalid AST subject ${row.subject}`);
    const views = row.landmarks.map((values, index) => ({
      landmarks: Float32Array.from(values), width: 640, height: 640,
      distanceCm: 35, weight: index === 0 ? 1.5 : 1,
    }));
    return Float64Array.from(fuseShape(views).positions);
  });
  const truth = usable.map(row => Float64Array.from(allTruth.subarray(row.subject * N3, (row.subject + 1) * N3)));

  // Freeze the modal setting selected by AST-only nested outer folds. No
  // 3dMDLab scan or label is read until after the models have been fitted.
  const globalRank = 30, globalLambda = 1;
  const patchLambda = 100, patchSigmaCm = 0.15, patchStrength = 0.25;
  const globalModel = trainSingleImageCorrection(observed, truth, globalRank, globalLambda);
  const patchModel = trainNasalPatchCorrection(observed, truth, globalRank, patchLambda, patchSigmaCm);

  const external = JSON.parse(await readFile(resolve(data, '3dmdlab-face-studio-ast-shape-transfer.json'), 'utf8'));
  const externalMeshes = JSON.parse(await readFile(resolve(data, '3dmdlab-face-studio-meshes.json'), 'utf8'));
  const externalMeshBySubject = new Map(externalMeshes.rows.map(row => [row.subject, row]));
  if (external.trainingSubjects !== 96 || external.trainingDataset !== 'AST-Face registered 468-point meshes and exact five-view Face Studio fusions') {
    throw new Error('Unexpected AST transfer provenance');
  }
  const rows = external.rows.map(row => {
    const sourceRow = externalMeshBySubject.get(row.subject);
    if (!sourceRow) throw new Error(`Missing exact-frame external mesh for subject ${row.subject}`);
    const input = Float64Array.from(row.rawPositionsCm);
    const global = correctSingleImage(globalModel, input);
    if (global.length !== row.correctedPositionsCm.length) throw new Error(`Mesh length mismatch for subject ${row.subject}`);
    const patch = correctNasalPatch(patchModel, input, global, patchStrength);
    return { subject: row.subject, inputSha256: sourceRow.inputSha256,
      rawPositionsCm: row.rawPositionsCm, globalCorrectedPositionsCm: Array.from(global),
      nasalPatchPositionsCm: Array.from(patch),
      ratio: Math.hypot(patch[129 * 3] - patch[358 * 3], patch[129 * 3 + 1] - patch[358 * 3 + 1], patch[129 * 3 + 2] - patch[358 * 3 + 2]) /
        Math.hypot(patch[133 * 3] - patch[362 * 3], patch[133 * 3 + 1] - patch[362 * 3 + 1], patch[133 * 3 + 2] - patch[362 * 3 + 2]) };
  });
  const output = {
    dataset: 'AST-Face trained nasal patch transferred to 3dMDLab real scans',
    trainingSubjects: usable.length,
    trainingReplaySha256: hash(replayBytes),
    trainingTruthSha256: hash(truthBytes),
    trainingHyperparameters: { globalRank, globalLambda, patchLambda, patchSigmaCm, patchStrength,
      selection: 'modal values from AST-only nested outer folds; selected without 3dMDLab labels' },
    externalSubjects: rows.length,
    '3dmdLabAdaptation': false,
    rows,
  };
  await writeFile(outputPath, JSON.stringify(output, null, 2) + '\n');
  console.log(JSON.stringify({ output: outputPath, trainingSubjects: usable.length,
    externalSubjects: rows.length, trainingHyperparameters: output.trainingHyperparameters }, null, 2));
} finally {
  await server.close();
}
