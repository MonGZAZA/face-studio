/** Apply the frozen mixed-domain correction to exact-frame 3dMDLab Face Studio meshes. */
import { createServer } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const data = resolve('research-data');
const sourcePath = resolve(data, '3dmdlab-face-studio-meshes.json');
const modelPath = resolve(data, 'realdenseface-shape-correction-mixed-predictions.json');
const outputPath = resolve(data, '3dmdlab-mixed-shape-correction.json');
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { correctSingleImage } = await server.ssrLoadModule('/src/research/singleImageCorrection.ts');
  const meshFile = await readFile(sourcePath);
  const meshes = JSON.parse(meshFile.toString('utf8'));
  const modelJson = JSON.parse(await readFile(modelPath, 'utf8'));
  const runtime = modelJson.runtimeModel;
  const model = {
    shape: { ...runtime.shape, mean: Float64Array.from(runtime.shape.mean),
      comps: runtime.shape.comps.map(row => Float64Array.from(row)), sigma: Float64Array.from(runtime.shape.sigma) },
    head: runtime.head.map(row => Float64Array.from(row)),
  };
  const rows = meshes.rows.map(row => ({ subject: row.subject,
    rawPositionsCm: row.geometry.positionsCm,
    correctedPositionsCm: Array.from(correctSingleImage(model, Float64Array.from(row.geometry.positionsCm))),
  }));
  const output = { dataset: 'iBUG 3dMDLab real', model: modelJson.dataset,
    trainingSubjects: modelJson.trainingSubjects, rank: modelJson.selected.rank, lambda: modelJson.selected.lambda,
    inputSha256: createHash('sha256').update(meshFile).digest('hex'),
    protocol: 'Frozen AST-Face and RealDenseFace scan-supervised mixed correction; no 3dMDLab scan used for fitting or selection.', rows };
  await writeFile(outputPath, JSON.stringify(output, null, 2) + '\n');
  process.stdout.write(JSON.stringify({ output: outputPath, subjects: rows.length, rank: output.rank, lambda: output.lambda }, null, 2) + '\n');
} finally { await server.close(); }
