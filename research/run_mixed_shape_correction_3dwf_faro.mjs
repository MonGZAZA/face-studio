/** Apply the frozen mixed correction to the exact 3DWF Faro pilot Face Studio mesh. */
import { createServer } from 'vite';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const data = resolve('research-data');
const sourcePath = resolve(data, '3dwf-dense-pilot-meshes.json');
const modelPath = resolve(data, 'realdenseface-shape-correction-mixed-predictions.json');
const outputPath = resolve(data, '3dwf-faro-scan1-mixed-correction.json');
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { correctSingleImage } = await server.ssrLoadModule('/src/research/singleImageCorrection.ts');
  const source = JSON.parse(await readFile(sourcePath, 'utf8'));
  const modelJson = JSON.parse(await readFile(modelPath, 'utf8'));
  const runtime = modelJson.runtimeModel;
  const model = { shape: { ...runtime.shape, mean: Float64Array.from(runtime.shape.mean),
    comps: runtime.shape.comps.map(row => Float64Array.from(row)), sigma: Float64Array.from(runtime.shape.sigma) },
    head: runtime.head.map(row => Float64Array.from(row)) };
  const row = source.rows.find(item => item.subject === 1);
  const outputRow = { subject: 1, inputPhotoSha256: row.inputPhotoSha256, rawPositionsCm: row.positionsCm,
    correctedPositionsCm: Array.from(correctSingleImage(model, Float64Array.from(row.positionsCm))) };
  const output = { dataset: '3DWF subject 1 Faro scan pilot', model: modelJson.dataset,
    trainingSubjects: modelJson.trainingSubjects, rank: modelJson.selected.rank, lambda: modelJson.selected.lambda,
    protocol: 'Frozen research-only correction applied to exact three-view Face Studio mesh; Faro scan and labels excluded from fitting and model selection.', rows: [outputRow] };
  await writeFile(outputPath, JSON.stringify(output, null, 2) + '\n');
  process.stdout.write(JSON.stringify({ output: outputPath, subject: 1, rank: output.rank, lambda: output.lambda }) + '\n');
} finally { await server.close(); }
