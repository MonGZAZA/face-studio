/**
 * Test a scan-supervised, spatially adaptive blend of the RealDenseFace
 * whole-shape correction. All spatial weights are fitted from cross-fitted
 * training predictions; the official validation scans are scored once.
 */
import { createServer } from 'vite';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const root = resolve('research-data');
const source = JSON.parse(await readFile(resolve(root, 'realdenseface-shape-correction-targets.json'), 'utf8'));
const train = source.datasets.train.rows;
const validation = source.datasets.validation.rows;
const server = await createServer({ configFile: resolve('vite.config.ts'), server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { trainSingleImageCorrection, correctSingleImage } = await server.ssrLoadModule('/src/research/singleImageCorrection.ts');
  const { CANONICAL_TRIANGLES } = await server.ssrLoadModule('/src/data/canonicalFace.ts');
  const x = train.map(r => Float64Array.from(r.positionsCm));
  const y = train.map(r => Float64Array.from(r.targetPositionsCm));
  const folds = 5, rank = 50, lambda = 1, n = 468, d = n * 3;
  const cvPrediction = Array(train.length);
  for (let fold = 0; fold < folds; fold++) {
    const fit = train.map((r, i) => i).filter(i => Number(train[i].subject) % folds !== fold);
    const held = train.map((r, i) => i).filter(i => Number(train[i].subject) % folds === fold);
    const model = trainSingleImageCorrection(fit.map(i => x[i]), fit.map(i => y[i]), rank, lambda);
    for (const i of held) cvPrediction[i] = correctSingleImage(model, x[i]);
  }
  if (cvPrediction.some(p => !p) || validation.length !== 11) throw new Error(`Unexpected split: train=${train.length}, validation=${validation.length}`);

  // Triangular adjacency smooths the learned per-vertex shrinkage, rather than
  // smoothing the predicted mesh and thereby changing its high-frequency shape.
  const neighbors = Array.from({ length: n }, () => new Set());
  for (let i = 0; i < CANONICAL_TRIANGLES.length; i += 3) {
    const tri = [CANONICAL_TRIANGLES[i], CANONICAL_TRIANGLES[i + 1], CANONICAL_TRIANGLES[i + 2]];
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) if (a !== b) neighbors[tri[a]].add(tri[b]);
  }
  const smooth = (input, steps) => {
    let a = Float64Array.from(input);
    for (let step = 0; step < steps; step++) {
      const b = new Float64Array(n);
      for (let v = 0; v < n; v++) {
        let sum = a[v], count = 1;
        for (const u of neighbors[v]) { sum += a[u]; count++; }
        b[v] = sum / count;
      }
      a = b;
    }
    return a;
  };
  const fitAlpha = indices => {
    const numerator = new Float64Array(n), denominator = new Float64Array(n);
    let globalNum = 0, globalDen = 0;
    for (const i of indices) for (let v = 0; v < n; v++) {
      let dot = 0, norm = 0;
      for (let axis = 0; axis < 3; axis++) {
        const j = v * 3 + axis, delta = cvPrediction[i][j] - x[i][j];
        dot += delta * (y[i][j] - x[i][j]); norm += delta * delta;
      }
      numerator[v] += dot; denominator[v] += norm; globalNum += dot; globalDen += norm;
    }
    const global = Math.max(0, Math.min(1, globalNum / Math.max(globalDen, 1e-12)));
    const local = Float64Array.from({ length: n }, (_, v) => Math.max(0, Math.min(1, numerator[v] / Math.max(denominator[v], 1e-12))));
    return { global, local };
  };
  const applyAlpha = (base, correction, alpha) => Float64Array.from(base, (value, j) => value + alpha[Math.floor(j / 3)] * (correction[j] - value));
  const error = (prediction, truth) => {
    let total = 0;
    for (let v = 0; v < n; v++) total += Math.hypot(prediction[v * 3] - truth[v * 3], prediction[v * 3 + 1] - truth[v * 3 + 1], prediction[v * 3 + 2] - truth[v * 3 + 2]);
    return total / n * 10;
  };
  const candidates = [];
  for (const shrink of [0, .25, .5, .75, 1]) for (const smoothSteps of [0, 1, 2, 4, 8]) {
    const errors = [];
    for (let fold = 0; fold < folds; fold++) {
      const fit = train.map((r, i) => i).filter(i => Number(train[i].subject) % folds !== fold);
      const held = train.map((r, i) => i).filter(i => Number(train[i].subject) % folds === fold);
      const { global, local } = fitAlpha(fit);
      const field = smooth(local, smoothSteps);
      const alpha = Float64Array.from(field, value => global + shrink * (value - global));
      for (const i of held) errors.push(error(applyAlpha(x[i], cvPrediction[i], alpha), y[i]));
    }
    candidates.push({ shrink, smoothSteps, meanVertexErrorMm: errors.reduce((a, b) => a + b, 0) / errors.length });
  }
  candidates.sort((a, b) => a.meanVertexErrorMm - b.meanVertexErrorMm);
  const selected = candidates[0];
  const { global, local } = fitAlpha(train.map((_, i) => i));
  const field = smooth(local, selected.smoothSteps);
  const alpha = Float64Array.from(field, value => Math.max(0, Math.min(1, global + selected.shrink * (value - global))));
  const model = trainSingleImageCorrection(x, y, rank, lambda);
  const rows = validation.map(row => {
    const raw = Float64Array.from(row.positionsCm), correction = correctSingleImage(model, raw);
    const candidate = applyAlpha(raw, correction, alpha);
    return { ...row, correctedPositionsCm: Array.from(correction), blendedPositionsCm: Array.from(candidate), spatialAlpha: Array.from(alpha) };
  });
  const result = {
    dataset: 'RealDenseFace-Ava256 held-out validation', trainingSubjects: train.length, validationSubjects: rows.length,
    selectionProtocol: 'Fixed rank-50 lambda-1 scan-supervised shape corrector. Five-fold subject-held-out predictions are generated for training identities. A per-vertex scalar blend is estimated from those cross-fitted residuals, shrunk toward one global scalar and smoothed over canonical mesh adjacency. Shrinkage and smoothing steps are selected by a second five-fold split of the cross-fitted training predictions. The 11 complete Face Studio validation identities are excluded from all fitting and selection.',
    baseline: { rank, lambda, crossFittedMeanVertexErrorMm: candidates.find(c => c.shrink === 0 && c.smoothSteps === 0).meanVertexErrorMm },
    selected, globalAlpha: global, candidates, rows,
  };
  const output = resolve(root, 'realdenseface-spatial-shrinkage-predictions.json');
  await writeFile(output, JSON.stringify(result) + '\n');
  console.log(JSON.stringify({ output, trainingSubjects: train.length, validationSubjects: rows.length, baseline: result.baseline, selected, globalAlpha: global, alphaRange: [Math.min(...alpha), Math.max(...alpha)] }, null, 2));
} finally { await server.close(); }
