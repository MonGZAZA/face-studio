import { solveLinear } from '../reconstruct/math';
import { LM } from '../core/landmarks';
import { buildShapeModel } from './shapeModel';

const N3 = 468 * 3;
export interface AlarWidthModel { mean: Float64Array; comps: Float64Array[]; head: Float64Array }

function features(model: AlarWidthModel, points: ArrayLike<number>): Float64Array {
  const out = new Float64Array(model.comps.length);
  for (let c = 0; c < model.comps.length; c++) for (let d = 0; d < N3; d++) out[c] += model.comps[c][d] * (points[d] - model.mean[d]);
  return out;
}
function width(points: ArrayLike<number>): number {
  const i = LM.alaRight * 3, j = LM.alaLeft * 3;
  return Math.hypot(points[i] - points[j], points[i + 1] - points[j + 1], points[i + 2] - points[j + 2]);
}

/** Fit a fold-local ridge predictor for 3D alar width from the full input shape. */
export function trainAlarWidthCorrection(inputs: Float64Array[], truth: Float64Array[], rank: number, lambda: number): AlarWidthModel {
  if (!inputs.length || inputs.length !== truth.length) throw new Error('alar width correction: input/truth length mismatch');
  const shape = buildShapeModel(truth, Math.min(rank, truth.length - 1));
  const model: AlarWidthModel = { mean: shape.mean, comps: shape.comps, head: new Float64Array(shape.comps.length + 1) };
  const k = model.comps.length, n = inputs.length;
  const x = inputs.map(points => features(model, points));
  const gram = new Float64Array((k + 1) * (k + 1));
  const rhs = new Float64Array(k + 1);
  for (let i = 0; i <= k; i++) {
    for (let j = 0; j <= k; j++) for (let r = 0; r < n; r++) gram[i * (k + 1) + j] += (i === k ? 1 : x[r][i]) * (j === k ? 1 : x[r][j]);
    for (let r = 0; r < n; r++) rhs[i] += (i === k ? 1 : x[r][i]) * width(truth[r]);
  }
  for (let i = 0; i < k; i++) gram[i * (k + 1) + i] += lambda * n / 100;
  model.head = solveLinear(gram, rhs, k + 1) ?? model.head;
  return model;
}

/** Replace only the two alar points while preserving their current center and 3D axis. */
export function correctAlarWidth(model: AlarWidthModel, featurePoints: ArrayLike<number>, points: ArrayLike<number>): Float64Array {
  const f = features(model, featurePoints);
  let target = model.head[f.length];
  for (let i = 0; i < f.length; i++) target += model.head[i] * f[i];
  if (!Number.isFinite(target)) return Float64Array.from(points);
  const out = Float64Array.from(points);
  const r = LM.alaRight * 3, l = LM.alaLeft * 3;
  const axis = [out[l] - out[r], out[l + 1] - out[r + 1], out[l + 2] - out[r + 2]];
  const length = Math.hypot(...axis);
  if (length < 1e-8) return out;
  const center = [(out[r] + out[l]) / 2, (out[r + 1] + out[l + 1]) / 2, (out[r + 2] + out[l + 2]) / 2];
  const half = Math.max(0, target) / (2 * length);
  for (let d = 0; d < 3; d++) {
    out[r + d] = center[d] - axis[d] * half;
    out[l + d] = center[d] + axis[d] * half;
  }
  return out;
}
