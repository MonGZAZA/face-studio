/**
 * Subject-held-out single-image shape correction.
 *
 * This research module maps an aligned detector shape to a registered identity
 * shape in a PCA subspace. It is intentionally separate from the production
 * reconstruction path until dense-scan validation confirms that the learned
 * correction generalises beyond AST-Face.
 */
import { solveLinear } from '../reconstruct/math';
import { buildShapeModel, type ShapeModel } from './shapeModel';

const N3 = 468 * 3;

export interface SingleImageCorrectionModel {
  shape: ShapeModel;
  /** One affine ridge head per output PCA coefficient: k input weights + bias. */
  head: Float64Array[];
}

function project(shape: ShapeModel, x: ArrayLike<number>): Float64Array {
  const a = new Float64Array(shape.comps.length);
  for (let c = 0; c < shape.comps.length; c++) for (let d = 0; d < N3; d++) a[c] += shape.comps[c][d] * (x[d] - shape.mean[d]);
  return a;
}

/** Train on registered identities. All samples belonging to one identity must stay in the same fold. */
export function trainSingleImageCorrection(observed: Float64Array[], truth: Float64Array[], maxK = 30, lambda = 1): SingleImageCorrectionModel {
  if (!truth.length || truth.length !== observed.length) throw new Error('single-image correction: observed/truth length mismatch');
  const shape = buildShapeModel(truth, Math.min(maxK, truth.length - 1));
  const k = shape.comps.length, m = observed.length;
  const A = observed.map((x) => project(shape, x));
  const B = truth.map((x) => project(shape, x));
  const G = new Float64Array((k + 1) * (k + 1));
  for (let i = 0; i <= k; i++) for (let j = i; j <= k; j++) {
    let s = 0; for (let r = 0; r < m; r++) s += (i < k ? A[r][i] : 1) * (j < k ? A[r][j] : 1);
    G[i * (k + 1) + j] = G[j * (k + 1) + i] = s;
  }
  for (let i = 0; i < k; i++) G[i * (k + 1) + i] += lambda * (m / 100);
  const head: Float64Array[] = [];
  for (let o = 0; o < k; o++) {
    const rhs = new Float64Array(k + 1);
    for (let i = 0; i <= k; i++) for (let r = 0; r < m; r++) rhs[i] += (i < k ? A[r][i] : 1) * B[r][o];
    head.push(solveLinear(G, rhs, k + 1) ?? new Float64Array(k + 1));
  }
  return { shape, head };
}

export function correctSingleImage(model: SingleImageCorrectionModel, observed: ArrayLike<number>): Float64Array {
  const a = project(model.shape, observed), k = model.shape.comps.length;
  const coeff = new Float64Array(k);
  for (let o = 0; o < k; o++) { let v = model.head[o][k]; for (let c = 0; c < k; c++) v += model.head[o][c] * a[c]; coeff[o] = v; }
  const out = Float64Array.from(model.shape.mean);
  for (let c = 0; c < k; c++) for (let d = 0; d < N3; d++) out[d] += coeff[c] * model.shape.comps[c][d];
  return out;
}
