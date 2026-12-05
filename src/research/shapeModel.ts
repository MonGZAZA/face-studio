/**
 * RESEARCH BRANCH ONLY. A small statistical shape model (PCA) of the 468-vertex face built from registered
 * scans, in the generic face's own topology, frame and size. Used as a prior stronger than "the average face":
 * it knows which combinations of nose / lip / chin shape occur together in real faces.
 */
import { jacobiEigen, solveLinear } from '../reconstruct/math';

export interface ShapeModel {
  dim: number;
  mean: Float64Array;
  /** k x dim orthonormal components (row per component). */
  comps: Float64Array[];
  /** Standard deviation of the scores along each component. */
  sigma: Float64Array;
}

/** PCA through the m x m Gram matrix (m = number of faces), keeping at most `maxK` components. */
export function buildShapeModel(faces: Float64Array[], maxK = 40): ShapeModel {
  const m = faces.length, dim = faces[0].length;
  const mean = new Float64Array(dim);
  for (const f of faces) for (let d = 0; d < dim; d++) mean[d] += f[d] / m;
  const X = faces.map((f) => { const x = new Float64Array(dim); for (let d = 0; d < dim; d++) x[d] = f[d] - mean[d]; return x; });
  const G = new Float64Array(m * m);
  for (let i = 0; i < m; i++) for (let j = i; j < m; j++) {
    let s = 0; for (let d = 0; d < dim; d++) s += X[i][d] * X[j][d];
    G[i * m + j] = G[j * m + i] = s / (m - 1);
  }
  const { values, vectors } = jacobiEigen(G, m);
  const order = Array.from({ length: m }, (_, i) => i).sort((a, b) => values[b] - values[a]).filter((i) => values[i] > 1e-9).slice(0, Math.min(maxK, m - 1));
  const comps: Float64Array[] = [], sigma = new Float64Array(order.length);
  order.forEach((idx, c) => {
    const u = new Float64Array(dim);
    for (let i = 0; i < m; i++) { const w = vectors[i * m + idx]; for (let d = 0; d < dim; d++) u[d] += w * X[i][d]; }
    let n = 0; for (let d = 0; d < dim; d++) n += u[d] * u[d];
    n = Math.sqrt(n) || 1;
    for (let d = 0; d < dim; d++) u[d] /= n;
    comps.push(u); sigma[c] = Math.sqrt(values[idx]);
  });
  return { dim, mean, comps, sigma };
}

/**
 * The model face closest to `target` in a weighted ridge sense:
 * minimise sum_d w_d (target_d - mean_d - sum_i c_i u_id)^2 + mu * sum_i (c_i / sigma_i)^2.
 */
export function fitShapeModel(model: ShapeModel, target: ArrayLike<number>, weights: ArrayLike<number>, mu: number): Float64Array {
  const k = model.comps.length, dim = model.dim;
  const A = new Float64Array(k * k), b = new Float64Array(k);
  const wu = model.comps.map((u) => { const r = new Float64Array(dim); for (let d = 0; d < dim; d++) r[d] = weights[d] * u[d]; return r; });
  for (let i = 0; i < k; i++) {
    for (let j = i; j < k; j++) {
      let s = 0; for (let d = 0; d < dim; d++) s += wu[i][d] * model.comps[j][d];
      A[i * k + j] = A[j * k + i] = s;
    }
    let s = 0; for (let d = 0; d < dim; d++) s += wu[i][d] * (target[d] - model.mean[d]);
    b[i] = s;
    A[i * k + i] += mu / (model.sigma[i] * model.sigma[i]);
  }
  const c = solveLinear(A, b, k) ?? new Float64Array(k);
  const out = Float64Array.from(model.mean);
  for (let i = 0; i < k; i++) for (let d = 0; d < dim; d++) out[d] += c[i] * model.comps[i][d];
  return out;
}
