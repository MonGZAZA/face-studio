/**
 * Robust similarity alignment (scale + rotation + translation) between two corresponding 3D point sets:
 *   dst_i ~ s * R * src_i + t
 * 1. Closed-form weighted Horn (quaternion) solution: isotropic least squares, always a proper rotation.
 * 2. Gauss-Newton refinement of the ANISOTROPIC cost  sum_i w_i * r_i^T W r_i,  W = diag(1, 1, depthWeight),
 *    expressed in the dst frame. For MediaPipe observations dst is the camera frame, where depth (z) is far
 *    noisier than the image-plane axes, so it must count less.
 * 3. Huber IRLS on top for robustness against landmarks that moved (blinks, mouth, mis-detections).
 */
import { expSO3, jacobiEigen, mat3Mul, median, quatToMat3, solveLinear, type Mat3, type Vec3 } from './math';

export interface Similarity {
  s: number;
  /** Row-major rotation, src frame -> dst frame. */
  R: Mat3;
  t: Vec3;
}

/** Applies a similarity to point i of a packed xyz array. */
export function applySim(sim: Similarity, pts: ArrayLike<number>, i: number): Vec3 {
  const x = pts[i * 3], y = pts[i * 3 + 1], z = pts[i * 3 + 2];
  const R = sim.R;
  return [
    sim.s * (R[0] * x + R[1] * y + R[2] * z) + sim.t[0],
    sim.s * (R[3] * x + R[4] * y + R[5] * z) + sim.t[1],
    sim.s * (R[6] * x + R[7] * y + R[8] * z) + sim.t[2],
  ];
}

/** Inverse map of point i of a packed dst array back into the src frame: R^T (q - t) / s. */
export function invertSimPoint(sim: Similarity, pts: ArrayLike<number>, i: number): Vec3 {
  const x = pts[i * 3] - sim.t[0], y = pts[i * 3 + 1] - sim.t[1], z = pts[i * 3 + 2] - sim.t[2];
  const R = sim.R, k = 1 / sim.s;
  return [
    k * (R[0] * x + R[3] * y + R[6] * z),
    k * (R[1] * x + R[4] * y + R[7] * z),
    k * (R[2] * x + R[5] * y + R[8] * z),
  ];
}

/**
 * Weighted closed-form similarity (Horn 1987, quaternion form). `weights[i] <= 0` excludes point i.
 * Scale is the asymmetric least-squares scale minimising sum w |dst - s R src - t|^2.
 */
export function hornSimilarity(src: ArrayLike<number>, dst: ArrayLike<number>, weights: ArrayLike<number>): Similarity {
  const n = weights.length;
  let W = 0;
  const cs = [0, 0, 0], cd = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    const w = weights[i];
    if (w <= 0) continue;
    W += w;
    for (let k = 0; k < 3; k++) { cs[k] += w * src[i * 3 + k]; cd[k] += w * dst[i * 3 + k]; }
  }
  if (W <= 0) return { s: 1, R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0] };
  for (let k = 0; k < 3; k++) { cs[k] /= W; cd[k] /= W; }

  // Cross-covariance S_ab = sum w a_a b_b (a = centred src, b = centred dst).
  const S = new Float64Array(9);
  let ssrc = 0;
  for (let i = 0; i < n; i++) {
    const w = weights[i];
    if (w <= 0) continue;
    const ax = src[i * 3] - cs[0], ay = src[i * 3 + 1] - cs[1], az = src[i * 3 + 2] - cs[2];
    const bx = dst[i * 3] - cd[0], by = dst[i * 3 + 1] - cd[1], bz = dst[i * 3 + 2] - cd[2];
    S[0] += w * ax * bx; S[1] += w * ax * by; S[2] += w * ax * bz;
    S[3] += w * ay * bx; S[4] += w * ay * by; S[5] += w * ay * bz;
    S[6] += w * az * bx; S[7] += w * az * by; S[8] += w * az * bz;
    ssrc += w * (ax * ax + ay * ay + az * az);
  }
  const [Sxx, Sxy, Sxz, Syx, Syy, Syz, Szx, Szy, Szz] = S;
  // The unit quaternion maximising sum w b.(R a) is the top eigenvector of this symmetric 4x4.
  const N = new Float64Array([
    Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx,
    Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz,
    Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy,
    Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz,
  ]);
  const { values, vectors } = jacobiEigen(N, 4);
  let best = 0;
  for (let i = 1; i < 4; i++) if (values[i] > values[best]) best = i;
  let qw = vectors[best], qx = vectors[4 + best], qy = vectors[8 + best], qz = vectors[12 + best];
  const qn = Math.hypot(qw, qx, qy, qz) || 1;
  qw /= qn; qx /= qn; qy /= qn; qz /= qn;
  const R = quatToMat3(qw, qx, qy, qz);

  let num = 0;
  for (let i = 0; i < n; i++) {
    const w = weights[i];
    if (w <= 0) continue;
    const ax = src[i * 3] - cs[0], ay = src[i * 3 + 1] - cs[1], az = src[i * 3 + 2] - cs[2];
    const bx = dst[i * 3] - cd[0], by = dst[i * 3 + 1] - cd[1], bz = dst[i * 3 + 2] - cd[2];
    num += w * (bx * (R[0] * ax + R[1] * ay + R[2] * az) + by * (R[3] * ax + R[4] * ay + R[5] * az) + bz * (R[6] * ax + R[7] * ay + R[8] * az));
  }
  const s = ssrc > 1e-18 ? Math.max(1e-9, num / ssrc) : 1;
  const rc = [R[0] * cs[0] + R[1] * cs[1] + R[2] * cs[2], R[3] * cs[0] + R[4] * cs[1] + R[5] * cs[2], R[6] * cs[0] + R[7] * cs[1] + R[8] * cs[2]];
  return { s, R, t: [cd[0] - s * rc[0], cd[1] - s * rc[1], cd[2] - s * rc[2]] };
}

/**
 * Gauss-Newton refinement of a similarity under the anisotropic metric W = diag(1,1,depthWeight) (dst frame).
 * Parameterisation per step: R <- exp([w]x) R, s <- s * exp(d), t <- t + tau. With m_i = s R src_i the model
 * linearises to m_i + w x m_i + d m_i + tau, so the 3x7 Jacobian is [ -[m_i]x | m_i | I ].
 */
export function refineAnisotropic(
  src: ArrayLike<number>, dst: ArrayLike<number>, weights: ArrayLike<number>,
  init: Similarity, depthWeight: number, iterations = 4,
): Similarity {
  let { s, R, t } = { s: init.s, R: init.R.slice(), t: [...init.t] as Vec3 };
  const n = weights.length;
  const wAxis = [1, 1, depthWeight];
  for (let it = 0; it < iterations; it++) {
    const H = new Float64Array(49);
    const g = new Float64Array(7);
    const J = new Float64Array(21);
    let used = 0;
    for (let i = 0; i < n; i++) {
      const w = weights[i];
      if (w <= 0) continue;
      used++;
      const px = src[i * 3], py = src[i * 3 + 1], pz = src[i * 3 + 2];
      const mx = s * (R[0] * px + R[1] * py + R[2] * pz);
      const my = s * (R[3] * px + R[4] * py + R[5] * pz);
      const mz = s * (R[6] * px + R[7] * py + R[8] * pz);
      const r = [dst[i * 3] - mx - t[0], dst[i * 3 + 1] - my - t[1], dst[i * 3 + 2] - mz - t[2]];
      // Rows of J (one per residual axis): [-[m]x | m | I]
      J.fill(0);
      J[0] = 0; J[1] = mz; J[2] = -my; J[3] = mx; J[4] = 1;
      J[7] = -mz; J[8] = 0; J[9] = mx; J[10] = my; J[12] = 1;
      J[14] = my; J[15] = -mx; J[16] = 0; J[17] = mz; J[20] = 1;
      for (let a = 0; a < 3; a++) {
        const wa = w * wAxis[a];
        const row = a * 7;
        for (let p = 0; p < 7; p++) {
          const jp = J[row + p];
          if (jp === 0) continue;
          g[p] += wa * jp * r[a];
          for (let q = 0; q < 7; q++) H[p * 7 + q] += wa * jp * J[row + q];
        }
      }
    }
    if (used < 3) break;
    // Tiny Levenberg damping keeps the step well-posed for degenerate (near-planar) point sets.
    for (let p = 0; p < 7; p++) H[p * 7 + p] *= 1 + 1e-6;
    const d = solveLinear(H, g, 7);
    if (!d) break;
    R = mat3Mul(expSO3(d[0], d[1], d[2]), R);
    s *= Math.exp(Math.max(-0.5, Math.min(0.5, d[3])));
    t = [t[0] + d[4], t[1] + d[5], t[2] + d[6]];
    if (Math.abs(d[0]) + Math.abs(d[1]) + Math.abs(d[2]) + Math.abs(d[3]) < 1e-10) break;
  }
  return { s, R, t };
}

/** Anisotropic residual norm of point i under a similarity, in dst units. */
export function anisotropicResidual(sim: Similarity, src: ArrayLike<number>, dst: ArrayLike<number>, i: number, depthWeight: number): number {
  const m = applySim(sim, src, i);
  const rx = dst[i * 3] - m[0], ry = dst[i * 3 + 1] - m[1], rz = dst[i * 3 + 2] - m[2];
  return Math.sqrt(rx * rx + ry * ry + depthWeight * rz * rz);
}

export interface RobustAlignOptions {
  depthWeight: number;
  /** IRLS rounds. */
  rounds?: number;
  /** Huber threshold in robust standard deviations. */
  huberK?: number;
  /** Starting estimate; if omitted a weighted Horn solution is used. */
  init?: Similarity;
}

/**
 * Robust anisotropic similarity: Horn init -> repeated (Huber reweight, Gauss-Newton refine).
 * Returns the similarity and the final per-point weights (base weight x Huber factor).
 */
export function robustSimilarity(
  src: ArrayLike<number>, dst: ArrayLike<number>, baseWeights: ArrayLike<number>, opts: RobustAlignOptions,
): { sim: Similarity; weights: Float64Array } {
  const n = baseWeights.length;
  const rounds = opts.rounds ?? 3;
  const k = opts.huberK ?? 1.5;
  const w = Float64Array.from(baseWeights);
  let sim = opts.init ?? hornSimilarity(src, dst, w);
  sim = refineAnisotropic(src, dst, w, sim, opts.depthWeight);
  const res = new Float64Array(n);
  for (let r = 0; r < rounds; r++) {
    let m = 0;
    const active: number[] = [];
    for (let i = 0; i < n; i++) {
      if (baseWeights[i] <= 0) continue;
      res[i] = anisotropicResidual(sim, src, dst, i, opts.depthWeight);
      active.push(res[i]);
      m++;
    }
    if (m < 4) break;
    // Robust sigma from the median absolute residual; floor avoids division blow-up on perfect data.
    const sigma = Math.max(1.4826 * median(active), 1e-9 + 1e-6 * sim.s);
    const thr = k * sigma;
    for (let i = 0; i < n; i++) {
      if (baseWeights[i] <= 0) { w[i] = 0; continue; }
      w[i] = baseWeights[i] * (res[i] <= thr ? 1 : thr / res[i]);
    }
    sim = refineAnisotropic(src, dst, w, sim, opts.depthWeight, 3);
  }
  return { sim, weights: w };
}
