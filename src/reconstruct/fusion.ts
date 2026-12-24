/**
 * Multi-view shape fusion: many noisy MediaPipe landmark sets -> one metric 468-vertex face (cm).
 *
 * Model. Each view k observes every vertex i as q_raw = s_k R_k p_i + t_k + noise, in a canonical-handed
 * camera frame (x*W, -y*H, -z*W). Image-plane noise is small; MediaPipe's depth is a regressed guess, so the
 * depth axis gets information weight lambda (~0.25) instead of 1: W = diag(1, 1, lambda) in camera axes.
 *
 * Alternation (3-4 rounds):
 *  (a) per view, robust anisotropic similarity Procrustes of the observation onto the current estimate,
 *      using the rigid landmark subset (plus a faint pull from all points) and visibility weights;
 *  (b) per vertex, weighted least squares across views with per-view information matrices rotated into the
 *      face frame, A_k = R_k^T W R_k:  p = (sum_k w_k A_k + P)^-1 (sum_k w_k A_k q_k + P c)
 *      where q_k is the observation mapped into the face frame, c the canonical prior and P a weak prior
 *      information (mostly along depth, scaled by 1/K). With many views P is negligible; with a single view
 *      the poorly-observed depth axis is blended toward the canonical depth profile, as intended.
 *      Per-vertex outliers (blinks, mouth motion) get Huber weights on their Mahalanobis residuals.
 *  (c) gauge fix: similarity-align the estimate back onto the canonical model so it does not drift.
 * Finally: metric scale from the iris centres (DEFAULT_IPD_CM), x-centre on landmark 168, final alignments.
 *
 * Perspective. MediaPipe x/y are PERSPECTIVE projections: at selfie distance (25-45 cm) the near nose is
 * magnified and the far face sides compressed in EVERY view, which multi-view fusion cannot average out
 * (faces came out 7-13% narrower). Before each round every view is therefore "lifted" to the equivalent
 * orthographic observation about the principal point (image centre):
 *     x_o = c + (x - c) * rho_i,   rho_i = depth_i / D = 1 + dz_i / D
 * where D is the camera distance of the canonical origin (MediaPipe transform translation, or the iris
 * size) and dz_i the vertex's depth behind that origin, taken from the CURRENT fused estimate posed by
 * the view's similarity (much less noisy than MediaPipe's regressed z). MediaPipe's z is already a
 * reference-scale depth, so it is unchanged. A uniform error in D or in the depth origin only rescales a
 * view, which the similarity absorbs; what matters is relative depth / D.
 */
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES, VERTEX_COUNT } from '../data/canonicalFace';
import { DEFAULT_IPD_CM, LM } from '../core/landmarks';
import { applySim, hornSimilarity, invertSimPoint, robustSimilarity, type Similarity } from './align';
import { mat3Inverse, mat3Mul, median, smoothstep, type Mat3 } from './math';
import { vertexAdjacency, vertexNormals } from './mesh';
import { focalPxForHeight } from '../cameraModel';

export interface ViewObservation {
  /** Normalised MediaPipe landmarks, at least 468*3 values (478*3 with iris). */
  landmarks: Float32Array;
  width: number;
  height: number;
  /** Relative view quality (e.g. from sharpness), default 1. */
  weight?: number;
  /** Optional per-landmark information multiplier, one value per vertex. Defaults to 1. */
  landmarkWeights?: ArrayLike<number>;
  /**
   * Camera distance (cm) of the canonical model origin, e.g. -t_z of MediaPipe's facial transformation
   * matrix. When absent it is estimated from the iris size; perspective is ignored if neither is known.
   */
  distanceCm?: number;
}

export interface ViewAlignment {
  /** Maps FINAL fused positions (cm) to this view's raw observation frame (x*W, -y*H, -z*W). */
  sim: Similarity;
  yawDeg: number;
  pitchDeg: number;
  /** Positive = counter-clockwise as seen in the image. */
  rollDeg: number;
  /** Per-vertex trust 0..1 (visibility x robust inlier weight). Useful for texture baking. */
  vertexWeights: Float32Array;
}

export interface FusionOptions {
  iterations?: number;
  /** Information weight of the camera depth axis relative to the image axes. */
  depthWeight?: number;
  /** Prior information toward the canonical shape along canonical Z / X,Y (divided by the number of views). */
  priorDepth?: number;
  priorPlane?: number;
  /** Huber cutoff in robust standard deviations for cross-view residuals (default 2). */
  robustThresholdScale?: number | ArrayLike<number>;
  /** Laplacian smoothing of displacement from canonical: one global coefficient or one per vertex. */
  smoothing?: number | ArrayLike<number>;
  /** Interpupillary distance assumed for metric scale. */
  ipdCm?: number;
  /**
   * Undo selfie-distance perspective (default true). Turn off for photos from an unknown camera: the
   * distance estimate assumes a phone's field of view, and on a cropped or telephoto portrait it
   * badly over-corrects (it distorted vertical proportions by ~30% on a 1024 px portrait).
   */
  perspective?: boolean;
  /** Prior / reference shape (468*3, cm) instead of the generic canonical face, e.g. a population profile (populationPrior.ts). */
  priorShape?: ArrayLike<number>;
}

export interface FusionResult {
  /** 468*3, centimetres, canonical frame, landmark 168 at x = 0. */
  positions: Float32Array;
  alignments: ViewAlignment[];
  /** Mean image-plane residual between aligned observations and the fused shape, in cm. */
  meanResidualCm: number;
  scaleSource: 'iris' | 'faceWidth';
}

const N = VERTEX_COUNT;

/** Converts normalised landmarks to canonical-handed 3D points (x*W, -y*H, -z*W). */
export function landmarksToPoints(lm: ArrayLike<number>, width: number, height: number, count = N): Float64Array {
  const out = new Float64Array(count * 3);
  for (let i = 0; i < count; i++) {
    out[i * 3] = lm[i * 3] * width;
    out[i * 3 + 1] = -lm[i * 3 + 1] * height;
    out[i * 3 + 2] = -lm[i * 3 + 2] * width;
  }
  return out;
}

/** Head pose angles from a face->camera rotation. */
export function poseFromRotation(R: Mat3): { yawDeg: number; pitchDeg: number; rollDeg: number } {
  const d = 180 / Math.PI;
  const fx = R[2], fy = R[5], fz = R[8]; // where the face's +Z (forward) points in camera space
  const ux = R[1], uy = R[4];             // where the face's +Y (up) points
  return {
    yawDeg: Math.atan2(fx, fz) * d,
    pitchDeg: Math.atan2(fy, Math.hypot(fx, fz)) * d,
    rollDeg: Math.atan2(-ux, uy) * d,
  };
}

const RIGID_SET = new Set<number>(LM.rigid);

/** The near-constant human iris diameter. The camera's field of view comes from cameraModel.ts. */
const IRIS_DIAMETER_CM = 1.17;

/**
 * Camera distance (cm) of the face from the iris size: the vertical iris diameter (yaw-invariant) under
 * MediaPipe's assumed focal length. Null when the iris landmarks are missing or implausible.
 */
export function distanceFromIris(lm: ArrayLike<number>, width: number, height: number): number | null {
  if (lm.length < 478 * 3) return null;
  const f0 = focalPxForHeight(height);
  let sum = 0, cnt = 0;
  for (const c of [LM.irisCenterRight, LM.irisCenterLeft]) {
    // Iris contour: centre, then 4 points (c+2 = top / c+4 = bottom in MediaPipe's ordering; use the
    // larger of the two diameters so the order does not matter).
    const d = (a: number, b: number) => Math.hypot((lm[a * 3] - lm[b * 3]) * width, (lm[a * 3 + 1] - lm[b * 3 + 1]) * height);
    const diam = Math.max(d(c + 1, c + 3), d(c + 2, c + 4));
    if (Number.isFinite(diam) && diam > 1) { sum += diam; cnt++; }
  }
  if (!cnt) return null;
  const D = (f0 * IRIS_DIAMETER_CM) / (sum / cnt);
  return D > 8 && D < 2000 ? D : null;
}

/**
 * Lifts a perspective observation to the equivalent orthographic one (see header) using the current
 * estimate posed by `sim` for the per-vertex depths. Writes into `out`.
 */
function liftObservation(raw: Float64Array, est: Float64Array, sim: Similarity, D: number, width: number, height: number, out: Float64Array): void {
  const cx = width / 2, cy = -height / 2; // principal point in the canonical-handed observation frame
  const R = sim.R;
  for (let i = 0; i < N; i++) {
    const x = est[i * 3], y = est[i * 3 + 1], z = est[i * 3 + 2];
    // Camera-space z of the vertex relative to the canonical origin (+ = toward the camera), in cm.
    const zc = R[6] * x + R[7] * y + R[8] * z;
    const rho = Math.min(1.6, Math.max(0.6, 1 - zc / D));
    out[i * 3] = cx + (raw[i * 3] - cx) * rho;
    out[i * 3 + 1] = cy + (raw[i * 3 + 1] - cy) * rho;
    out[i * 3 + 2] = raw[i * 3 + 2];
  }
}

/** Alignment base weights: rigid landmarks dominate, every other vertex adds a faint stabilising pull. */
function rigidWeights(): Float64Array {
  const w = new Float64Array(N);
  for (let i = 0; i < N; i++) w[i] = RIGID_SET.has(i) ? 1 : 0.05;
  return w;
}

/** Visibility weight from how much the vertex normal faces the camera (MediaPipe hallucinates hidden points). */
function visibilityWeights(normals: Float64Array, R: Mat3, out: Float64Array): void {
  for (let i = 0; i < N; i++) {
    const nz = R[6] * normals[i * 3] + R[7] * normals[i * 3 + 1] + R[8] * normals[i * 3 + 2];
    out[i] = 0.03 + 0.97 * smoothstep(-0.05, 0.4, nz);
  }
}

function applySimInPlace(sim: Similarity, pts: Float64Array): void {
  for (let i = 0; i < pts.length / 3; i++) {
    const p = applySim(sim, pts, i);
    pts[i * 3] = p[0]; pts[i * 3 + 1] = p[1]; pts[i * 3 + 2] = p[2];
  }
}

function hasIris(lm: Float32Array): boolean {
  if (lm.length < 478 * 3) return false;
  for (const i of [LM.irisCenterLeft, LM.irisCenterRight]) {
    const x = lm[i * 3], y = lm[i * 3 + 1];
    if (!Number.isFinite(x) || !Number.isFinite(y) || (x === 0 && y === 0)) return false;
  }
  return true;
}

export function fuseShape(views: ViewObservation[], opts: FusionOptions = {}): FusionResult {
  const valid = views.filter((v) => v.landmarks.length >= N * 3 && v.width > 0 && v.height > 0);
  if (valid.length === 0) throw new Error('fuseShape: no view has a full set of face landmarks');
  const K = valid.length;
  const iterations = opts.iterations ?? 4;
  // Depth trust is decided below from the spread of head angles (parallax), unless given.
  let lambda = opts.depthWeight ?? 0.25;
  let priorZ = (opts.priorDepth ?? 0.35) / K;
  const priorXY = (opts.priorPlane ?? 0.02) / K;
  const smoothing = opts.smoothing ?? 0.5;
  const ipdCm = opts.ipdCm ?? DEFAULT_IPD_CM;

  const canon = Float64Array.from(opts.priorShape ?? CANONICAL_POSITIONS);
  const est = Float64Array.from(canon);
  const rawObs = valid.map((v) => landmarksToPoints(v.landmarks, v.width, v.height));
  // Perspective distance per view (null = treat as orthographic).
  const dist = valid.map((v) => {
    if (opts.perspective === false) return null;
    if (v.distanceCm !== undefined && Number.isFinite(v.distanceCm) && v.distanceCm > 8 && v.distanceCm < 2000) return v.distanceCm;
    return distanceFromIris(v.landmarks, v.width, v.height);
  });
  // Lifted (orthographic-equivalent) observations; start as the raw ones.
  const obs = rawObs.map((q) => Float64Array.from(q));
  const viewW = valid.map((v) => Math.max(0.05, v.weight ?? 1));
  const landmarkW = valid.map((v) => v.landmarkWeights);
  const baseRigid = rigidWeights();
  const adjacency = vertexAdjacency(CANONICAL_TRIANGLES, N);

  // Initial pose of each view against the canonical face (closed-form, rigid points only), then a first
  // perspective lift with the canonical depths and a re-fit on the lifted points.
  const sims: Similarity[] = obs.map((q) => hornSimilarity(est, q, baseRigid));
  const relift = (): void => {
    for (let k = 0; k < K; k++) {
      const D = dist[k];
      if (D !== null) liftObservation(rawObs[k], est, sims[k], D, valid[k].width, valid[k].height, obs[k]);
    }
  };
  if (dist.some((d) => d !== null)) {
    relift();
    for (let k = 0; k < K; k++) if (dist[k] !== null) sims[k] = hornSimilarity(est, obs[k], baseRigid);
  }
  // Parallax-driven depth. MediaPipe's z is a regression pulled toward an average face, so with a single
  // frontal view it is all we have (trusted at 0.25 + a prior toward the canonical depth). When the views
  // span a wide yaw range, the image-plane positions in the side views triangulate the real depth: trust
  // the regressed z much less and the prior less. On a synthetic face whose nose projects 4.5 mm more than
  // average, with depth fully biased to the average, mean error drops 0.85 -> ~0.45 mm and the recovered
  // nose projection goes from 4.1 mm short to ~2 mm short (src/review/reconstruction.depth.test.ts).
  if (opts.depthWeight === undefined && K >= 3) {
    const yaws = sims.map((s) => poseFromRotation(s.R).yawDeg);
    const span = Math.max(...yaws) - Math.min(...yaws);
    const t = smoothstep(15, 50, span);
    lambda = 0.25 + (0.05 - 0.25) * t;
    if (opts.priorDepth === undefined) priorZ = (0.35 + (0.1 - 0.35) * t) / K;
  }
  const vis = obs.map(() => new Float64Array(N));
  const robustW = obs.map(() => new Float64Array(N).fill(1));
  const aligned = obs.map(() => new Float64Array(N * 3));

  const mapObservations = (): void => {
    for (let k = 0; k < K; k++) {
      for (let i = 0; i < N; i++) {
        const p = invertSimPoint(sims[k], obs[k], i);
        aligned[k][i * 3] = p[0]; aligned[k][i * 3 + 1] = p[1]; aligned[k][i * 3 + 2] = p[2];
      }
    }
  };

  // Information matrix of view k in the face frame: A_k = R^T diag(1,1,lambda) R (symmetric, row-major).
  const infoMatrix = (R: Mat3): Mat3 => {
    const A = new Array<number>(9).fill(0);
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        A[r * 3 + c] = R[r] * R[c] + R[3 + r] * R[3 + c] + lambda * R[6 + r] * R[6 + c];
      }
    }
    return A;
  };

  const solveVertices = (weights: Float64Array[], infos: Mat3[]): void => {
    for (let i = 0; i < N; i++) {
      const A = [priorXY, 0, 0, 0, priorXY, 0, 0, 0, priorZ];
      const b = [priorXY * canon[i * 3], priorXY * canon[i * 3 + 1], priorZ * canon[i * 3 + 2]];
      for (let k = 0; k < K; k++) {
        const w = weights[k][i];
        if (w <= 0) continue;
        const M = infos[k];
        const qx = aligned[k][i * 3], qy = aligned[k][i * 3 + 1], qz = aligned[k][i * 3 + 2];
        for (let r = 0; r < 3; r++) {
          A[r * 3] += w * M[r * 3]; A[r * 3 + 1] += w * M[r * 3 + 1]; A[r * 3 + 2] += w * M[r * 3 + 2];
          b[r] += w * (M[r * 3] * qx + M[r * 3 + 1] * qy + M[r * 3 + 2] * qz);
        }
      }
      const inv = mat3Inverse(A);
      if (!inv) continue;
      est[i * 3] = inv[0] * b[0] + inv[1] * b[1] + inv[2] * b[2];
      est[i * 3 + 1] = inv[3] * b[0] + inv[4] * b[1] + inv[5] * b[2];
      est[i * 3 + 2] = inv[6] * b[0] + inv[7] * b[1] + inv[8] * b[2];
    }
  };

  const smoothDisplacement = (): void => {
    if (typeof smoothing === 'number' && smoothing <= 0) return;
    const disp = new Float64Array(N * 3);
    for (let j = 0; j < N * 3; j++) disp[j] = est[j] - canon[j];
    for (let i = 0; i < N; i++) {
      const alphaValue = typeof smoothing === 'number' ? smoothing : (i < smoothing.length ? Number(smoothing[i]) : 0.5);
      const alpha = Number.isFinite(alphaValue) ? alphaValue : 0.5;
      if (alpha <= 0) continue;
      const s = adjacency.offsets[i], e = adjacency.offsets[i + 1];
      if (e === s) continue;
      for (let c = 0; c < 3; c++) {
        let m = 0;
        for (let k = s; k < e; k++) m += disp[adjacency.neighbors[k] * 3 + c];
        m /= e - s;
        est[i * 3 + c] = canon[i * 3 + c] + (1 - alpha) * disp[i * 3 + c] + alpha * m;
      }
    }
  };

  const combined = obs.map(() => new Float64Array(N));
  const alignWeights = new Float64Array(N);

  for (let it = 0; it < iterations; it++) {
    // Re-lift with the latest shape/pose (depths converge within a couple of rounds).
    if (it > 0) relift();
    const normals = vertexNormals(est, CANONICAL_TRIANGLES, N);
    // (a) robust per-view alignment onto the current estimate.
    for (let k = 0; k < K; k++) {
      visibilityWeights(normals, sims[k].R, vis[k]);
      for (let i = 0; i < N; i++) {
        const regional = landmarkW[k] && i < landmarkW[k]!.length ? landmarkW[k]![i] : 1;
        alignWeights[i] = baseRigid[i] * vis[k][i] * Math.max(0, Number.isFinite(regional) ? regional : 0) * (it > 0 ? robustW[k][i] : 1);
      }
      sims[k] = robustSimilarity(est, obs[k], alignWeights, { depthWeight: lambda, init: sims[k] }).sim;
      visibilityWeights(normals, sims[k].R, vis[k]);
    }
    mapObservations();
    const infos = sims.map((s) => infoMatrix(s.R));

    // (b) per-vertex anisotropic weighted least squares, then robust reweighting and a second solve.
    for (let k = 0; k < K; k++) for (let i = 0; i < N; i++) {
      const regional = landmarkW[k] && i < landmarkW[k]!.length ? landmarkW[k]![i] : 1;
      combined[k][i] = viewW[k] * vis[k][i] * Math.max(0, Number.isFinite(regional) ? regional : 0);
    }
    solveVertices(combined, infos);
    if (K >= 3) {
      const d = obs.map(() => new Float64Array(N));
      const pool: number[] = [];
      for (let k = 0; k < K; k++) {
        const M = infos[k];
        for (let i = 0; i < N; i++) {
          const rx = aligned[k][i * 3] - est[i * 3], ry = aligned[k][i * 3 + 1] - est[i * 3 + 1], rz = aligned[k][i * 3 + 2] - est[i * 3 + 2];
          // Mahalanobis residual r^T A_k r.
          const m2 = rx * (M[0] * rx + M[1] * ry + M[2] * rz) + ry * (M[3] * rx + M[4] * ry + M[5] * rz) + rz * (M[6] * rx + M[7] * ry + M[8] * rz);
          d[k][i] = Math.sqrt(Math.max(0, m2));
          if (vis[k][i] > 0.5) pool.push(d[k][i]);
        }
      }
      const sigma = Math.max(1.4826 * median(pool), 1e-6);
      const thresholdScale = opts.robustThresholdScale;
      for (let k = 0; k < K; k++) {
        for (let i = 0; i < N; i++) {
          const localScale = typeof thresholdScale === 'number'
            ? thresholdScale
            : thresholdScale && i < thresholdScale.length ? thresholdScale[i] : 2;
          const thr = Number.isFinite(localScale) && localScale > 0 ? localScale * sigma : 2 * sigma;
          robustW[k][i] = d[k][i] <= thr ? 1 : thr / d[k][i];
          const regional = landmarkW[k] && i < landmarkW[k]!.length ? landmarkW[k]![i] : 1;
          combined[k][i] = viewW[k] * vis[k][i] * Math.max(0, Number.isFinite(regional) ? regional : 0) * robustW[k][i];
        }
      }
      solveVertices(combined, infos);
    }
    smoothDisplacement();

    // (c) gauge fix back onto the canonical frame (pose + scale), so iterations cannot drift.
    const g = hornSimilarity(est, canon, baseRigid);
    applySimInPlace(g, est);
    // Keep each view's pose consistent with the re-gauged estimate: q = s R (g^-1 p') + t.
    for (let k = 0; k < K; k++) {
      const s = sims[k];
      const RgT = [g.R[0], g.R[3], g.R[6], g.R[1], g.R[4], g.R[7], g.R[2], g.R[5], g.R[8]];
      const R = mat3Mul(s.R, RgT);
      const sc = s.s / g.s;
      const tg = [g.t[0], g.t[1], g.t[2]];
      const Rt = [R[0] * tg[0] + R[1] * tg[1] + R[2] * tg[2], R[3] * tg[0] + R[4] * tg[1] + R[5] * tg[2], R[6] * tg[0] + R[7] * tg[1] + R[8] * tg[2]];
      sims[k] = { s: sc, R, t: [s.t[0] - sc * Rt[0], s.t[1] - sc * Rt[1], s.t[2] - sc * Rt[2]] };
    }
  }

  // ---- Metric scale --------------------------------------------------------------------------
  let scale = 1;
  let scaleSource: FusionResult['scaleSource'] = 'faceWidth';
  {
    let wSum = 0;
    const L = [0, 0, 0], Rr = [0, 0, 0];
    for (let k = 0; k < K; k++) {
      const lm = valid[k].landmarks;
      if (!hasIris(lm)) continue;
      const raw = landmarksToPoints(lm, valid[k].width, valid[k].height, 478);
      // Lift the iris centres exactly like the mesh (depth from the fused eye-ring centroid), otherwise the
      // perspective-magnified raw iris would be measured against an orthographic-equivalent shape.
      const D = dist[k];
      if (D !== null) {
        for (const [c, ring] of [[LM.irisCenterLeft, LM.eyeLeft], [LM.irisCenterRight, LM.eyeRight]] as const) {
          let x = 0, y = 0, z = 0;
          for (const i of ring) { x += est[i * 3]; y += est[i * 3 + 1]; z += est[i * 3 + 2]; }
          x /= ring.length; y /= ring.length; z /= ring.length;
          const R = sims[k].R;
          const rho = Math.min(1.6, Math.max(0.6, 1 - (R[6] * x + R[7] * y + R[8] * z) / D));
          raw[c * 3] = valid[k].width / 2 + (raw[c * 3] - valid[k].width / 2) * rho;
          raw[c * 3 + 1] = -valid[k].height / 2 + (raw[c * 3 + 1] + valid[k].height / 2) * rho;
        }
      }
      const pl = invertSimPoint(sims[k], raw, LM.irisCenterLeft);
      const pr = invertSimPoint(sims[k], raw, LM.irisCenterRight);
      // Frontal-ish views measure the inter-iris vector mostly in the image plane: trust them more.
      const fz = sims[k].R[8];
      const w = viewW[k] * Math.max(0.05, fz * fz);
      for (let c = 0; c < 3; c++) { L[c] += w * pl[c]; Rr[c] += w * pr[c]; }
      wSum += w;
    }
    if (wSum > 0) {
      const ipd = Math.hypot(L[0] - Rr[0], L[1] - Rr[1], L[2] - Rr[2]) / wSum;
      // Estimate is canonical-scaled here (canonical IPD ~6.3), so reject implausible iris measurements.
      if (ipd > 4.5 && ipd < 8.5) { scale = ipdCm / ipd; scaleSource = 'iris'; }
    }
    if (scaleSource === 'faceWidth') {
      const w = (a: Float64Array): number => Math.hypot(
        a[LM.cheekboneLeft * 3] - a[LM.cheekboneRight * 3], a[LM.cheekboneLeft * 3 + 1] - a[LM.cheekboneRight * 3 + 1], a[LM.cheekboneLeft * 3 + 2] - a[LM.cheekboneRight * 3 + 2],
      ) + Math.hypot(a[234 * 3] - a[454 * 3], a[234 * 3 + 1] - a[454 * 3 + 1], a[234 * 3 + 2] - a[454 * 3 + 2]);
      scale = w(canon) / Math.max(1e-9, w(est));
    }
  }
  for (let j = 0; j < N * 3; j++) est[j] *= scale;
  const cx = est[LM.noseBridgeTop * 3];
  for (let i = 0; i < N; i++) est[i * 3] -= cx;

  // ---- Final per-view alignment against the finished shape (used for texture registration) ----
  const finalNormals = vertexNormals(est, CANONICAL_TRIANGLES, N);
  const alignments: ViewAlignment[] = [];
  let resSum = 0, resW = 0;
  for (let k = 0; k < K; k++) {
    const prev = sims[k];
    // Re-express the previous pose for the rescaled/re-centred estimate as the starting point.
    const s0 = prev.s / scale;
    const t0: [number, number, number] = [prev.t[0] + s0 * prev.R[0] * cx, prev.t[1] + s0 * prev.R[3] * cx, prev.t[2] + s0 * prev.R[6] * cx];
    visibilityWeights(finalNormals, prev.R, vis[k]);
    for (let i = 0; i < N; i++) alignWeights[i] = vis[k][i] * robustW[k][i] * (RIGID_SET.has(i) ? 1 : 0.5);
    const sim = robustSimilarity(est, obs[k], alignWeights, { depthWeight: lambda, init: { s: s0, R: prev.R, t: t0 } }).sim;
    visibilityWeights(finalNormals, sim.R, vis[k]);
    const vw = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      vw[i] = vis[k][i] * robustW[k][i];
      const m = applySim(sim, est, i);
      const ex = obs[k][i * 3] - m[0], ey = obs[k][i * 3 + 1] - m[1];
      const w = vw[i] * viewW[k];
      resSum += (w * Math.hypot(ex, ey)) / sim.s;
      resW += w;
    }
    alignments.push({ sim, vertexWeights: vw, ...poseFromRotation(sim.R) });
  }

  return {
    positions: Float32Array.from(est),
    alignments,
    meanResidualCm: resW > 0 ? resSum / resW : 0,
    scaleSource,
  };
}
