import { LM } from '../core/landmarks';
/**
 * One Euro filter (Casiez, Roussel & Vogel, CHI 2012) over a vector of values (e.g. every landmark
 * coordinate): a low-pass filter whose cutoff rises with speed, so a still face is rock steady (no
 * shimmer) while a moving face is followed with little lag. MediaPipe's own landmark smoothing is of
 * this kind. Each coordinate has its own speed estimate.
 */
export class OneEuroVector {
  private x: Float32Array | null = null;
  private dx: Float32Array | null = null;
  private tPrev = 0;

  /**
   * @param minCutoff Hz at rest (lower = steadier, more lag when starting to move).
   * @param beta how fast the cutoff grows with speed (higher = less lag when moving).
   * @param dCutoff Hz for the speed estimate itself.
   */
  constructor(private minCutoff = 1.2, private beta = 0.02, private dCutoff = 1.0, private betaPerPoint: ArrayLike<number> | null = null) {}

  reset(): void { this.x = null; this.dx = null; }

  private static alpha(cutoff: number, dt: number): number {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }

  /**
   * Filters `v` (sampled at time `tMs`) in place-safe fashion and returns the filtered vector
   * (owned by the filter; copy it if you keep it). `scale` converts values to the unit that
   * `beta` is tuned in so speed is in px/s: image width for x (and z), image height for y of normalised
   * landmarks, i.e. pass [W, H, W]; a single number applies to every axis.
   */
  filter(v: ArrayLike<number>, tMs: number, scale: number | readonly [number, number, number] = 1): Float32Array {
    const n = v.length;
    if (!this.x || this.x.length !== n) {
      this.x = Float32Array.from(v);
      this.dx = new Float32Array(n);
      this.tPrev = tMs;
      return this.x;
    }
    const dt = Math.max(1e-3, (tMs - this.tPrev) / 1000);
    this.tPrev = tMs;
    const aD = OneEuroVector.alpha(this.dCutoff, dt);
    const x = this.x, dx = this.dx!;
    for (let i = 0; i < n; i++) {
      const d = (v[i] - x[i]) / dt;
      dx[i] += aD * (d - dx[i]);
      // Per-axis scale for interleaved x, y, z values: normalised x is per image width, y per image height.
      const sc = typeof scale === 'number' ? scale : scale[i % 3];
      const beta = (this.betaPerPoint ? this.betaPerPoint[(i / 3) | 0] : undefined) ?? this.beta;
      const cutoff = this.minCutoff + beta * Math.abs(dx[i]) * sc;
      x[i] += OneEuroVector.alpha(cutoff, dt) * (v[i] - x[i]);
    }
    return x;
  }
}

/**
 * The single-filter settings the mirror used before SimilaritySmoother (note 21 in docs/RESEARCH_NOTES.md): kept as the baseline the tests compare
 * against; the mirror itself uses LIVE_SIM. On simulated 1 px tracking noise they move a still face 0.33 px RMS and trail a face at 100-400 px/s
 * by 1.9-2.6 px; on the real tracker (0.19 px jitter) that lag was the dominant error.
 */
export const LIVE_EURO = { minCutoff: 0.4, beta: 0.05 } as const;

/** Beta for the points that move by themselves (lips, lower face when talking, yawning, smiling): they need less smoothing lag. */
export const LIVE_BETA_MOBILE = 0.5;
/** Beta of the rigid upper face in the head's own frame (steady: it only moves with out-of-plane turns and brow expressions). */
export const LOCAL_BETA_RIGID = 0.5;

/**
 * Per-landmark beta for a scanned face: the lips and everything below the mouth corners follow the (fast) jaw, so they get
 * LIVE_BETA_MOBILE; the rigid upper face keeps LIVE_EURO.beta and its rest steadiness. Measured on a simulated 3 Hz talk (2 cm
 * jaw): lip / chin lag 7.4 px with the single beta 0.05 -> 3.2 px.
 */
export function liveBetaPerPoint(base: ArrayLike<number>, rigid = LOCAL_BETA_RIGID, mobile = LIVE_BETA_MOBILE, count = 468): Float32Array {
  const out = new Float32Array(count).fill(rigid);
  const cornerY = (base[LM.mouthCornerLeft * 3 + 1] + base[LM.mouthCornerRight * 3 + 1]) / 2;
  for (let i = 0; i < count; i++) if (base[i * 3 + 1] < cornerY + 0.1) out[i] = mobile;
  for (const i of [...LM.lipsOuter, ...LM.lipsInner]) out[i] = mobile;
  return out;
}

/**
 * A smoother with the head's translation, SCALE and ROLL taken out: the rigid landmarks give a 2D similarity (centroid, scale, in-plane
 * rotation) against their first-seen layout; the head's similarity is filtered on its own (it is measured from ~35 points, so it is
 * clean and can follow fast), and every landmark is filtered in the head's own frame, where only expressions and out-of-plane turns
 * remain. Zooming or rolling the head then costs no lag at all. Pure and unit-tested.
 */
export interface SimilarityParams {
  head: { minCutoff: number; beta: number }; sim: { minCutoff: number; beta: number }; local: { minCutoff: number; beta: number };
}

export class SimilaritySmoother {
  private readonly headFilter: OneEuroVector;
  private readonly simFilter: OneEuroVector;
  private readonly localFilter: OneEuroVector;
  private ref: Float32Array | null = null;
  private refNorm = 1;
  private local: Float32Array | null = null;
  private out: Float32Array | null = null;
  private readonly c = new Float32Array(3);
  private readonly z = new Float32Array(3);

  constructor(private readonly rigid: readonly number[], params: SimilarityParams, localBetaPerPoint: ArrayLike<number> | null = null) {
    this.headFilter = new OneEuroVector(params.head.minCutoff, params.head.beta);
    this.simFilter = new OneEuroVector(params.sim.minCutoff, params.sim.beta);
    this.localFilter = new OneEuroVector(params.local.minCutoff, params.local.beta, 1.0, localBetaPerPoint);
  }

  reset(): void { this.headFilter.reset(); this.simFilter.reset(); this.localFilter.reset(); this.ref = null; }

  filter(raw: ArrayLike<number>, tMs: number, scale: readonly [number, number, number]): Float32Array {
    const n = raw.length, sx = scale[0], sy = scale[1];
    if (!this.local || this.local.length !== n) { this.local = new Float32Array(n); this.out = new Float32Array(n); }
    const c = this.c, z = this.z, local = this.local, out = this.out!;
    const k = Math.max(1, this.rigid.length);
    c[0] = 0; c[1] = 0; c[2] = 0;
    for (const i of this.rigid) { c[0] += raw[i * 3]; c[1] += raw[i * 3 + 1]; c[2] += raw[i * 3 + 2]; }
    c[0] /= k; c[1] /= k; c[2] /= k;
    if (!this.ref) {
      this.ref = new Float32Array(this.rigid.length * 2); this.refNorm = 0;
      this.rigid.forEach((i, j) => { const rx = (raw[i * 3] - c[0]) * sx, ry = (raw[i * 3 + 1] - c[1]) * sy; this.ref![j * 2] = rx; this.ref![j * 2 + 1] = ry; this.refNorm += rx * rx + ry * ry; });
      this.refNorm = Math.max(1e-6, this.refNorm);
    }
    let a = 0, b = 0;
    this.rigid.forEach((i, j) => {
      const px = (raw[i * 3] - c[0]) * sx, py = (raw[i * 3 + 1] - c[1]) * sy, rx = this.ref![j * 2], ry = this.ref![j * 2 + 1];
      a += px * rx + py * ry; b += py * rx - px * ry;
    });
    z[0] = a / this.refNorm; z[1] = b / this.refNorm; z[2] = 0;
    const mag = Math.max(1e-3, Math.hypot(z[0], z[1]));
    // local coordinates in the head's frame, in pixels at the reference scale
    const d2 = Math.max(1e-6, z[0] * z[0] + z[1] * z[1]);
    for (let i = 0; i < n; i += 3) {
      const px = (raw[i] - c[0]) * sx, py = (raw[i + 1] - c[1]) * sy;
      local[i] = (px * z[0] + py * z[1]) / d2; local[i + 1] = (py * z[0] - px * z[1]) / d2; local[i + 2] = ((raw[i + 2] - c[2]) * sx) / mag;
    }
    const cf = this.headFilter.filter(c, tMs, scale), zf = this.simFilter.filter(z, tMs, [sx * 0.4, sx * 0.4, sx * 0.4]), lf = this.localFilter.filter(local, tMs, 1);
    const fa = zf[0], fb = zf[1], fmag = Math.max(1e-3, Math.hypot(fa, fb));
    for (let i = 0; i < n; i += 3) {
      out[i] = cf[0] + (fa * lf[i] - fb * lf[i + 1]) / sx;
      out[i + 1] = cf[1] + (fb * lf[i] + fa * lf[i + 1]) / sy;
      out[i + 2] = cf[2] + (lf[i + 2] * fmag) / sx;
    }
    return out;
  }
}

/**
 * The mirror's smoothing, tuned END TO END on the real FaceLandmarker (notes 21 and 32 in docs/RESEARCH_NOTES.md): the real tracker's jitter is only
 * 0.19 px on a still face, so heavy smoothing cost far more (lag) than it gained. These settings give image errors within 4% of the raw landmarks
 * while the head pans, zooms and rolls (1.00 / 0.87 / 1.32 against raw 0.99 / 0.84 / 1.28) and still remove 19% of the jitter (0.15 px).
 * The local filter's betas come from liveBetaPerPoint (0.5 everywhere). First tuned on in-plane motion only (rigid beta 0.03, local 0.6 Hz); a
 * synthetic 3D turn (+-40 deg yaw at 0.4 Hz, a +-20 deg nod) then showed the head-frame filter lagging 2.1 px / 1.4 px behind out-of-plane motion,
 * which the head similarity cannot take out; with 0.5 / 1.5 Hz it is 0.6 / 0.5 px (raw landmarks: 0.35 px) and a still face keeps 0.18 px of
 * jitter against 0.35 px raw (note 32).
 */
export const LIVE_SIM: SimilarityParams = { head: { minCutoff: 1, beta: 2 }, sim: { minCutoff: 1, beta: 3 }, local: { minCutoff: 1.5, beta: 0.1 } };
