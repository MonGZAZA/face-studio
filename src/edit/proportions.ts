/**
 * Facial proportion guards (aesthetic norms) measured on the EDITED mesh.
 *
 * Each guard has a population band [lo, hi]. The allowed zone is the union of that band and the
 * person's own original value, widened by 15% of the band on each side:
 *     allowed = [min(lo, p0) - 0.15 bw, max(hi, p0) + 0.15 bw],  bw = hi - lo
 * so we never pull anyone toward an average they did not ask for, and only penalise edits that move
 * a proportion away from BOTH their own face and the norm. The excess outside the allowed zone is
 * normalised by half the band width.
 */
import { LM } from '../core/landmarks';
import type { Vec3 } from './math';
import type { FaceFrame } from './frame';
import type { ShapeFeature } from './regions';

export type LandmarkFn = (i: number) => Vec3;

export interface ProportionDef {
  id: string;
  feature: ShapeFeature;
  /** Controls that move this proportion (used to attribute penalties when scaling back). */
  affects: string[];
  lo: number;
  hi: number;
  /**
   * Optional cap on how far BELOW the person's own value the proportion may go, as a fraction of it.
   * Used where shrinking a gap reads as squashed long before the population band is left (brow-to-lid).
   */
  maxRelDrop?: number;
  measure(P: LandmarkFn, ipd: number): number;
}

const DEG = 180 / Math.PI;
const dist = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const safe = (v: number) => (Math.abs(v) < 1e-6 ? (v < 0 ? -1e-6 : 1e-6) : v);

/** Angle (deg) at vertex b between a and c, measured in the profile (Y,Z) plane. */
function profileAngle(a: Vec3, b: Vec3, c: Vec3): number {
  const u1 = a[1] - b[1], u2 = a[2] - b[2];
  const v1 = c[1] - b[1], v2 = c[2] - b[2];
  const cos = (u1 * v1 + u2 * v2) / (Math.hypot(u1, u2) * Math.hypot(v1, v2) || 1);
  return Math.acos(Math.max(-1, Math.min(1, cos))) * DEG;
}

function eyeCentreX(P: LandmarkFn, ids: readonly number[]): number {
  let x = 0;
  for (const i of ids) x += P(i)[0];
  return x / ids.length;
}

export const PROPORTIONS: ProportionDef[] = [
  {
    id: 'alar-intercanthal', feature: 'nose', affects: ['nose.width', 'eyes.spacing'], lo: 0.85, hi: 1.15,
    measure: (P) => (P(LM.alaLeft)[0] - P(LM.alaRight)[0]) / safe(P(LM.eyeInnerLeft)[0] - P(LM.eyeInnerRight)[0]),
  },
  {
    id: 'mouth-alar', feature: 'lips', affects: ['lips.width', 'nose.width'], lo: 1.3, hi: 1.75,
    measure: (P) => (P(LM.mouthCornerLeft)[0] - P(LM.mouthCornerRight)[0]) / safe(P(LM.alaLeft)[0] - P(LM.alaRight)[0]),
  },
  {
    id: 'mouth-pupils', feature: 'lips', affects: ['lips.width', 'eyes.spacing'], lo: 0.7, hi: 0.95,
    measure: (P) =>
      (P(LM.mouthCornerLeft)[0] - P(LM.mouthCornerRight)[0]) / safe(eyeCentreX(P, LM.eyeLeft) - eyeCentreX(P, LM.eyeRight)),
  },
  {
    id: 'eye-face', feature: 'eyes', affects: ['eyes.size', 'face.width'], lo: 0.16, hi: 0.23,
    measure: (P) => {
      const ew = 0.5 * (dist(P(LM.eyeOuterLeft), P(LM.eyeInnerLeft)) + dist(P(LM.eyeOuterRight), P(LM.eyeInnerRight)));
      return ew / safe(P(454)[0] - P(234)[0]);
    },
  },
  {
    id: 'intercanthal-eye', feature: 'eyes', affects: ['eyes.spacing', 'eyes.size'], lo: 0.9, hi: 1.35,
    measure: (P) => {
      const ew = 0.5 * (dist(P(LM.eyeOuterLeft), P(LM.eyeInnerLeft)) + dist(P(LM.eyeOuterRight), P(LM.eyeInnerRight)));
      return (P(LM.eyeInnerLeft)[0] - P(LM.eyeInnerRight)[0]) / safe(ew);
    },
  },
  {
    id: 'facial-thirds', feature: 'face', affects: ['face.length', 'chin.length', 'nose.length'], lo: 0.95, hi: 1.2,
    // Shortening the lower third by more than ~6-9% reads as a collapsed (edentulous-looking) lower face.
    maxRelDrop: 0.06,
    measure: (P) => (P(LM.subnasale)[1] - P(LM.chin)[1]) / safe(P(LM.glabella)[1] - P(LM.subnasale)[1]),
  },
  {
    id: 'nasofrontal', feature: 'nose', affects: ['nose.bridge', 'nose.tipProjection', 'nose.tipRotation'], lo: 120, hi: 145,
    measure: (P) => profileAngle(P(LM.glabella), P(LM.noseBridgeTop), P(LM.noseTipLower)),
  },
  {
    id: 'nasolabial', feature: 'nose', affects: ['nose.tipRotation', 'nose.length', 'lips.upper', 'lips.position'], lo: 90, hi: 120,
    measure: (P) => profileAngle(P(LM.columella), P(LM.subnasale), P(LM.upperLipTop)),
  },
  {
    id: 'goode', feature: 'nose', affects: ['nose.tipProjection', 'nose.length', 'nose.bridge'], lo: 0.5, hi: 0.68,
    measure: (P) => {
      const alarZ = 0.5 * (P(LM.alaLeft)[2] + P(LM.alaRight)[2]);
      return (P(LM.noseTipLower)[2] - alarZ) / safe(dist(P(LM.noseBridgeTop), P(LM.noseTipLower)));
    },
  },
  {
    id: 'chin-lip', feature: 'jaw', affects: ['chin.projection', 'lips.lower', 'chin.length'], lo: -0.2, hi: 0.03,
    measure: (P, ipd) => (P(199)[2] - P(LM.lowerLipBottom)[2]) / ipd,
  },
  {
    id: 'vermilion-ratio', feature: 'lips', affects: ['lips.upper', 'lips.lower'], lo: 0.5, hi: 0.9,
    measure: (P) =>
      (P(LM.upperLipTop)[1] - P(LM.upperLipInner)[1]) / safe(P(LM.lowerLipInner)[1] - P(LM.lowerLipBottom)[1]),
  },
  {
    id: 'brow-eye', feature: 'brows', affects: ['brows.height', 'brows.tilt', 'eyes.height', 'eyes.size'], lo: 0.26, hi: 0.42,
    // A brow pressed down onto the lid looks heavy/tired: at most ~12% closer than the person's own (hard cap ~18%).
    maxRelDrop: 0.12,
    measure: (P, ipd) => (0.5 * (P(334)[1] + P(105)[1]) - 0.5 * (P(386)[1] + P(159)[1])) / ipd,
  },
  {
    id: 'jaw-face', feature: 'jaw', affects: ['jaw.width', 'face.vline', 'face.width', 'jaw.angle'], lo: 0.68, hi: 0.86,
    measure: (P) => (P(LM.jawAngleLeft)[0] - P(LM.jawAngleRight)[0]) / safe(P(454)[0] - P(234)[0]),
  },
  {
    id: 'canthal-tilt', feature: 'eyes', affects: ['eyes.tilt', 'eyes.size'], lo: -3, hi: 10,
    measure: (P) => {
      const l = Math.atan2(P(LM.eyeOuterLeft)[1] - P(LM.eyeInnerLeft)[1], P(LM.eyeOuterLeft)[0] - P(LM.eyeInnerLeft)[0]);
      const r = Math.atan2(P(LM.eyeOuterRight)[1] - P(LM.eyeInnerRight)[1], P(LM.eyeInnerRight)[0] - P(LM.eyeOuterRight)[0]);
      return 0.5 * (l + r) * DEG;
    },
  },
];

export interface ProportionState {
  /** Allowed [lo, hi] per proportion (see header). */
  allowLo: Float64Array;
  allowHi: Float64Array;
  halfBand: Float64Array;
  original: Float64Array;
}

export function makeLandmarkFn(pos: ArrayLike<number>, f: FaceFrame): LandmarkFn {
  const { origin: o, ex, ey, ez } = f;
  return (i) => {
    const dx = pos[3 * i] - o[0], dy = pos[3 * i + 1] - o[1], dz = pos[3 * i + 2] - o[2];
    return [
      dx * ex[0] + dy * ex[1] + dz * ex[2],
      dx * ey[0] + dy * ey[1] + dz * ey[2],
      dx * ez[0] + dy * ez[1] + dz * ez[2],
    ];
  };
}

export function measureAll(pos: ArrayLike<number>, f: FaceFrame, out = new Float64Array(PROPORTIONS.length)): Float64Array {
  const P = makeLandmarkFn(pos, f);
  for (let k = 0; k < PROPORTIONS.length; k++) out[k] = PROPORTIONS[k].measure(P, f.ipd);
  return out;
}

export function initProportions(basePos: ArrayLike<number>, f: FaceFrame): ProportionState {
  const n = PROPORTIONS.length;
  const original = measureAll(basePos, f);
  const allowLo = new Float64Array(n), allowHi = new Float64Array(n), halfBand = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const { lo, hi } = PROPORTIONS[k];
    const bw = hi - lo;
    const p0 = Number.isFinite(original[k]) ? original[k] : (lo + hi) / 2;
    allowLo[k] = Math.min(lo, p0) - 0.15 * bw;
    allowHi[k] = Math.max(hi, p0) + 0.15 * bw;
    halfBand[k] = 0.5 * bw;
    const drop = PROPORTIONS[k].maxRelDrop;
    if (drop !== undefined && p0 > 0) {
      allowLo[k] = Math.max(allowLo[k], p0 * (1 - drop));
      halfBand[k] = Math.min(halfBand[k], 0.5 * drop * p0);
    }
  }
  return { allowLo, allowHi, halfBand, original };
}

/** Normalised excess (>= 0) of each measured proportion outside its allowed zone. */
export function proportionExcess(measured: Float64Array, st: ProportionState, out: Float64Array): Float64Array {
  for (let k = 0; k < measured.length; k++) {
    const v = measured[k];
    let e = 0;
    if (!Number.isFinite(v)) e = 10;
    else if (v < st.allowLo[k]) e = (st.allowLo[k] - v) / st.halfBand[k];
    else if (v > st.allowHi[k]) e = (v - st.allowHi[k]) / st.halfBand[k];
    out[k] = e;
  }
  return out;
}
