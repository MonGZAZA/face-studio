/**
 * Review harness for adversarial naturalness tests of the edit engine (src/edit).
 *
 * Every metric here is computed INDEPENDENTLY of the engine's own guards (validity.ts / proportions.ts)
 * so a test can catch the engine grading its own homework too generously. All lengths are cm in the
 * model frame; the personal face frame (eye-centre midpoint, +X subject-left, +Y up, +Z out) is rebuilt
 * here from the base mesh so measurements are pose independent.
 */
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES, CANONICAL_UVS, MIRROR_MAP, VERTEX_COUNT } from '../data/canonicalFace';
import type { EditEngine, EditParams, FaceModel, FeatureId } from '../core/types';
import { LM } from '../core/landmarks';

export const N = VERTEX_COUNT;
export const TRIS = CANONICAL_TRIANGLES;
export const T = TRIS.length / 3;

export type V3 = [number, number, number];

export function makeModel(positions: Float32Array, source: FaceModel['source'] = 'sample'): FaceModel {
  return {
    positions,
    uvs: CANONICAL_UVS,
    triangles: CANONICAL_TRIANGLES,
    texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) },
    coverage: new Uint8Array(1),
    source,
    stats: { viewsUsed: 0, yawRangeDeg: [0, 0], meanResidualCm: 0 },
  };
}

export function scaledCanonical(k: number): Float32Array {
  const p = new Float32Array(N * 3);
  for (let i = 0; i < N * 3; i++) p[i] = CANONICAL_POSITIONS[i] * k;
  return p;
}

/**
 * A deliberately asymmetric face: the subject-left half of the lower face is 3 mm wider, the left eye
 * sits 1.5 mm higher and the nose deviates 2.5 mm to the subject's right (a classic crooked nose,
 * i.e. exactly the kind of person who books a rhinoplasty consultation).
 */
export function asymmetricCanonical(): Float32Array {
  const p = new Float32Array(CANONICAL_POSITIONS);
  const eyeL = centroid(p, LM.eyeLeft);
  for (let i = 0; i < N; i++) {
    const x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
    // Wider left jaw / lower cheek (smoothly confined to y < -1, x > 2).
    const lower = smooth01((-1 - y) / 4) * smooth01((x - 2) / 3);
    p[3 * i] += 0.3 * lower;
    // Higher left eye region (Gaussian around the left eye centre).
    const de = Math.hypot((x - eyeL[0]) / 2.2, (y - eyeL[1]) / 1.6);
    p[3 * i + 1] += 0.15 * Math.exp(-de * de);
    // Nose deviated toward the subject's right (-X), strongest at the tip.
    const dn = Math.hypot(x / 1.8, (y + 1.5) / 3.2);
    p[3 * i] -= 0.25 * Math.exp(-dn * dn) * smooth01((z - 4.5) / 2);
  }
  return p;
}

function smooth01(t: number): number {
  const u = Math.min(1, Math.max(0, t));
  return u * u * (3 - 2 * u);
}

export function centroid(p: ArrayLike<number>, ids: readonly number[]): V3 {
  const c: V3 = [0, 0, 0];
  for (const i of ids) for (let k = 0; k < 3; k++) c[k] += p[3 * i + k];
  return [c[0] / ids.length, c[1] / ids.length, c[2] / ids.length];
}

// ---------------------------------------------------------------------------------------------
// Face frame (independent re-implementation)
// ---------------------------------------------------------------------------------------------

export interface Frame { o: V3; ex: V3; ey: V3; ez: V3; ipd: number }

const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const nrm = (a: V3): V3 => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const crs = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

export function frameOf(p: ArrayLike<number>): Frame {
  const L = centroid(p, LM.eyeLeft), R = centroid(p, LM.eyeRight);
  const across = sub(L, R);
  const ex = nrm(across);
  const up = sub(vtx(p, LM.foreheadTop), vtx(p, LM.chin));
  const ey = nrm(sub(up, [ex[0] * dot(up, ex), ex[1] * dot(up, ex), ex[2] * dot(up, ex)]));
  return { o: [(L[0] + R[0]) / 2, (L[1] + R[1]) / 2, (L[2] + R[2]) / 2], ex, ey, ez: crs(ex, ey), ipd: Math.hypot(...across) };
}

export const vtx = (p: ArrayLike<number>, i: number): V3 => [p[3 * i], p[3 * i + 1], p[3 * i + 2]];

/** Landmark in frame coordinates of `f` (built from the BASE mesh so edits are measured, not re-normalised). */
export function inFrame(p: ArrayLike<number>, f: Frame, i: number): V3 {
  const d = sub(vtx(p, i), f.o);
  return [dot(d, f.ex), dot(d, f.ey), dot(d, f.ez)];
}

// ---------------------------------------------------------------------------------------------
// Mesh quality
// ---------------------------------------------------------------------------------------------

function triNormal(p: ArrayLike<number>, t: number): { n: V3; area: number } {
  const a = TRIS[3 * t], b = TRIS[3 * t + 1], c = TRIS[3 * t + 2];
  const u = sub(vtx(p, b), vtx(p, a)), v = sub(vtx(p, c), vtx(p, a));
  const cr = crs(u, v);
  const l = Math.hypot(...cr);
  return { n: l > 0 ? [cr[0] / l, cr[1] / l, cr[2] / l] : [0, 0, 0], area: l / 2 };
}

export interface MeshQuality {
  flips3d: number;        // triangles whose normal turned > 90 deg
  maxNormalTurnDeg: number;
  minAreaRatio: number;
  maxAreaRatio: number;
  maxEdgeStretch: number; // max over edges of max(l/l0, l0/l)
  frontalFlips: number;   // front-facing triangles whose frontal 2D orientation flipped
}

export function meshQuality(base: ArrayLike<number>, pos: ArrayLike<number>, f = frameOf(base)): MeshQuality {
  let flips3d = 0, maxTurn = 0, minA = Infinity, maxA = 0, maxStretch = 1, frontalFlips = 0;
  for (let t = 0; t < T; t++) {
    const b0 = triNormal(base, t), b1 = triNormal(pos, t);
    if (b0.area < 1e-6) continue;
    const r = b1.area / b0.area;
    minA = Math.min(minA, r); maxA = Math.max(maxA, r);
    const d = dot(b0.n, b1.n);
    if (d < 0) flips3d++;
    maxTurn = Math.max(maxTurn, Math.acos(Math.max(-1, Math.min(1, d))) * 180 / Math.PI);
    const fz0 = dot(b0.n, f.ez);
    if (fz0 > 0.3) {
      const s1 = projArea(pos, t, f);
      if (s1 <= 0) frontalFlips++;
    }
    for (let k = 0; k < 3; k++) {
      const i = TRIS[3 * t + k], j = TRIS[3 * t + ((k + 1) % 3)];
      const l0 = Math.hypot(...sub(vtx(base, i), vtx(base, j)));
      const l1 = Math.hypot(...sub(vtx(pos, i), vtx(pos, j)));
      if (l0 > 1e-6) maxStretch = Math.max(maxStretch, l1 / l0, l1 > 0 ? l0 / l1 : Infinity);
    }
  }
  return { flips3d, maxNormalTurnDeg: maxTurn, minAreaRatio: minA, maxAreaRatio: maxA, maxEdgeStretch: maxStretch, frontalFlips };
}

function proj(p: ArrayLike<number>, i: number, f: Frame): [number, number] {
  const d = sub(vtx(p, i), f.o);
  return [dot(d, f.ex), dot(d, f.ey)];
}

function projArea(p: ArrayLike<number>, t: number, f: Frame): number {
  const a = proj(p, TRIS[3 * t], f), b = proj(p, TRIS[3 * t + 1], f), c = proj(p, TRIS[3 * t + 2], f);
  return 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
}

/**
 * Number of pairs of vertex-disjoint, front-facing (in the BASE) triangles whose frontal projections
 * properly overlap. The base mesh is a height field over the frontal plane for front-facing triangles, so
 * a new overlap means the surface folded over itself as seen from the front.
 */
export function frontalOverlapPairs(base: ArrayLike<number>, pos: ArrayLike<number>, f = frameOf(base)): number {
  const front: number[] = [];
  for (let t = 0; t < T; t++) if (dot(triNormal(base, t).n, f.ez) > 0.3) front.push(t);
  const P = front.map((t) => [proj(pos, TRIS[3 * t], f), proj(pos, TRIS[3 * t + 1], f), proj(pos, TRIS[3 * t + 2], f)]);
  const bb = P.map((tri) => [
    Math.min(tri[0][0], tri[1][0], tri[2][0]), Math.max(tri[0][0], tri[1][0], tri[2][0]),
    Math.min(tri[0][1], tri[1][1], tri[2][1]), Math.max(tri[0][1], tri[1][1], tri[2][1]),
  ]);
  let count = 0;
  for (let a = 0; a < front.length; a++) {
    const ta = front[a];
    for (let b = a + 1; b < front.length; b++) {
      const tb = front[b];
      if (bb[a][1] <= bb[b][0] || bb[b][1] <= bb[a][0] || bb[a][3] <= bb[b][2] || bb[b][3] <= bb[a][2]) continue;
      let shared = false;
      for (let i = 0; i < 3 && !shared; i++) for (let j = 0; j < 3; j++) if (TRIS[3 * ta + i] === TRIS[3 * tb + j]) { shared = true; break; }
      if (shared) continue;
      if (trianglesOverlap(P[a], P[b])) count++;
    }
  }
  return count;
}

/**
 * Deepest frontal-projection penetration (mm) among overlapping pairs that are NEW relative to the base
 * (pairs already overlapping in the base, e.g. the closed mouth's inner lip under the outer lip, are ignored).
 */
export function newFrontalOverlapDepthMm(base: ArrayLike<number>, pos: ArrayLike<number>, f = frameOf(base)): number {
  const front: number[] = [];
  for (let t = 0; t < T; t++) if (dot(triNormal(base, t).n, f.ez) > 0.3) front.push(t);
  const tri = (p: ArrayLike<number>, t: number): P2[] => [proj(p, TRIS[3 * t], f), proj(p, TRIS[3 * t + 1], f), proj(p, TRIS[3 * t + 2], f)];
  let deepest = 0;
  for (let a = 0; a < front.length; a++) {
    for (let b = a + 1; b < front.length; b++) {
      const ta = front[a], tb = front[b];
      let shared = false;
      for (let i = 0; i < 3 && !shared; i++) for (let j = 0; j < 3; j++) if (TRIS[3 * ta + i] === TRIS[3 * tb + j]) { shared = true; break; }
      if (shared) continue;
      const A = tri(pos, ta), B = tri(pos, tb);
      if (!trianglesOverlap(A, B) || trianglesOverlap(tri(base, ta), tri(base, tb))) continue;
      deepest = Math.max(deepest, 10 * penetration(A, B));
    }
  }
  return deepest;
}

function penetration(A: P2[], B: P2[]): number {
  let best = Infinity;
  for (const tri of [A, B]) {
    for (let k = 0; k < 3; k++) {
      const p = tri[k], q = tri[(k + 1) % 3];
      const ax: P2 = [q[1] - p[1], p[0] - q[0]];
      const l = Math.hypot(ax[0], ax[1]) || 1;
      const pa = A.map((v) => (v[0] * ax[0] + v[1] * ax[1]) / l), pb = B.map((v) => (v[0] * ax[0] + v[1] * ax[1]) / l);
      best = Math.min(best, Math.max(...pa) - Math.min(...pb), Math.max(...pb) - Math.min(...pa));
    }
  }
  return Math.max(0, best);
}

type P2 = [number, number];
function trianglesOverlap(A: P2[], B: P2[]): boolean {
  // Separating axis test with a small inward tolerance so touching triangles do not count.
  const eps = 1e-5;
  for (const tri of [A, B]) {
    for (let k = 0; k < 3; k++) {
      const p = tri[k], q = tri[(k + 1) % 3];
      const ax: P2 = [q[1] - p[1], p[0] - q[0]];
      const l = Math.hypot(ax[0], ax[1]) || 1;
      let minA = Infinity, maxA = -Infinity, minB = Infinity, maxB = -Infinity;
      for (const v of A) { const s = (v[0] * ax[0] + v[1] * ax[1]) / l; minA = Math.min(minA, s); maxA = Math.max(maxA, s); }
      for (const v of B) { const s = (v[0] * ax[0] + v[1] * ax[1]) / l; minB = Math.min(minB, s); maxB = Math.max(maxB, s); }
      if (maxA <= minB + eps || maxB <= minA + eps) return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// Anthropometric proportions (independent formulas, literature bands)
// ---------------------------------------------------------------------------------------------

export interface Props {
  alarIntercanthal: number;   // alar width / intercanthal width (norm ~1.0)
  mouthAlar: number;          // mouth width / alar width (norm ~1.5)
  eyeFace: number;            // palpebral fissure width / bizygomatic width (norm ~0.2)
  intercanthalEye: number;    // intercanthal / eye width (norm ~1.0, "rule of fifths")
  lowerMiddleThird: number;   // (subnasale->menton) / (glabella->subnasale) vertical (norm ~1.0)
  upperLipLowerFace: number;  // (subnasale->stomion) / (stomion->menton) vertical (norm ~0.5, 1:2 rule)
  browEyeIpd: number;         // brow to upper lid height / IPD
  jawFace: number;            // bigonial / bizygomatic
  nasolabialDeg: number;
  nasofrontalDeg: number;
  chinWidthMouth: number;     // chin width (176-400) / mouth width
  philtrumCm: number;         // subnasale -> upper lip vermilion border (vertical)
  eyeOpeningCm: number;       // mean lid gap (159-145, 386-374)
}

const PROFILE = (a: V3, b: V3, c: V3) => {
  const u1 = a[1] - b[1], u2 = a[2] - b[2], v1 = c[1] - b[1], v2 = c[2] - b[2];
  return Math.acos(Math.max(-1, Math.min(1, (u1 * v1 + u2 * v2) / (Math.hypot(u1, u2) * Math.hypot(v1, v2))))) * 180 / Math.PI;
};

export function measure(p: ArrayLike<number>, f: Frame): Props {
  const P = (i: number) => inFrame(p, f, i);
  const d3 = (a: V3, b: V3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const eyeW = 0.5 * (d3(P(263), P(362)) + d3(P(33), P(133)));
  const zyg = P(454)[0] - P(234)[0];
  const alar = P(358)[0] - P(129)[0];
  const inter = P(362)[0] - P(133)[0];
  const mouth = P(291)[0] - P(61)[0];
  const stomion = 0.5 * (P(13)[1] + P(14)[1]);
  return {
    alarIntercanthal: alar / inter,
    mouthAlar: mouth / alar,
    eyeFace: eyeW / zyg,
    intercanthalEye: inter / eyeW,
    lowerMiddleThird: (P(2)[1] - P(152)[1]) / (P(9)[1] - P(2)[1]),
    upperLipLowerFace: (P(2)[1] - stomion) / (stomion - P(152)[1]),
    browEyeIpd: (0.5 * (P(334)[1] + P(105)[1]) - 0.5 * (P(386)[1] + P(159)[1])) / f.ipd,
    jawFace: (P(397)[0] - P(172)[0]) / zyg,
    nasolabialDeg: PROFILE(P(94), P(2), P(0)),
    nasofrontalDeg: PROFILE(P(9), P(168), P(4)),
    chinWidthMouth: (P(400)[0] - P(176)[0]) / mouth,
    philtrumCm: P(2)[1] - P(0)[1],
    eyeOpeningCm: 0.5 * ((P(159)[1] - P(145)[1]) + (P(386)[1] - P(374)[1])),
  };
}

// ---------------------------------------------------------------------------------------------
// Displacement analysis
// ---------------------------------------------------------------------------------------------

export function maxDisp(a: ArrayLike<number>, b: ArrayLike<number>, verts?: Iterable<number>): number {
  let m = 0;
  const it = verts ?? Array.from({ length: N }, (_, i) => i);
  for (const i of it) m = Math.max(m, Math.hypot(a[3 * i] - b[3 * i], a[3 * i + 1] - b[3 * i + 1], a[3 * i + 2] - b[3 * i + 2]));
  return m;
}

/** Max |mirror asymmetry| of the displacement field (cm), valid for a mirror-symmetric base mesh and its frame. */
export function displacementAsymmetry(base: ArrayLike<number>, pos: ArrayLike<number>, f: Frame): number {
  let m = 0;
  for (let i = 0; i < N; i++) {
    const j = MIRROR_MAP[i];
    const di = sub(inFrame(pos, f, i), inFrame(base, f, i));
    const dj = sub(inFrame(pos, f, j), inFrame(base, f, j));
    m = Math.max(m, Math.abs(di[0] + dj[0]), Math.abs(di[1] - dj[1]), Math.abs(di[2] - dj[2]));
  }
  return m;
}

export function verticesOf(engine: EditEngine, feature: FeatureId): number[] {
  const out: number[] = [];
  for (let i = 0; i < N; i++) if (engine.featureOfVertex(i) === feature) out.push(i);
  return out;
}

export const allAt = (engine: EditEngine, v: number): EditParams => Object.fromEntries(engine.controls.map((c) => [c.id, v]));

export function sumAbsEffective(e: EditParams): number {
  let s = 0;
  for (const v of Object.values(e)) s += Math.abs(v);
  return s;
}
