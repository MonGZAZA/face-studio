/**
 * Mesh validity relative to the scanned (base) mesh. A triangle is invalid when the edit
 *   - changes its area outside [AREA_MIN, AREA_MAX] (bounded stretch / no degeneracy),
 *   - rotates its normal by more than ~78 degrees (no 3D flips), or
 *   - flips its orientation in the frontal face-plane projection (only judged for triangles that
 *     clearly face the camera in the base mesh; silhouette triangles are edge-on and skipped).
 */
import type { Vec3 } from './math';

export const AREA_MIN = 0.6;
export const AREA_MAX = 1.6;
const MIN_NORMAL_DOT = 0.2;
const FRONT_FACING = 0.2;

export interface ValidityRef {
  tris: ArrayLike<number>;
  area0: Float64Array;
  /** Unit base normals, 3 per triangle. */
  n0: Float64Array;
  /** Sign (+1/-1) of the base projected area for front-facing triangles, 0 = not judged in projection. */
  projSign0: Int8Array;
  /** Triangles that are degenerate in the base mesh are not judged at all. */
  judged: Uint8Array;
  ez: Vec3;
}

function triCross(pos: ArrayLike<number>, a: number, b: number, c: number, out: Vec3): void {
  const ux = pos[3 * b] - pos[3 * a], uy = pos[3 * b + 1] - pos[3 * a + 1], uz = pos[3 * b + 2] - pos[3 * a + 2];
  const vx = pos[3 * c] - pos[3 * a], vy = pos[3 * c + 1] - pos[3 * a + 1], vz = pos[3 * c + 2] - pos[3 * a + 2];
  out[0] = uy * vz - uz * vy;
  out[1] = uz * vx - ux * vz;
  out[2] = ux * vy - uy * vx;
}

export function initValidity(basePos: ArrayLike<number>, tris: ArrayLike<number>, ez: Vec3, scale: number): ValidityRef {
  const T = tris.length / 3;
  const area0 = new Float64Array(T), n0 = new Float64Array(T * 3);
  const projSign0 = new Int8Array(T), judged = new Uint8Array(T);
  const cr: Vec3 = [0, 0, 0];
  const minArea = 1e-7 * scale * scale;
  for (let t = 0; t < T; t++) {
    triCross(basePos, tris[3 * t], tris[3 * t + 1], tris[3 * t + 2], cr);
    const l = Math.sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
    area0[t] = l / 2;
    if (area0[t] <= minArea) continue;
    judged[t] = 1;
    n0[3 * t] = cr[0] / l; n0[3 * t + 1] = cr[1] / l; n0[3 * t + 2] = cr[2] / l;
    const proj = (cr[0] * ez[0] + cr[1] * ez[1] + cr[2] * ez[2]) / l; // cos of angle to the view axis
    if (Math.abs(proj) > FRONT_FACING) projSign0[t] = proj > 0 ? 1 : -1;
  }
  return { tris, area0, n0, projSign0, judged, ez };
}

/**
 * Counts invalid triangles of `pos`. When `badVerts` is given, marks the vertices of invalid
 * triangles with 1 (it is not cleared first). `stopAfter` allows an early exit for feasibility checks.
 */
export function countInvalid(pos: ArrayLike<number>, ref: ValidityRef, badVerts?: Uint8Array, stopAfter = Infinity): number {
  const { tris, area0, n0, projSign0, judged, ez } = ref;
  const T = area0.length;
  const cr: Vec3 = [0, 0, 0];
  let bad = 0;
  for (let t = 0; t < T; t++) {
    if (!judged[t]) continue;
    const a = tris[3 * t], b = tris[3 * t + 1], c = tris[3 * t + 2];
    triCross(pos, a, b, c, cr);
    const l = Math.sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
    const ratio = l / 2 / area0[t];
    let ok = ratio >= AREA_MIN && ratio <= AREA_MAX;
    if (ok) {
      const d = (cr[0] * n0[3 * t] + cr[1] * n0[3 * t + 1] + cr[2] * n0[3 * t + 2]) / l;
      ok = d >= MIN_NORMAL_DOT;
    }
    if (ok && projSign0[t] !== 0) {
      const proj = cr[0] * ez[0] + cr[1] * ez[1] + cr[2] * ez[2];
      ok = proj * projSign0[t] > 0;
    }
    if (!ok) {
      bad++;
      if (badVerts) { badVerts[a] = 1; badVerts[b] = 1; badVerts[c] = 1; }
      if (bad >= stopAfter) return bad;
    }
  }
  return bad;
}

/** Per-triangle area ratios (for diagnostics/tests). */
export function areaRatios(pos: ArrayLike<number>, ref: ValidityRef): Float64Array {
  const T = ref.area0.length;
  const out = new Float64Array(T);
  const cr: Vec3 = [0, 0, 0];
  for (let t = 0; t < T; t++) {
    triCross(pos, ref.tris[3 * t], ref.tris[3 * t + 1], ref.tris[3 * t + 2], cr);
    out[t] = ref.judged[t] ? Math.sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]) / 2 / ref.area0[t] : 1;
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Natural-mode strain: a CONTINUOUS measure of how close each triangle is to looking stretched.
// ---------------------------------------------------------------------------------------------

/**
 * Natural mode keeps a margin from the hard validity limits above so a natural edit can never look
 * as squeezed as a free-mode edit: area ratio within [NAT_AREA_MIN, NAT_AREA_MAX], every edge within
 * NAT_STRETCH (either way), normals turned by < ~53 deg and the frontal projection at least
 * NAT_PROJ_MIN of its base value (no near-folds seen from the front).
 */
export const NAT_AREA_MIN = 0.64;
export const NAT_AREA_MAX = 1.5;
export const NAT_STRETCH = 1.47;
const NAT_NORMAL_DOT = 0.6;
const NAT_PROJ_MIN = 0.12;

export interface StrainRef {
  tris: ArrayLike<number>;
  area0: Float64Array;
  n0: Float64Array;
  /** Base frontal (signed) doubled area for triangles judged in projection, else 0. */
  proj0: Float64Array;
  /** Base edge lengths, 3 per triangle (ab, bc, ca). */
  len0: Float64Array;
  judged: Uint8Array;
  ez: Vec3;
}

export function initStrain(basePos: ArrayLike<number>, v: ValidityRef): StrainRef {
  const T = v.area0.length;
  const proj0 = new Float64Array(T), len0 = new Float64Array(T * 3);
  const cr: Vec3 = [0, 0, 0];
  for (let t = 0; t < T; t++) {
    const a = v.tris[3 * t], b = v.tris[3 * t + 1], c = v.tris[3 * t + 2];
    triCross(basePos, a, b, c, cr);
    if (v.projSign0[t] !== 0) proj0[t] = cr[0] * v.ez[0] + cr[1] * v.ez[1] + cr[2] * v.ez[2];
    len0[3 * t] = edgeLen(basePos, a, b);
    len0[3 * t + 1] = edgeLen(basePos, b, c);
    len0[3 * t + 2] = edgeLen(basePos, c, a);
  }
  return { tris: v.tris, area0: v.area0, n0: v.n0, proj0, len0, judged: v.judged, ez: v.ez };
}

function edgeLen(p: ArrayLike<number>, i: number, j: number): number {
  const dx = p[3 * i] - p[3 * j], dy = p[3 * i + 1] - p[3 * j + 1], dz = p[3 * i + 2] - p[3 * j + 2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz); // Math.hypot is several times slower in V8 and this is the per-drag hot loop
}

/**
 * Per-triangle strain s_t >= 0 (0 = unchanged, 1 = at the natural-mode limit) written to `out`
 * (when given); returns max_t s_t. Each criterion is mapped linearly so s is a continuous (piecewise
 * smooth) function of the vertex positions, which keeps the limiter that uses it continuous too.
 */
export function strain(pos: ArrayLike<number>, ref: StrainRef, out?: Float64Array): number {
  const { tris, area0, n0, proj0, len0, judged, ez } = ref;
  const T = area0.length;
  const cr: Vec3 = [0, 0, 0];
  let worst = 0;
  for (let t = 0; t < T; t++) {
    if (!judged[t]) { if (out) out[t] = 0; continue; }
    const a = tris[3 * t], b = tris[3 * t + 1], c = tris[3 * t + 2];
    triCross(pos, a, b, c, cr);
    const l = Math.sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
    const r = l / 2 / area0[t];
    let s = r < 1 ? (1 - r) / (1 - NAT_AREA_MIN) : (r - 1) / (NAT_AREA_MAX - 1);
    const d = l > 0 ? (cr[0] * n0[3 * t] + cr[1] * n0[3 * t + 1] + cr[2] * n0[3 * t + 2]) / l : -1;
    const sn = (1 - d) / (1 - NAT_NORMAL_DOT);
    if (sn > s) s = sn;
    if (proj0[t] !== 0) {
      const p = (cr[0] * ez[0] + cr[1] * ez[1] + cr[2] * ez[2]) / proj0[t];
      const sp = (1 - p) / (1 - NAT_PROJ_MIN);
      if (sp > s) s = sp;
    }
    const e0 = edgeLen(pos, a, b) / len0[3 * t], e1 = edgeLen(pos, b, c) / len0[3 * t + 1], e2 = edgeLen(pos, c, a) / len0[3 * t + 2];
    const mx = Math.max(e0, e1, e2, 1 / Math.max(e0, 1e-9), 1 / Math.max(e1, 1e-9), 1 / Math.max(e2, 1e-9));
    const se = (mx - 1) / (NAT_STRETCH - 1);
    if (se > s) s = se;
    if (out) out[t] = s;
    if (s > worst) worst = s;
  }
  return worst;
}
