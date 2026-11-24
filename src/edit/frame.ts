/**
 * Personal face frame: an orthonormal basis attached to the scanned face so all editing rules
 * can be written in a pose-independent, scale-normalised coordinate system.
 *
 *   origin = midpoint of the two eye centres (so the facial midline is x = 0)
 *   ex     = right-eye-centre -> left-eye-centre   (+X = subject's left, as in the canonical frame)
 *   ey     = forehead(10) - menton(152), orthogonalised against ex   (+Y = up)
 *   ez     = ex x ey                                (+Z = out of the face, toward the viewer)
 *   scale  = IPD / IPD of the canonical model     (1.0 for an average adult face)
 */
import { CANONICAL_POSITIONS, MIRROR_MAP, VERTEX_COUNT } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import type { Vec3 } from './math';

export interface FaceFrame {
  origin: Vec3;
  ex: Vec3;
  ey: Vec3;
  ez: Vec3;
  /** Eye-centre distance in model units. */
  ipd: number;
  /** ipd / CANONICAL_IPD: multiply canonical-cm lengths by this to get model units. */
  scale: number;
}

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len = (a: Vec3) => Math.sqrt(dot(a, a));
const norm = (a: Vec3): Vec3 => {
  const l = len(a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

export function vertex(pos: ArrayLike<number>, i: number): Vec3 {
  return [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]];
}

function centroid(pos: ArrayLike<number>, ids: readonly number[]): Vec3 {
  const c: Vec3 = [0, 0, 0];
  for (const i of ids) {
    c[0] += pos[3 * i];
    c[1] += pos[3 * i + 1];
    c[2] += pos[3 * i + 2];
  }
  return [c[0] / ids.length, c[1] / ids.length, c[2] / ids.length];
}

export function eyeCentres(pos: ArrayLike<number>): { left: Vec3; right: Vec3 } {
  return { left: centroid(pos, LM.eyeLeft), right: centroid(pos, LM.eyeRight) };
}

/** Eye-centre distance of the canonical model (cm), the reference for all physical magnitudes. */
export const CANONICAL_IPD = (() => {
  const { left, right } = eyeCentres(CANONICAL_POSITIONS);
  return len(sub(left, right));
})();

export function buildFrame(pos: ArrayLike<number>): FaceFrame {
  const { left, right } = eyeCentres(pos);
  const across = sub(left, right);
  const ipd = len(across);
  const ex = norm(across);
  const upRaw = sub(vertex(pos, LM.foreheadTop), vertex(pos, LM.chin));
  const ey = norm(sub(upRaw, [ex[0] * dot(upRaw, ex), ex[1] * dot(upRaw, ex), ex[2] * dot(upRaw, ex)]));
  const ez = cross(ex, ey);
  const origin: Vec3 = [(left[0] + right[0]) / 2, (left[1] + right[1]) / 2, (left[2] + right[2]) / 2];
  return { origin, ex, ey, ez, ipd, scale: ipd / CANONICAL_IPD };
}

/** All vertices expressed in the face frame (Float64, xyz interleaved). */
export function toFrameCoords(pos: ArrayLike<number>, f: FaceFrame, n = VERTEX_COUNT): Float64Array {
  const out = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) {
    const d: Vec3 = [pos[3 * i] - f.origin[0], pos[3 * i + 1] - f.origin[1], pos[3 * i + 2] - f.origin[2]];
    out[3 * i] = dot(d, f.ex);
    out[3 * i + 1] = dot(d, f.ey);
    out[3 * i + 2] = dot(d, f.ez);
  }
  return out;
}

/** One landmark in frame coordinates. */
export function frameLandmark(pos: ArrayLike<number>, f: FaceFrame, i: number): Vec3 {
  const d: Vec3 = [pos[3 * i] - f.origin[0], pos[3 * i + 1] - f.origin[1], pos[3 * i + 2] - f.origin[2]];
  return [dot(d, f.ex), dot(d, f.ey), dot(d, f.ez)];
}

/**
 * Mirror-symmetrised copy of frame coordinates: q_i = (p_i + M p_mirror(i)) / 2 with M = diag(-1,1,1).
 * Editing rules are evaluated on this symmetric mesh so the resulting fields are exactly symmetric.
 */
export function symmetrise(frameCoords: Float64Array, n = VERTEX_COUNT): Float64Array {
  const out = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) {
    const m = MIRROR_MAP[i];
    out[3 * i] = 0.5 * (frameCoords[3 * i] - frameCoords[3 * m]);
    out[3 * i + 1] = 0.5 * (frameCoords[3 * i + 1] + frameCoords[3 * m + 1]);
    out[3 * i + 2] = 0.5 * (frameCoords[3 * i + 2] + frameCoords[3 * m + 2]);
  }
  return out;
}

/** In-place symmetrisation of a per-vertex vector field given in frame coordinates. */
export function symmetriseField(field: Float64Array, n = VERTEX_COUNT): void {
  const tmp = new Float64Array(field);
  for (let i = 0; i < n; i++) {
    const m = MIRROR_MAP[i];
    field[3 * i] = 0.5 * (tmp[3 * i] - tmp[3 * m]);
    field[3 * i + 1] = 0.5 * (tmp[3 * i + 1] + tmp[3 * m + 1]);
    field[3 * i + 2] = 0.5 * (tmp[3 * i + 2] + tmp[3 * m + 2]);
  }
}

/** Rotates a frame-space field into model space (no translation): d_model = [ex ey ez] d_frame. */
export function fieldToModel(field: Float64Array, f: FaceFrame, out: Float32Array | Float64Array, offset = 0, n = VERTEX_COUNT): void {
  const { ex, ey, ez } = f;
  for (let i = 0; i < n; i++) {
    const x = field[3 * i], y = field[3 * i + 1], z = field[3 * i + 2];
    out[offset + 3 * i] = x * ex[0] + y * ey[0] + z * ez[0];
    out[offset + 3 * i + 1] = x * ex[1] + y * ey[1] + z * ez[1];
    out[offset + 3 * i + 2] = x * ex[2] + y * ey[2] + z * ez[2];
  }
}

export const vec = { sub, dot, len, norm, cross };
