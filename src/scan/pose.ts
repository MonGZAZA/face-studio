/**
 * Head pose (yaw / pitch / roll, degrees) from MediaPipe FaceLandmarker output. Pure maths, no DOM.
 *
 * Conventions (match CapturedView in src/core/types.ts):
 *  - Canonical frame: +X = subject's left, +Y = up, +Z = out of the face toward the camera.
 *  - Camera frame (MediaPipe facial transformation matrix, OpenGL style): +X = image right of the
 *    UNMIRRORED frame, +Y = up, camera looks down -Z. A subject looking straight into the camera has a
 *    rotation of ~identity (their left eye, canonical +X, appears on the image's right).
 *  - yaw   > 0: subject turned toward THEIR OWN left (nose swings toward camera +X / image right).
 *  - pitch > 0: chin up (nose swings toward +Y).
 *  - roll  > 0: head tilted so the subject's left eye is higher than the right (counter-clockwise as
 *    seen by the camera in the unmirrored image).
 *
 * We model the head rotation as R = Ry(yaw) * Rx(-pitch) * Rz(roll). The face's forward axis is then
 * R * e_z = (cos p sin y, sin p, cos p cos y), giving yaw = atan2(R02, R22), pitch = asin(R12), and the
 * remaining roll from row 1: (cos p sin r, cos p cos r, sin p) -> roll = atan2(R10, R11).
 */
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { LM } from '../core/landmarks';

export interface HeadPose {
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
}

/** 3x3 rotation, row-major: m[row * 3 + col]. */
export type Mat3 = Float64Array;

const DEG = 180 / Math.PI;
const RAD = Math.PI / 180;

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

/** Decompose a row-major 3x3 rotation into the documented yaw/pitch/roll. */
export function poseFromRotation(m: ArrayLike<number>): HeadPose {
  const pitch = Math.asin(clamp(m[5], -1, 1));
  const yaw = Math.atan2(m[2], m[8]);
  const roll = Math.atan2(m[3], m[4]);
  return { yawDeg: yaw * DEG, pitchDeg: pitch * DEG, rollDeg: roll * DEG };
}

/** Inverse of poseFromRotation: R = Ry(yaw) * Rx(-pitch) * Rz(roll), row-major. */
export function rotationFromPose(pose: HeadPose): Mat3 {
  const y = pose.yawDeg * RAD, p = -pose.pitchDeg * RAD, r = pose.rollDeg * RAD;
  const cy = Math.cos(y), sy = Math.sin(y), cp = Math.cos(p), sp = Math.sin(p), cr = Math.cos(r), sr = Math.sin(r);
  const Ry = [cy, 0, sy, 0, 1, 0, -sy, 0, cy];
  const Rx = [1, 0, 0, 0, cp, -sp, 0, sp, cp];
  const Rz = [cr, -sr, 0, sr, cr, 0, 0, 0, 1];
  return mul3(mul3(Ry, Rx), Rz);
}

function mul3(a: ArrayLike<number>, b: ArrayLike<number>): Mat3 {
  const o = new Float64Array(9);
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) o[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
  return o;
}

/**
 * True when `t` looks like a real MediaPipe transform: finite, a proper (non-degenerate) rotation part,
 * and not the identity placeholder used when the matrix is unavailable (a real face always sits at
 * a non-zero translation in front of the camera).
 */
export function isUsableTransform(t: ArrayLike<number> | null | undefined): t is ArrayLike<number> {
  if (!t || t.length < 16) return false;
  for (let i = 0; i < 16; i++) if (!Number.isFinite(t[i])) return false;
  const translation = Math.hypot(t[12], t[13], t[14]);
  let offIdentity = 0;
  for (let i = 0; i < 16; i++) offIdentity += Math.abs(t[i] - (i % 5 === 0 ? 1 : 0));
  if (offIdentity < 1e-6 || translation < 1e-6) return false;
  // Column norms of the 3x3 part must be non-degenerate (the matrix may carry a uniform scale).
  for (let c = 0; c < 3; c++) if (Math.hypot(t[c * 4], t[c * 4 + 1], t[c * 4 + 2]) < 1e-6) return false;
  return true;
}

/** Pose from MediaPipe's 4x4 column-major facial transformation matrix (canonical cm -> camera). */
export function poseFromMatrix(t: ArrayLike<number>): HeadPose | null {
  if (!isUsableTransform(t)) return null;
  // Column-major: element (row r, col c) = t[c * 4 + r]. Normalise columns to strip any scale.
  const m = new Float64Array(9);
  for (let c = 0; c < 3; c++) {
    const n = Math.hypot(t[c * 4], t[c * 4 + 1], t[c * 4 + 2]);
    for (let r = 0; r < 3; r++) m[r * 3 + c] = t[c * 4 + r] / n;
  }
  return poseFromRotation(m);
}

/**
 * Landmark-only fallback: rigidly align the canonical model's stable points to the detected landmarks
 * lifted to 3D as (x*W, -y*H, -z*W) (canonical-handed pixels, see core/types.ts), using Horn's
 * closed-form quaternion method. Robust to scale and translation; slightly biased by perspective
 * (a few degrees at selfie distance), which is fine for binning.
 */
export function poseFromLandmarks(landmarks: ArrayLike<number>, width: number, height: number): HeadPose | null {
  const idx = LM.rigid;
  const n = idx.length;
  if (landmarks.length < 468 * 3 || width <= 0 || height <= 0) return null;
  const src = new Float64Array(n * 3), dst = new Float64Array(n * 3);
  const cs = [0, 0, 0], cd = [0, 0, 0];
  for (let k = 0; k < n; k++) {
    const i = idx[k];
    src[k * 3] = CANONICAL_POSITIONS[i * 3];
    src[k * 3 + 1] = CANONICAL_POSITIONS[i * 3 + 1];
    src[k * 3 + 2] = CANONICAL_POSITIONS[i * 3 + 2];
    dst[k * 3] = landmarks[i * 3] * width;
    dst[k * 3 + 1] = -landmarks[i * 3 + 1] * height;
    dst[k * 3 + 2] = -landmarks[i * 3 + 2] * width;
    for (let a = 0; a < 3; a++) { cs[a] += src[k * 3 + a] / n; cd[a] += dst[k * 3 + a] / n; }
  }
  for (const v of dst) if (!Number.isFinite(v)) return null;
  // Cross-covariance S[a][b] = sum (src_a - cs_a)(dst_b - cd_b).
  const S = new Float64Array(9);
  for (let k = 0; k < n; k++)
    for (let a = 0; a < 3; a++)
      for (let b = 0; b < 3; b++) S[a * 3 + b] += (src[k * 3 + a] - cs[a]) * (dst[k * 3 + b] - cd[b]);
  const [Sxx, Sxy, Sxz, Syx, Syy, Syz, Szx, Szy, Szz] = S;
  // Horn (1987): the unit quaternion maximising the alignment is the top eigenvector of N.
  const N = [
    Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx,
    Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz,
    Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy,
    Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz,
  ];
  const q = topEigenvector4(N);
  if (!q) return null;
  const [w, x, y, z] = q;
  const R = new Float64Array([
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ]);
  return poseFromRotation(R);
}

/** Cyclic Jacobi eigen-decomposition of a symmetric 4x4 matrix; returns the unit eigenvector of the largest eigenvalue. */
function topEigenvector4(input: number[]): [number, number, number, number] | null {
  const a = Float64Array.from(input);
  const v = new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  for (let sweep = 0; sweep < 50; sweep++) {
    let off = 0;
    for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) off += a[p * 4 + q] ** 2;
    if (off < 1e-18) break;
    for (let p = 0; p < 4; p++) {
      for (let q = p + 1; q < 4; q++) {
        const apq = a[p * 4 + q];
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (a[q * 4 + q] - a[p * 4 + p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < 4; k++) { // A <- A J (columns p, q)
          const akp = a[k * 4 + p], akq = a[k * 4 + q];
          a[k * 4 + p] = c * akp - s * akq;
          a[k * 4 + q] = s * akp + c * akq;
        }
        for (let k = 0; k < 4; k++) { // A <- J^T A (rows p, q)
          const apk = a[p * 4 + k], aqk = a[q * 4 + k];
          a[p * 4 + k] = c * apk - s * aqk;
          a[q * 4 + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < 4; k++) { // V <- V J
          const vkp = v[k * 4 + p], vkq = v[k * 4 + q];
          v[k * 4 + p] = c * vkp - s * vkq;
          v[k * 4 + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  let best = 0;
  for (let i = 1; i < 4; i++) if (a[i * 4 + i] > a[best * 4 + best]) best = i;
  const q: [number, number, number, number] = [v[best], v[4 + best], v[8 + best], v[12 + best]];
  const n = Math.hypot(...q);
  if (!(n > 0)) return null;
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

/** Best available pose: the transformation matrix when usable, else the landmark fit, else frontal. */
export function estimatePose(
  landmarks: ArrayLike<number>, width: number, height: number, transform?: ArrayLike<number> | null,
): HeadPose {
  return (transform && poseFromMatrix(transform)) || poseFromLandmarks(landmarks, width, height) || { yawDeg: 0, pitchDeg: 0, rollDeg: 0 };
}
