/**
 * Synthetic MediaPipe-style detections generated from the canonical face. Used by the unit tests (and
 * handy for UI demos without a camera): rotate CANONICAL_POSITIONS by a known head pose, place the head
 * in front of a pinhole camera and project into the normalised landmark format of the UNMIRRORED frame.
 * Pure data, no DOM.
 */
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { LANDMARK_COUNT, MESH_VERTEX_COUNT } from '../core/types';
import { rotationFromPose, type HeadPose } from './pose';

export interface SyntheticCamera {
  width: number;
  height: number;
  /** Focal length in pixels. */
  focalPx: number;
  /** Distance from camera to the head origin, cm. */
  distanceCm: number;
  /** Head origin offset from the optical axis, cm (camera frame, +Y up). */
  offsetCm?: [number, number];
}

export const DEFAULT_CAMERA: SyntheticCamera = {
  width: 720, height: 1280, focalPx: 514, distanceCm: 32,
};

export interface SyntheticDetection {
  landmarks: Float32Array;
  /** 4x4 column-major transform, canonical cm -> camera (OpenGL camera looking down -Z). */
  transform: Float32Array;
}

// MediaPipe iris landmarks: 468 = right iris centre (+4 ring points), 473 = left iris centre (+4).
const RIGHT_EYE_RING = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
const LEFT_EYE_RING = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];

function centroid(idx: number[]): [number, number, number] {
  const c: [number, number, number] = [0, 0, 0];
  for (const i of idx) for (let a = 0; a < 3; a++) c[a] += CANONICAL_POSITIONS[i * 3 + a] / idx.length;
  return c;
}

/** Canonical positions extended to 478 points with approximate iris centres + ring points. */
function canonical478(): Float32Array {
  const out = new Float32Array(LANDMARK_COUNT * 3);
  out.set(CANONICAL_POSITIONS.subarray(0, MESH_VERTEX_COUNT * 3));
  const put = (base: number, c: [number, number, number]) => {
    const r = 0.58; // iris radius, cm
    const pts: [number, number, number][] = [c, [c[0] + r, c[1], c[2]], [c[0], c[1] + r, c[2]], [c[0] - r, c[1], c[2]], [c[0], c[1] - r, c[2]]];
    pts.forEach((p, k) => out.set(p, (base + k) * 3));
  };
  put(468, centroid(RIGHT_EYE_RING));
  put(473, centroid(LEFT_EYE_RING));
  return out;
}

const BASE = canonical478();

/** Project the canonical face (optionally with per-point edits in cm) at `pose`. */
export function synthesizeDetection(
  pose: HeadPose, cam: SyntheticCamera = DEFAULT_CAMERA, edit?: (pts: Float32Array) => void,
): SyntheticDetection {
  const pts = new Float32Array(BASE);
  edit?.(pts);
  const R = rotationFromPose(pose);
  const [ox, oy] = cam.offsetCm ?? [0, 0];
  const T = [ox, oy, -cam.distanceCm];
  const lm = new Float32Array(LANDMARK_COUNT * 3);
  const { width: W, height: H, focalPx: f, distanceCm: D } = cam;
  for (let i = 0; i < LANDMARK_COUNT; i++) {
    const x = pts[i * 3], y = pts[i * 3 + 1], z = pts[i * 3 + 2];
    const cx = R[0] * x + R[1] * y + R[2] * z + T[0];
    const cy = R[3] * x + R[4] * y + R[5] * z + T[1];
    const cz = R[6] * x + R[7] * y + R[8] * z + T[2];
    const depth = -cz;
    lm[i * 3] = (W / 2 + (f * cx) / depth) / W;
    lm[i * 3 + 1] = (H / 2 - (f * cy) / depth) / H;
    // MediaPipe z: relative to the head centre, same scale as x, smaller = closer to the camera.
    lm[i * 3 + 2] = (-(cz - T[2]) * f) / D / W;
  }
  const t = new Float32Array(16);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) t[c * 4 + r] = R[r * 3 + c];
  t[12] = T[0]; t[13] = T[1]; t[14] = T[2]; t[15] = 1;
  return { landmarks: lm, transform: t };
}

/** Close both eyelids by moving upper-lid points onto the lower lid (simulates a blink). */
export function closeEyes(pts: Float32Array): void {
  const pairs = [[159, 145], [160, 144], [158, 153], [161, 163], [157, 154], [386, 374], [385, 380], [387, 373], [388, 390], [384, 381]];
  for (const [up, lo] of pairs) pts[up * 3 + 1] = pts[lo * 3 + 1];
}

/** Open the mouth by dropping the lower inner/outer lip by `cm`. */
export function openMouth(pts: Float32Array, cm = 1.8): void {
  for (const i of [14, 17, 87, 178, 88, 95, 317, 402, 318, 324, 84, 181, 91, 146, 314, 405, 321, 375]) pts[i * 3 + 1] -= cm;
}
