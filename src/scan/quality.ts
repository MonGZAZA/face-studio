/**
 * Frame-quality measures for the face scan. Pure functions over RGBAImage / landmark arrays (Node-testable).
 *
 * Landmarks are MediaPipe normalised coordinates of the UNMIRRORED frame (x,y in [0,1], y down).
 * Anything involving distances converts to pixels first, because x and y are normalised by different
 * frame dimensions.
 */
import type { RGBAImage } from '../core/image';
import { LM } from '../core/landmarks';

export interface Rect { x: number; y: number; w: number; h: number }

/** Longer side of the face crop used for sharpness/brightness. Fixed so sharpness is comparable between frames. */
export const QUALITY_CROP_SIDE = 160;

/** Normalised face box from the face-oval landmarks. */
export interface FaceBox { x0: number; y0: number; x1: number; y1: number; cx: number; cy: number; w: number; h: number }

export function faceBox(landmarks: ArrayLike<number>): FaceBox {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const i of LM.faceOval) {
    const x = landmarks[i * 3], y = landmarks[i * 3 + 1];
    if (x < x0) x0 = x; if (x > x1) x1 = x;
    if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  return { x0, y0, x1, y1, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, w: x1 - x0, h: y1 - y0 };
}

/** Pixel rectangle of the face (face-oval bounding box, optional relative margin), clamped to the frame. */
export function faceRect(landmarks: ArrayLike<number>, width: number, height: number, margin = 0): Rect {
  const b = faceBox(landmarks);
  const mx = b.w * margin, my = b.h * margin;
  const x0 = Math.max(0, Math.floor((b.x0 - mx) * width)), y0 = Math.max(0, Math.floor((b.y0 - my) * height));
  const x1 = Math.min(width, Math.ceil((b.x1 + mx) * width)), y1 = Math.min(height, Math.ceil((b.y1 + my) * height));
  return { x: x0, y: y0, w: Math.max(0, x1 - x0), h: Math.max(0, y1 - y0) };
}

/**
 * Face size relative to the frame: geometric mean of the face box sides over the frame's short side.
 * ~0.3 is a relaxed selfie at arm's length, ~0.5 is close.
 */
export function faceSizeRatio(landmarks: ArrayLike<number>, width: number, height: number): number {
  const b = faceBox(landmarks);
  return Math.sqrt(b.w * width * b.h * height) / Math.min(width, height);
}

/** Output size used by cropResize for a rect: never upscales, longer side <= maxSide. */
export function cropSize(rect: Rect, maxSide: number): { w: number; h: number } {
  const s = Math.min(1, maxSide / Math.max(1, rect.w, rect.h));
  return { w: Math.max(1, Math.round(rect.w * s)), h: Math.max(1, Math.round(rect.h * s)) };
}

/** Area-averaging (box filter) crop + downscale. Matches what the browser path does with drawImage. */
export function cropResize(img: RGBAImage, rect: Rect, maxSide: number): RGBAImage {
  const { w, h } = cropSize(rect, maxSide);
  const out = new Uint8ClampedArray(w * h * 4);
  const sx = rect.w / w, sy = rect.h / h;
  for (let oy = 0; oy < h; oy++) {
    const ya = Math.floor(rect.y + oy * sy), yb = Math.max(ya + 1, Math.floor(rect.y + (oy + 1) * sy));
    for (let ox = 0; ox < w; ox++) {
      const xa = Math.floor(rect.x + ox * sx), xb = Math.max(xa + 1, Math.floor(rect.x + (ox + 1) * sx));
      let r = 0, g = 0, b = 0, a = 0, n = 0;
      for (let y = Math.max(0, ya); y < Math.min(img.height, yb); y++) {
        for (let x = Math.max(0, xa); x < Math.min(img.width, xb); x++) {
          const i = (y * img.width + x) * 4;
          r += img.data[i]; g += img.data[i + 1]; b += img.data[i + 2]; a += img.data[i + 3]; n++;
        }
      }
      const o = (oy * w + ox) * 4;
      if (n) { out[o] = r / n; out[o + 1] = g / n; out[o + 2] = b / n; out[o + 3] = a / n; }
    }
  }
  return { width: w, height: h, data: out };
}

/** Rec.601 luma, 0..255. */
export function luma(img: RGBAImage): Float32Array {
  const n = img.width * img.height;
  const out = new Float32Array(n);
  const d = img.data;
  for (let i = 0; i < n; i++) out[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
  return out;
}

/** Mask of the ellipse inscribed in a w x h box, scaled by `scale` (keeps hair/background corners out). */
export function ellipseMask(w: number, h: number, scale = 0.9): Uint8Array {
  const m = new Uint8Array(w * h);
  const cx = (w - 1) / 2, cy = (h - 1) / 2, rx = (w / 2) * scale, ry = (h / 2) * scale;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const dx = (x - cx) / rx, dy = (y - cy) / ry;
      if (dx * dx + dy * dy <= 1) m[y * w + x] = 1;
    }
  return m;
}

/**
 * Variance of the 4-neighbour Laplacian (the classic focus measure): defocus and motion blur remove high
 * frequencies, which shrinks the Laplacian response and therefore its variance.
 */
export function laplacianVariance(gray: Float32Array, w: number, h: number, mask?: Uint8Array): number {
  let sum = 0, sum2 = 0, n = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      if (mask && !mask[i]) continue;
      const l = gray[i - 1] + gray[i + 1] + gray[i - w] + gray[i + w] - 4 * gray[i];
      sum += l; sum2 += l * l; n++;
    }
  }
  if (n < 2) return 0;
  const mean = sum / n;
  return Math.max(0, sum2 / n - mean * mean);
}

export interface FaceQuality {
  /** Variance of Laplacian over the inner face ellipse. */
  sharpness: number;
  /** Mean luma 0..255 over the inner face ellipse. */
  brightness: number;
}

/** Sharpness + brightness of a face crop (e.g. from cropResize, or a canvas crop of the video). */
export function measureFace(crop: RGBAImage): FaceQuality {
  const g = luma(crop);
  const mask = ellipseMask(crop.width, crop.height, 0.9);
  let s = 0, n = 0;
  for (let i = 0; i < g.length; i++) if (mask[i]) { s += g[i]; n++; }
  return { sharpness: laplacianVariance(g, crop.width, crop.height, mask), brightness: n ? s / n : 0 };
}

// ---- Landmark-based measures ----------------------------------------------------------------------

const dist = (lm: ArrayLike<number>, a: number, b: number, W: number, H: number) =>
  Math.hypot((lm[a * 3] - lm[b * 3]) * W, (lm[a * 3 + 1] - lm[b * 3 + 1]) * H);

/** EAR six-point sets [p1 corner, p2 upper, p3 upper, p4 corner, p5 lower, p6 lower]. */
const EYE_POINTS = {
  right: [33, 160, 158, 133, 153, 144],
  left: [362, 385, 387, 263, 373, 380],
} as const;

/**
 * Eye aspect ratio (Soukupova & Cech 2016): (|p2-p6| + |p3-p5|) / (2 |p1-p4|).
 * Open eyes ~0.25-0.35, a blink drops below ~0.15.
 */
export function eyeAspectRatio(landmarks: ArrayLike<number>, width: number, height: number, side: 'left' | 'right'): number {
  const [p1, p2, p3, p4, p5, p6] = EYE_POINTS[side];
  const horiz = dist(landmarks, p1, p4, width, height);
  if (horiz < 1e-6) return 0;
  return (dist(landmarks, p2, p6, width, height) + dist(landmarks, p3, p5, width, height)) / (2 * horiz);
}

/**
 * Eye openness robust to head turn: when the head is turned, the far eye is foreshortened and partly
 * hidden, so trust the eye nearer the camera. yaw > 0 (turned toward own left) shows the RIGHT eye.
 */
export function eyeOpenness(landmarks: ArrayLike<number>, width: number, height: number, yawDeg: number): number {
  const r = eyeAspectRatio(landmarks, width, height, 'right');
  const l = eyeAspectRatio(landmarks, width, height, 'left');
  if (yawDeg > 20) return r;
  if (yawDeg < -20) return l;
  return (r + l) / 2;
}

/** Inner-lip gap over mouth width. Neutral closed mouth < ~0.08; talking / open mouth > ~0.2. */
export function mouthOpenRatio(landmarks: ArrayLike<number>, width: number, height: number): number {
  const w = dist(landmarks, LM.mouthCornerRight, LM.mouthCornerLeft, width, height);
  if (w < 1e-6) return 0;
  return dist(landmarks, LM.upperLipInner, LM.lowerLipInner, width, height) / w;
}

/** Face height in pixels (face-oval box). Unlike eye distance it barely changes with yaw, so it is a good motion scale. */
export function faceScalePx(landmarks: ArrayLike<number>, height: number): number {
  const b = faceBox(landmarks);
  return Math.max(1, b.h * height);
}

/** Points used for motion: rigid, well-spread landmarks. */
const MOTION_POINTS = LM.rigid;

/**
 * Landmark motion between two frames, in face-heights per second (RMS over rigid points).
 * Normalising by face size makes the threshold independent of distance to the camera.
 *
 * The head's motion is the motion, linear in each point's 3D position, that best explains ALL 468 points (translation, zoom, a turn,
 * a nod, a roll), evaluated at the rigid points. Per-point tracker jitter averages out in that fit instead of reading as motion: with 3 px of
 * landmark noise the raw per-point RMS called a still head "moving" (0.36 face-heights/s, above the 0.32 capture limit) and the scan
 * stalled until its gates relaxed.
 */
export function landmarkMotion(
  prev: ArrayLike<number>, curr: ArrayLike<number>, dtMs: number, width: number, height: number,
): number {
  if (dtMs <= 0) return 0;
  const n = Math.min(468, Math.floor(Math.min(prev.length, curr.length) / 3));
  // Least squares d = [x y z 1] . c for dx and dy: linear in the 3D position, so it explains translation, zoom and any small rotation
  // (a turn moves the nose more than the cheeks, by depth). Centred coordinates for conditioning.
  const m = [0, 0, 0];
  for (let i = 0; i < n; i++) { m[0] += prev[i * 3] * width; m[1] += prev[i * 3 + 1] * height; m[2] += prev[i * 3 + 2] * width; }
  for (let k = 0; k < 3; k++) m[k] /= Math.max(1, n);
  const A = new Float64Array(16), bx = new Float64Array(4), by = new Float64Array(4);
  const f = [0, 0, 0, 1];
  for (let i = 0; i < n; i++) {
    f[0] = prev[i * 3] * width - m[0]; f[1] = prev[i * 3 + 1] * height - m[1]; f[2] = prev[i * 3 + 2] * width - m[2];
    const dx = (curr[i * 3] - prev[i * 3]) * width, dy = (curr[i * 3 + 1] - prev[i * 3 + 1]) * height;
    for (let r = 0; r < 4; r++) { bx[r] += f[r] * dx; by[r] += f[r] * dy; for (let c = 0; c < 4; c++) A[r * 4 + c] += f[r] * f[c]; }
  }
  const cx = n >= 8 ? solve4(A, bx) : null, cy = cx ? solve4(A, by) : null;
  let acc = 0;
  for (const i of MOTION_POINTS) {
    let dx: number, dy: number;
    if (cx && cy) {
      f[0] = prev[i * 3] * width - m[0]; f[1] = prev[i * 3 + 1] * height - m[1]; f[2] = prev[i * 3 + 2] * width - m[2];
      dx = cx[0] * f[0] + cx[1] * f[1] + cx[2] * f[2] + cx[3];
      dy = cy[0] * f[0] + cy[1] * f[1] + cy[2] * f[2] + cy[3];
    } else {
      dx = (curr[i * 3] - prev[i * 3]) * width; dy = (curr[i * 3 + 1] - prev[i * 3 + 1]) * height;
    }
    acc += dx * dx + dy * dy;
  }
  const rms = Math.sqrt(acc / MOTION_POINTS.length);
  return rms / faceScalePx(curr, height) / (dtMs / 1000);
}

/** 4x4 linear solve with partial pivoting (small ridge on the diagonal); null when singular. */
function solve4(A: Float64Array, b: Float64Array): number[] | null {
  const M = new Float64Array(20);
  let tr = 0; for (let r = 0; r < 4; r++) tr += A[r * 5];
  const ridge = 1e-9 * (tr || 1);
  for (let r = 0; r < 4; r++) { for (let c = 0; c < 4; c++) M[r * 5 + c] = A[r * 4 + c] + (r === c ? ridge : 0); M[r * 5 + 4] = b[r]; }
  for (let c = 0; c < 4; c++) {
    let p = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(M[r * 5 + c]) > Math.abs(M[p * 5 + c])) p = r;
    if (Math.abs(M[p * 5 + c]) < 1e-12) return null;
    if (p !== c) for (let k = 0; k < 5; k++) { const x = M[c * 5 + k]; M[c * 5 + k] = M[p * 5 + k]; M[p * 5 + k] = x; }
    for (let r = 0; r < 4; r++) {
      if (r === c) continue;
      const q = M[r * 5 + c] / M[c * 5 + c];
      for (let k = c; k < 5; k++) M[r * 5 + k] -= q * M[c * 5 + k];
    }
  }
  return [0, 1, 2, 3].map((r) => M[r * 5 + 4] / M[r * 5 + r]);
}
