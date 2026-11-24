/**
 * Review-only synthetic data for end-to-end scan -> reconstruct -> photo checks.
 *
 * Deliberately INDEPENDENT of the product's own test helpers (reconstruct/testing/synth.ts uses weak
 * perspective and the very same landmark conversion the product uses, which makes its checks circular).
 * Here everything is derived from first principles with a real pinhole camera:
 *
 *  - Head pose R = Ry(yaw) * Rx(-pitch) * Rz(roll) (documented in core/types + scan/pose):
 *      yaw > 0  -> nose swings toward camera +X = right side of the UNMIRRORED image (subject's own left),
 *      pitch > 0 -> chin up (nose toward +Y).
 *  - Camera (OpenGL): +X image right, +Y up, looking down -Z. Point c = R p + (ox, oy, -D).
 *  - Pixel (continuous, pixel i spans [i, i+1)): X = W/2 + f cx / depth, Y = H/2 - f cy / depth, depth = -cz.
 *  - MediaPipe landmark: x = X / W, y = Y / H, z = (depth - D) * f / D / W (smaller = closer, x-scale).
 *  - Image: z-buffered, perspective-correct UV interpolation of a known UV-space texture function.
 */
import { BOUNDARY_LOOPS, CANONICAL_POSITIONS, CANONICAL_TRIANGLES, CANONICAL_UVS, VERTEX_COUNT } from '../data/canonicalFace';
import { createImage, type RGBAImage } from '../core/image';
import type { CapturedView, ScanResult } from '../core/types';

const N = VERTEX_COUNT;

export type Mat3 = number[];

export function poseMatrix(yawDeg: number, pitchDeg: number, rollDeg = 0): Mat3 {
  const r = Math.PI / 180;
  const y = yawDeg * r, p = -pitchDeg * r, z = rollDeg * r;
  const Ry = [Math.cos(y), 0, Math.sin(y), 0, 1, 0, -Math.sin(y), 0, Math.cos(y)];
  const Rx = [1, 0, 0, 0, Math.cos(p), -Math.sin(p), 0, Math.sin(p), Math.cos(p)];
  const Rz = [Math.cos(z), -Math.sin(z), 0, Math.sin(z), Math.cos(z), 0, 0, 0, 1];
  return mul(mul(Ry, Rx), Rz);
}

function mul(a: Mat3, b: Mat3): Mat3 {
  const o = new Array<number>(9).fill(0);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) o[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j];
  return o;
}

/** Deterministic PRNG + Gaussian. */
export function rng(seed: number): { u: () => number; g: () => number } {
  let a = seed >>> 0;
  const u = (): number => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const g = (): number => Math.sqrt(-2 * Math.log(Math.max(1e-12, u()))) * Math.cos(2 * Math.PI * u());
  return { u, g };
}

/**
 * "True" subject: canonical face, slightly larger (x1.05), with a narrower/longer nose, fuller chin
 * and a mild left/right asymmetry, so a reconstruction that just returns the canonical face fails.
 */
export function trueFace(): Float64Array {
  const p = Float64Array.from(CANONICAL_POSITIONS);
  for (let i = 0; i < N; i++) {
    let x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
    const nose = Math.exp(-((x / 2.2) ** 2 + ((y + 0.5) / 3) ** 2));
    x *= 1 - 0.18 * nose;
    z += 0.45 * nose;
    const chin = 1 / (1 + Math.exp((y + 6.5) / 0.8));
    y -= 0.7 * chin;
    z += 0.3 * chin;
    if (x > 2.5) z += 0.25 * Math.min(1, (x - 2.5) / 3); // asymmetric left cheek
    p[i * 3] = x * 1.05; p[i * 3 + 1] = y * 1.05; p[i * 3 + 2] = z * 1.05;
  }
  return p;
}

const RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
const LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];

/** 478 points: face + iris centres (eye-ring centroid, pushed 0.3 cm forward) with 4 contour points. */
export function with478(face: Float64Array): Float64Array {
  const out = new Float64Array(478 * 3);
  out.set(face.subarray(0, N * 3));
  const put = (base: number, ring: number[]): void => {
    const c = [0, 0, 0];
    for (const i of ring) for (let a = 0; a < 3; a++) c[a] += face[i * 3 + a] / ring.length;
    c[2] += 0.3;
    const r = 0.58;
    const pts = [c, [c[0] + r, c[1], c[2]], [c[0], c[1] + r, c[2]], [c[0] - r, c[1], c[2]], [c[0], c[1] - r, c[2]]];
    pts.forEach((q, k) => out.set(q, (base + k) * 3));
  };
  put(468, RIGHT_EYE);
  put(473, LEFT_EYE);
  return out;
}

export function trueIpd(face478: Float64Array): number {
  return Math.hypot(face478[468 * 3] - face478[473 * 3], face478[468 * 3 + 1] - face478[473 * 3 + 1], face478[468 * 3 + 2] - face478[473 * 3 + 2]);
}

export interface Camera { width: number; height: number; focalPx: number; distanceCm: number; offsetCm?: [number, number] }

export const PHONE_CAM: Camera = { width: 480, height: 640, focalPx: 470, distanceCm: 35 };

export interface Projected {
  /** Continuous pixel coords and depth per point. */
  X: Float64Array; Y: Float64Array; depth: Float64Array;
  landmarks: Float32Array;
  /** 4x4 column-major canonical -> camera transform (MediaPipe convention). */
  transform: Float32Array;
}

export function project(points: Float64Array, yaw: number, pitch: number, cam: Camera, roll = 0): Projected {
  const R = poseMatrix(yaw, pitch, roll);
  const n = points.length / 3;
  const [ox, oy] = cam.offsetCm ?? [0, 0];
  const { width: W, height: H, focalPx: f, distanceCm: D } = cam;
  const X = new Float64Array(n), Y = new Float64Array(n), depth = new Float64Array(n);
  const lm = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const x = points[i * 3], y = points[i * 3 + 1], z = points[i * 3 + 2];
    const cx = R[0] * x + R[1] * y + R[2] * z + ox;
    const cy = R[3] * x + R[4] * y + R[5] * z + oy;
    const cz = R[6] * x + R[7] * y + R[8] * z - D;
    const d = -cz;
    X[i] = W / 2 + (f * cx) / d;
    Y[i] = H / 2 - (f * cy) / d;
    depth[i] = d;
    lm[i * 3] = X[i] / W;
    lm[i * 3 + 1] = Y[i] / H;
    lm[i * 3 + 2] = ((d - D) * f) / D / W;
  }
  const t = new Float32Array(16);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) t[c * 4 + r] = R[r * 3 + c];
  t[12] = ox; t[13] = oy; t[14] = -D; t[15] = 1;
  return { X, Y, depth, landmarks: lm, transform: t };
}

// ---- Texture ground truth ---------------------------------------------------------------------------

/** Dot centres in UV space (a regular grid), used to measure texture registration. */
export const DOT_SPACING = 0.05;
export const DOT_SIGMA = 0.0075;

/**
 * Known UV texture: smooth skin-like ramps (R ~ u, G ~ v) plus dark Gaussian dots on a regular UV grid.
 * The dots give sub-texel registration measurements (centroid), the ramps catch gross flips.
 */
export function groundTruthTexture(u: number, v: number): [number, number, number] {
  const gu = Math.round(u / DOT_SPACING) * DOT_SPACING, gv = Math.round(v / DOT_SPACING) * DOT_SPACING;
  const d2 = (u - gu) ** 2 + (v - gv) ** 2;
  const dot = Math.exp(-d2 / (2 * DOT_SIGMA * DOT_SIGMA));
  const r = 90 + 130 * u, g = 70 + 110 * v, b = 110;
  const k = 1 - 0.75 * dot;
  return [r * k, g * k, b * k];
}

/**
 * Renders a textured mesh through a perspective camera: z-buffered, perspective-correct UVs.
 * `uvs` default to the canonical UVs, `triangles` to the canonical triangles.
 */
export function renderView(
  pts: Projected, tex: (u: number, v: number) => [number, number, number] = groundTruthTexture,
  width = PHONE_CAM.width, height = PHONE_CAM.height, gain: [number, number, number] = [1, 1, 1],
): RGBAImage {
  const img = createImage(width, height, [35, 38, 45, 255]);
  const zb = new Float32Array(width * height).fill(0); // stores 1/depth; larger = closer
  const T = CANONICAL_TRIANGLES, UV = CANONICAL_UVS;
  const { X, Y, depth } = pts;
  for (let t = 0; t < T.length; t += 3) {
    const a = T[t], b = T[t + 1], c = T[t + 2];
    const det = (Y[b] - Y[c]) * (X[a] - X[c]) + (X[c] - X[b]) * (Y[a] - Y[c]);
    if (Math.abs(det) < 1e-9) continue;
    const x0 = Math.max(0, Math.floor(Math.min(X[a], X[b], X[c]))), x1 = Math.min(width - 1, Math.ceil(Math.max(X[a], X[b], X[c])));
    const y0 = Math.max(0, Math.floor(Math.min(Y[a], Y[b], Y[c]))), y1 = Math.min(height - 1, Math.ceil(Math.max(Y[a], Y[b], Y[c])));
    const ia = 1 / depth[a], ib = 1 / depth[b], ic = 1 / depth[c];
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const px = x + 0.5, py = y + 0.5;
        const l0 = ((Y[b] - Y[c]) * (px - X[c]) + (X[c] - X[b]) * (py - Y[c])) / det;
        const l1 = ((Y[c] - Y[a]) * (px - X[c]) + (X[a] - X[c]) * (py - Y[c])) / det;
        const l2 = 1 - l0 - l1;
        if (l0 < 0 || l1 < 0 || l2 < 0) continue;
        const iz = l0 * ia + l1 * ib + l2 * ic;
        const k = y * width + x;
        if (iz <= zb[k]) continue;
        zb[k] = iz;
        // Perspective-correct barycentrics.
        const w0 = (l0 * ia) / iz, w1 = (l1 * ib) / iz, w2 = (l2 * ic) / iz;
        const u = w0 * UV[a * 2] + w1 * UV[b * 2] + w2 * UV[c * 2];
        const v = w0 * UV[a * 2 + 1] + w1 * UV[b * 2 + 1] + w2 * UV[c * 2 + 1];
        const col = tex(u, v);
        img.data[k * 4] = col[0] * gain[0]; img.data[k * 4 + 1] = col[1] * gain[1]; img.data[k * 4 + 2] = col[2] * gain[2];
      }
    }
  }
  return img;
}

// ---- Scans ------------------------------------------------------------------------------------------

export interface SynthViewSpec {
  yaw: number; pitch: number; roll?: number;
  /** Image-plane landmark noise (px) and depth noise (in x-normalised px). */
  noiseXY?: number; noiseZ?: number;
  /** Modify the 478 points before projecting the LANDMARKS (image still shows `imageShape`). */
  landmarkEdit?: (pts: Float64Array) => void;
  /** Modify the 478 points before projecting both the image and landmarks (e.g. a real blink). */
  shapeEdit?: (pts: Float64Array) => void;
  gain?: [number, number, number];
  sharpness?: number;
}

export function makeView(face478: Float64Array, spec: SynthViewSpec, cam: Camera = PHONE_CAM, seed = 1, id = 'v'): CapturedView {
  const shape = Float64Array.from(face478);
  spec.shapeEdit?.(shape);
  const imgPts = project(shape, spec.yaw, spec.pitch, cam, spec.roll ?? 0);
  const image = renderView(imgPts, groundTruthTexture, cam.width, cam.height, spec.gain);
  let lmPts = imgPts;
  if (spec.landmarkEdit) {
    const s2 = Float64Array.from(shape);
    spec.landmarkEdit(s2);
    lmPts = project(s2, spec.yaw, spec.pitch, cam, spec.roll ?? 0);
  }
  const lm = Float32Array.from(lmPts.landmarks);
  const { g } = rng(seed);
  const nxy = spec.noiseXY ?? 0.3, nz = spec.noiseZ ?? 3;
  for (let i = 0; i < 478; i++) {
    lm[i * 3] += (g() * nxy) / cam.width;
    lm[i * 3 + 1] += (g() * nxy) / cam.height;
    lm[i * 3 + 2] += (g() * nz) / cam.width;
  }
  return {
    id, image, landmarks: lm, transform: imgPts.transform,
    yawDeg: spec.yaw, pitchDeg: spec.pitch, rollDeg: spec.roll ?? 0,
    sharpness: spec.sharpness ?? 120, brightness: 130, timestamp: seed,
  };
}

export const ARC_POSES: [number, number][] = [[0, 0], [-38, 0], [-27, 0], [-17, 0], [-9, 0], [9, 0], [17, 0], [27, 0], [38, 0], [0, 16], [0, -16]];

export function makeScan(face478: Float64Array, specs: SynthViewSpec[], frontalIndex = 0, cam: Camera = PHONE_CAM): ScanResult {
  return {
    views: specs.map((s, k) => makeView(face478, s, cam, 1000 + k * 17, `v${k}`)),
    frontalIndex,
    source: specs.length === 1 ? 'photo' : 'scan',
  };
}

// ---- Measurements -----------------------------------------------------------------------------------

/** Best similarity (scale, rotation, translation) of a onto b (Umeyama), returns the mean / max vertex error in b units. */
export function similarityError(a: ArrayLike<number>, b: ArrayLike<number>, idx?: number[], allowScale = true): { mean: number; max: number; scale: number; perVertex: Float64Array } {
  const ids = idx ?? Array.from({ length: N }, (_, i) => i);
  const n = ids.length;
  const ca = [0, 0, 0], cb = [0, 0, 0];
  for (const i of ids) for (let k = 0; k < 3; k++) { ca[k] += a[i * 3 + k] / n; cb[k] += b[i * 3 + k] / n; }
  // Cross-covariance and Horn quaternion via power iteration on the 4x4 (shifted to be positive definite).
  const S = new Array<number>(9).fill(0);
  let va = 0;
  for (const i of ids) {
    const ax = a[i * 3] - ca[0], ay = a[i * 3 + 1] - ca[1], az = a[i * 3 + 2] - ca[2];
    const bx = b[i * 3] - cb[0], by = b[i * 3 + 1] - cb[1], bz = b[i * 3 + 2] - cb[2];
    S[0] += ax * bx; S[1] += ax * by; S[2] += ax * bz; S[3] += ay * bx; S[4] += ay * by; S[5] += ay * bz; S[6] += az * bx; S[7] += az * by; S[8] += az * bz;
    va += ax * ax + ay * ay + az * az;
  }
  const [xx, xy, xz, yx, yy, yz, zx, zy, zz] = S;
  const Nm = [
    xx + yy + zz, yz - zy, zx - xz, xy - yx,
    yz - zy, xx - yy - zz, xy + yx, zx + xz,
    zx - xz, xy + yx, -xx + yy - zz, yz + zy,
    xy - yx, zx + xz, yz + zy, -xx - yy + zz,
  ];
  const shift = Math.abs(xx) + Math.abs(yy) + Math.abs(zz) + Math.abs(xy) + Math.abs(xz) + Math.abs(yx) + Math.abs(yz) + Math.abs(zx) + Math.abs(zy);
  for (let i = 0; i < 4; i++) Nm[i * 5] += shift;
  let q = [1, 0, 0, 0];
  for (let it = 0; it < 500; it++) {
    const nq = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) nq[i] += Nm[i * 4 + j] * q[j];
    const l = Math.hypot(...nq);
    q = nq.map((v) => v / l);
  }
  const [w, x, y, z] = q;
  const R = [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
  let num = 0;
  for (const i of ids) {
    const ax = a[i * 3] - ca[0], ay = a[i * 3 + 1] - ca[1], az = a[i * 3 + 2] - ca[2];
    const bx = b[i * 3] - cb[0], by = b[i * 3 + 1] - cb[1], bz = b[i * 3 + 2] - cb[2];
    num += bx * (R[0] * ax + R[1] * ay + R[2] * az) + by * (R[3] * ax + R[4] * ay + R[5] * az) + bz * (R[6] * ax + R[7] * ay + R[8] * az);
  }
  const s = allowScale ? num / va : 1;
  const per = new Float64Array(N);
  let sum = 0, max = 0;
  for (const i of ids) {
    const ax = a[i * 3] - ca[0], ay = a[i * 3 + 1] - ca[1], az = a[i * 3 + 2] - ca[2];
    const px = s * (R[0] * ax + R[1] * ay + R[2] * az) + cb[0];
    const py = s * (R[3] * ax + R[4] * ay + R[5] * az) + cb[1];
    const pz = s * (R[6] * ax + R[7] * ay + R[8] * az) + cb[2];
    const e = Math.hypot(px - b[i * 3], py - b[i * 3 + 1], pz - b[i * 3 + 2]);
    per[i] = e; sum += e; if (e > max) max = e;
  }
  return { mean: sum / n, max, scale: s, perVertex: per };
}

export interface RegistrationReport {
  dotsMeasured: number;
  meanErrTexels: number;
  p90ErrTexels: number;
  maxErrTexels: number;
  /** Mean absolute colour error vs ground truth over well-covered interior texels (0..255). */
  meanColourErr: number;
  /** Worst dots (for diagnostics). */
  worst: { u: number; v: number; err: number }[];
}

/**
 * Registration of a baked texture against groundTruthTexture: for each grid dot whose neighbourhood is
 * fully inside the UV layout (kind == 1) and well observed, locate the darkness-weighted centroid in the
 * baked texture and compare with where the dot must be (texel centre convention u = (x + 0.5) / S,
 * row 0 = v 1).
 */
export function measureRegistration(texture: RGBAImage, coverage: Uint8Array, kind: Uint8Array, minCoverage = 60): RegistrationReport {
  const S = texture.width;
  const rad = Math.ceil(2.6 * DOT_SIGMA * S);
  const errs: { u: number; v: number; err: number }[] = [];
  const lum = (i: number): number => texture.data[i * 4] + texture.data[i * 4 + 1] + texture.data[i * 4 + 2];
  const truthLum = (x: number, y: number): number => {
    const c = groundTruthTexture((x + 0.5) / S, 1 - (y + 0.5) / S);
    return c[0] + c[1] + c[2];
  };
  for (let gu = DOT_SPACING; gu < 1; gu += DOT_SPACING) {
    for (let gv = DOT_SPACING; gv < 1; gv += DOT_SPACING) {
      const ex = gu * S - 0.5, ey = (1 - gv) * S - 0.5;
      const x0 = Math.round(ex) - rad, x1 = Math.round(ex) + rad, y0 = Math.round(ey) - rad, y1 = Math.round(ey) + rad;
      if (x0 < 0 || y0 < 0 || x1 >= S || y1 >= S) continue;
      let ok = true;
      for (let y = y0; y <= y1 && ok; y++) for (let x = x0; x <= x1; x++) {
        const i = y * S + x;
        if (kind[i] !== 1 || coverage[i] < minCoverage) { ok = false; break; }
      }
      if (!ok) continue;
      // Darkness relative to the local undotted base (estimated from the window border).
      let border = 0, nb = 0;
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        if (y !== y0 && y !== y1 && x !== x0 && x !== x1) continue;
        border += lum(y * S + x); nb++;
      }
      border /= nb;
      let sw = 0, sx = 0, sy = 0;
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const d = Math.max(0, border - lum(y * S + x));
        sw += d; sx += d * x; sy += d * y;
      }
      if (sw <= 1e-6) { errs.push({ u: gu, v: gv, err: Infinity }); continue; }
      // Same estimator on the ground truth removes the window-truncation bias exactly.
      let tb = 0, tn = 0;
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        if (y !== y0 && y !== y1 && x !== x0 && x !== x1) continue;
        tb += truthLum(x, y); tn++;
      }
      tb /= tn;
      let tw = 0, tx = 0, ty = 0;
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const d = Math.max(0, tb - truthLum(x, y));
        tw += d; tx += d * x; ty += d * y;
      }
      const err = Math.hypot(sx / sw - tx / tw, sy / sw - ty / tw);
      errs.push({ u: gu, v: gv, err });
    }
  }
  const sorted = errs.map((e) => e.err).sort((a, b) => a - b);
  let cs = 0, cn = 0;
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const i = y * S + x;
    if (kind[i] !== 1 || coverage[i] < minCoverage) continue;
    const c = groundTruthTexture((x + 0.5) / S, 1 - (y + 0.5) / S);
    for (let ch = 0; ch < 3; ch++) cs += Math.abs(texture.data[i * 4 + ch] - c[ch]);
    cn += 3;
  }
  return {
    dotsMeasured: errs.length,
    meanErrTexels: sorted.reduce((a, b) => a + b, 0) / Math.max(1, sorted.length),
    p90ErrTexels: sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.9))] ?? Infinity,
    maxErrTexels: sorted[sorted.length - 1] ?? Infinity,
    meanColourErr: cn ? cs / cn : Infinity,
    worst: [...errs].sort((a, b) => b.err - a.err).slice(0, 5),
  };
}

/** Per-texel distance (texels) to the UV silhouette polyline (BOUNDARY_LOOPS.silhouette), texel-centre convention. */
export function silhouetteDistance(size: number): Float32Array {
  const loop = BOUNDARY_LOOPS.silhouette;
  const P = loop.map((i) => [CANONICAL_UVS[i * 2] * size - 0.5, (1 - CANONICAL_UVS[i * 2 + 1]) * size - 0.5]);
  const out = new Float32Array(size * size);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    let best = Infinity;
    for (let k = 0; k < P.length; k++) {
      const [ax, ay] = P[k], [bx, by] = P[(k + 1) % P.length];
      const dx = bx - ax, dy = by - ay;
      const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)));
      best = Math.min(best, Math.hypot(x - ax - t * dx, y - ay - t * dy));
    }
    out[y * size + x] = best;
  }
  return out;
}
