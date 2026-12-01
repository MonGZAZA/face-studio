/**
 * Hybrid 3D for the live mirror: the person's real camera pixels stay (that is where the realism comes from), and the edited 3D
 * mesh adds only what 3D genuinely knows:
 *
 *  - a depth value per vertex (camera-space depth of the EDITED surface), so the GPU's depth test orders overlaps (a nose
 *    in front of a turned cheek) instead of a painter's sort of whole triangles;
 *  - a "fill" amount per vertex: where the warp stretches a triangle far beyond its source (a nose side the camera never saw,
 *    a cheek that turns toward the camera because of the edit) the camera has too few pixels, so the SCAN texture is blended in
 *    instead, matched in brightness to the live image. Pure functions, unit-tested; no DOM.
 */
import type { RGBAImage } from '../core/image';

/** Depth (NDC z) of everything that is not the face: the background and the warp band sit behind the face. */
export const FAR_Z = 0.95;
/** Camera-space depth range (cm) mapped onto NDC z -0.85..0.85 around the face's mean depth. */
export const DEPTH_RANGE_CM = 12;

/** Per face vertex NDC z from camera-space depth (larger depth = nearer to the camera, as in the warp's painter order). */
export function depthToNdc(depthCm: ArrayLike<number>, faceVertexCount: number, vertexCount: number, out?: Float32Array): Float32Array {
  const z = out && out.length === vertexCount ? out : new Float32Array(vertexCount);
  let mean = 0;
  for (let i = 0; i < faceVertexCount; i++) mean += depthCm[i];
  mean /= Math.max(1, faceVertexCount);
  for (let i = 0; i < faceVertexCount; i++) z[i] = Math.max(-0.85, Math.min(0.85, -(depthCm[i] - mean) / DEPTH_RANGE_CM));
  for (let i = faceVertexCount; i < vertexCount; i++) z[i] = FAR_Z;
  return z;
}

const smooth = (a: number, b: number, x: number) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** Triangle area growth beyond which the scan texture starts to replace stretched camera pixels, and where it fully does. */
export const STRETCH_FROM = 1.35, STRETCH_FULL = 2.4;
/** Triangles smaller than this on screen (px^2) are ignored: nothing visible to fill. */
export const MIN_VISIBLE_AREA = 6;

export interface StretchInput {
  srcX: ArrayLike<number>; srcY: ArrayLike<number>; dstX: ArrayLike<number>; dstY: ArrayLike<number>;
  faceTris: ArrayLike<number>; vertexCount: number;
}

/**
 * Per vertex 0..1: how much of the scan texture to blend in. For every face triangle, ratio = (area as drawn) / (area in the
 * camera frame); only triangles that GROW (an edge-on triangle that the edit turns toward the camera is the extreme case) count.
 */
export function stretchFill(f: StretchInput, out?: Float32Array): Float32Array {
  const fill = out && out.length === f.vertexCount ? out : new Float32Array(f.vertexCount);
  fill.fill(0);
  const T = f.faceTris.length / 3;
  // The front-facing sign: whichever orientation most of the visible area has in the camera frame.
  let pos = 0, neg = 0;
  const A = new Float64Array(T), D = new Float64Array(T);
  for (let t = 0; t < T; t++) {
    const a = f.faceTris[t * 3], b = f.faceTris[t * 3 + 1], c = f.faceTris[t * 3 + 2];
    A[t] = (f.srcX[b] - f.srcX[a]) * (f.srcY[c] - f.srcY[a]) - (f.srcX[c] - f.srcX[a]) * (f.srcY[b] - f.srcY[a]);
    D[t] = (f.dstX[b] - f.dstX[a]) * (f.dstY[c] - f.dstY[a]) - (f.dstX[c] - f.dstX[a]) * (f.dstY[b] - f.dstY[a]);
    if (A[t] > 0) pos += A[t]; else neg -= A[t];
  }
  const front = pos >= neg ? 1 : -1;
  for (let t = 0; t < T; t++) {
    const dst = D[t] * front, src = Math.max(0, A[t] * front);
    if (dst < MIN_VISIBLE_AREA) continue;                       // not visible as drawn
    const w = smooth(STRETCH_FROM, STRETCH_FULL, dst / Math.max(1, src));
    if (w <= 0) continue;
    for (let k = 0; k < 3; k++) { const v = f.faceTris[t * 3 + k]; if (w > fill[v]) fill[v] = w; }
  }
  return fill;
}

/** Mean luminance (0..1) of the scan texture around each vertex's UV (a small patch), computed once per scan. */
export function scanLumaPerVertex(texture: RGBAImage, uvs: ArrayLike<number>, count: number, radius = 3): Float32Array {
  const out = new Float32Array(count);
  const { width: w, height: h, data } = texture;
  for (let i = 0; i < count; i++) {
    const cx = Math.round(uvs[i * 2] * (w - 1)), cy = Math.round((1 - uvs[i * 2 + 1]) * (h - 1));
    let s = 0, n = 0;
    for (let dy = -radius; dy <= radius; dy++) for (let dx = -radius; dx <= radius; dx++) {
      const x = Math.min(w - 1, Math.max(0, cx + dx)), y = Math.min(h - 1, Math.max(0, cy + dy)), p = (y * w + x) * 4;
      s += 0.2126 * data[p] + 0.7152 * data[p + 1] + 0.0722 * data[p + 2]; n++;
    }
    out[i] = s / n / 255;
  }
  return out;
}

/**
 * Per vertex brightness gain that makes the scan texture match the live image there (live luminance at the vertex's camera
 * position / the scan's luminance at its UV), only computed where it will be used. Clamped to a sensible range.
 */
export function fillGain(
  fill: ArrayLike<number>, srcX: ArrayLike<number>, srcY: ArrayLike<number>, scanLuma: ArrayLike<number>,
  liveLuma: (x: number, y: number) => number, faceVertexCount: number, out?: Float32Array,
): Float32Array {
  const g = out && out.length === fill.length ? out : new Float32Array(fill.length);
  g.fill(1);
  for (let i = 0; i < faceVertexCount; i++) {
    if (fill[i] <= 0.01) continue;
    const live = liveLuma(srcX[i], srcY[i]);
    g[i] = live > 0 ? Math.max(0.5, Math.min(1.8, live / Math.max(0.05, scanLuma[i]))) : 1;
  }
  return g;
}
