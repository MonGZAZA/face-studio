/**
 * A tiny CPU rasteriser for testing the live warp as a whole IMAGE, not just vertex positions (test support, not shipped).
 *
 * Truth: the edited face, with a texture glued to its surface, drawn through a real pinhole camera with a z-buffer.
 * Warp:  the frame of the UNEDITED face (same texture), re-drawn triangle by triangle exactly as the mirror does (band, then the
 *        face triangles in the order `computeLiveWarp` returns them, no culling, last one wins).
 * The difference between the two is what a viewer would see as error (including folded or mirrored triangles).
 */
import type { LiveWarpFrame } from './liveWarp';

export interface Cam { W: number; H: number; f: number; D: number }
export const BACKGROUND = 60;

/** The texture painted on the skin: depends only on the SCANNED surface position (cm), so it travels with the surface. */
export const skinTexture = (x: number, y: number): number => 128 + 90 * Math.sin((2 * Math.PI * x) / 1.2) * Math.sin((2 * Math.PI * y) / 1.2);

export interface Projected { px: Float64Array; py: Float64Array; z: Float64Array }

/** Pinhole projection of a model (cm) rotated by yaw / pitch (degrees); z is the depth toward the camera. */
export function projectModel(pos: Float32Array, yawDeg: number, pitchDeg: number, cam: Cam): Projected {
  const a = (yawDeg * Math.PI) / 180, b = (pitchDeg * Math.PI) / 180;
  const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
  const n = pos.length / 3;
  const px = new Float64Array(n), py = new Float64Array(n), z = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const x0 = pos[i * 3], y0 = pos[i * 3 + 1], z0 = pos[i * 3 + 2];
    const x1 = ca * x0 + sa * z0, z1 = -sa * x0 + ca * z0;
    const y2 = cb * y0 - sb * z1, z2 = sb * y0 + cb * z1;
    const Z = cam.D - z2;
    px[i] = cam.W / 2 + (cam.f * x1) / Z; py[i] = cam.H / 2 - (cam.f * y2) / Z; z[i] = z2;
  }
  return { px, py, z };
}

/** Scan-converts one triangle (any winding), calling `put(x, y, w0, w1, w2)` with barycentric weights for each covered pixel. */
export function fillTriangle(
  ax: number, ay: number, bx: number, by: number, cx: number, cy: number, W: number, H: number,
  put: (x: number, y: number, w0: number, w1: number, w2: number) => void,
): void {
  const den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
  if (Math.abs(den) < 1e-9) return;
  const x0 = Math.max(0, Math.floor(Math.min(ax, bx, cx))), x1 = Math.min(W - 1, Math.ceil(Math.max(ax, bx, cx)));
  const y0 = Math.max(0, Math.floor(Math.min(ay, by, cy))), y1 = Math.min(H - 1, Math.ceil(Math.max(ay, by, cy)));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const sx = x + 0.5, sy = y + 0.5;
      const w0 = ((by - cy) * (sx - cx) + (cx - bx) * (sy - cy)) / den;
      const w1 = ((cy - ay) * (sx - cx) + (ax - cx) * (sy - cy)) / den;
      const w2 = 1 - w0 - w1;
      if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9) continue;
      put(x, y, w0, w1, w2);
    }
  }
}

export interface Raster { img: Float32Array; face: Uint8Array }

/** A model drawn with a z-buffer and the skin texture looked up from `texPos` (the scanned positions the texture is glued to). */
export function renderModel(pos: Float32Array, texPos: Float32Array, tris: ArrayLike<number>, yaw: number, pitch: number, cam: Cam, tex: (x: number, y: number) => number = skinTexture, background?: Float32Array): Raster {
  const { W, H } = cam;
  const p = projectModel(pos, yaw, pitch, cam);
  const img = background ? Float32Array.from(background) : new Float32Array(W * H).fill(BACKGROUND), face = new Uint8Array(W * H), zbuf = new Float32Array(W * H).fill(-1e9);
  for (let t = 0; t + 2 < tris.length; t += 3) {
    const i = tris[t], j = tris[t + 1], k = tris[t + 2];
    fillTriangle(p.px[i], p.py[i], p.px[j], p.py[j], p.px[k], p.py[k], W, H, (x, y, w0, w1, w2) => {
      const z = w0 * p.z[i] + w1 * p.z[j] + w2 * p.z[k];
      const o = y * W + x;
      if (z <= zbuf[o]) return;
      zbuf[o] = z; face[o] = 1;
      img[o] = tex(w0 * texPos[i * 3] + w1 * texPos[j * 3] + w2 * texPos[k * 3], w0 * texPos[i * 3 + 1] + w1 * texPos[j * 3 + 1] + w2 * texPos[k * 3 + 1]);
    });
  }
  return { img, face };
}

/** The mirror's own drawing: the source frame re-drawn through the warp's triangles (band first, then the face triangles in order). */
export function renderWarp(source: Float32Array, warp: LiveWarpFrame, cam: Cam): Float32Array {
  const { W, H } = cam;
  const out = new Float32Array(source);
  const sample = (x: number, y: number) => {
    const xi = Math.min(W - 1, Math.max(0, Math.round(x - 0.5))), yi = Math.min(H - 1, Math.max(0, Math.round(y - 0.5)));
    return source[yi * W + xi];
  };
  for (const tris of [warp.bandTris, warp.faceTris]) {
    for (let t = 0; t + 2 < tris.length; t += 3) {
      const i = tris[t], j = tris[t + 1], k = tris[t + 2];
      fillTriangle(warp.dstX[i], warp.dstY[i], warp.dstX[j], warp.dstY[j], warp.dstX[k], warp.dstY[k], W, H, (x, y, w0, w1, w2) => {
        out[y * W + x] = sample(w0 * warp.srcX[i] + w1 * warp.srcX[j] + w2 * warp.srcX[k], w0 * warp.srcY[i] + w1 * warp.srcY[j] + w2 * warp.srcY[k]);
      });
    }
  }
  return out;
}

export interface ImageError { meanAbs: number; badFraction: number; pixels: number }

/** Mean absolute difference (grey levels) and the fraction of pixels off by more than `bad`, over the union of both face footprints. */
export function compare(a: Float32Array, b: Float32Array, maskA: Uint8Array, maskB: Uint8Array, bad = 40): ImageError {
  let sum = 0, n = 0, nb = 0;
  for (let o = 0; o < a.length; o++) {
    if (!maskA[o] && !maskB[o]) continue;
    const d = Math.abs(a[o] - b[o]);
    sum += d; n++; if (d > bad) nb++;
  }
  return { meanAbs: n ? sum / n : 0, badFraction: n ? nb / n : 0, pixels: n };
}

// ---- lit surfaces (shading oracle) -------------------------------------------------------------------------------------------

import { vertexNormals } from './shading';

/** The room: ambient plus one directional light, Lambert (clamped) on the skin. Light direction in camera space (towards the light). */
export const ROOM = { ambient: 0.55, strength: 0.45, dir: [-0.4, 0.5, 0.77] as [number, number, number] };
const roomLen = Math.hypot(...ROOM.dir);
export const lambert = (nx: number, ny: number, nz: number): number =>
  ROOM.ambient + ROOM.strength * Math.max(0, (nx * ROOM.dir[0] + ny * ROOM.dir[1] + nz * ROOM.dir[2]) / roomLen);

/** Unit vertex normals of `pos`, rotated into the camera frame for a head turned by yaw / pitch (same rotation as projectModel). */
export function cameraNormals(pos: Float32Array, tris: ArrayLike<number>, yawDeg: number, pitchDeg: number): Float32Array {
  const n = vertexNormals(pos, tris, 468);
  const a = (yawDeg * Math.PI) / 180, b = (pitchDeg * Math.PI) / 180;
  const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
  const out = new Float32Array(n.length);
  for (let i = 0; i < n.length; i += 3) {
    const x0 = n[i], y0 = n[i + 1], z0 = n[i + 2];
    const x1 = ca * x0 + sa * z0, z1 = -sa * x0 + ca * z0;
    out[i] = x1; out[i + 1] = cb * y0 - sb * z1; out[i + 2] = sb * y0 + cb * z1;
  }
  return out;
}

/** Like renderModel, but the skin is lit: texture x Lambert(interpolated camera-space normal). */
export function renderLit(pos: Float32Array, texPos: Float32Array, tris: ArrayLike<number>, yaw: number, pitch: number, cam: Cam): Raster {
  const { W, H } = cam;
  const p = projectModel(pos, yaw, pitch, cam), nrm = cameraNormals(pos, tris, yaw, pitch);
  const img = new Float32Array(W * H).fill(BACKGROUND), face = new Uint8Array(W * H), zbuf = new Float32Array(W * H).fill(-1e9);
  for (let t = 0; t + 2 < tris.length; t += 3) {
    const i = tris[t], j = tris[t + 1], k = tris[t + 2];
    fillTriangle(p.px[i], p.py[i], p.px[j], p.py[j], p.px[k], p.py[k], W, H, (x, y, w0, w1, w2) => {
      const z = w0 * p.z[i] + w1 * p.z[j] + w2 * p.z[k];
      const o = y * W + x;
      if (z <= zbuf[o]) return;
      zbuf[o] = z; face[o] = 1;
      const tex = skinTexture(w0 * texPos[i * 3] + w1 * texPos[j * 3] + w2 * texPos[k * 3], w0 * texPos[i * 3 + 1] + w1 * texPos[j * 3 + 1] + w2 * texPos[k * 3 + 1]);
      const nx = w0 * nrm[i * 3] + w1 * nrm[j * 3] + w2 * nrm[k * 3], ny = w0 * nrm[i * 3 + 1] + w1 * nrm[j * 3 + 1] + w2 * nrm[k * 3 + 1], nz = w0 * nrm[i * 3 + 2] + w1 * nrm[j * 3 + 2] + w2 * nrm[k * 3 + 2];
      const l = Math.hypot(nx, ny, nz) || 1;
      img[o] = tex * lambert(nx / l, ny / l, nz / l);
    });
  }
  return { img, face };
}

/** renderWarp plus the mirror's shading: each face pixel is multiplied by the warp's per-vertex shade ratio, interpolated over the triangle. */
export function renderWarpShaded(source: Float32Array, warp: LiveWarpFrame, cam: Cam): Float32Array {
  const { W, H } = cam;
  const out = new Float32Array(source);
  const sample = (x: number, y: number) => {
    const xi = Math.min(W - 1, Math.max(0, Math.round(x - 0.5))), yi = Math.min(H - 1, Math.max(0, Math.round(y - 0.5)));
    return source[yi * W + xi];
  };
  for (const tris of [warp.bandTris, warp.faceTris]) {
    for (let t = 0; t + 2 < tris.length; t += 3) {
      const i = tris[t], j = tris[t + 1], k = tris[t + 2];
      fillTriangle(warp.dstX[i], warp.dstY[i], warp.dstX[j], warp.dstY[j], warp.dstX[k], warp.dstY[k], W, H, (x, y, w0, w1, w2) => {
        const s = w0 * warp.shade[i] + w1 * warp.shade[j] + w2 * warp.shade[k];
        out[y * W + x] = s * sample(w0 * warp.srcX[i] + w1 * warp.srcX[j] + w2 * warp.srcX[k], w0 * warp.srcY[i] + w1 * warp.srcY[j] + w2 * warp.srcY[k]);
      });
    }
  }
  return out;
}

// ---- the background rule of the mirror shader ----------------------------------------------------------------------------------

/** Square dilation of a 0/1 mask by `r` cells (the person mask is grown so the segmenter's outline never leaves a sliver of the person out). */
export function dilateMask(mask: Uint8Array, W: number, H: number, r: number): Uint8Array {
  const tmp = new Uint8Array(mask.length), out = new Uint8Array(mask.length);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let v = 0; for (let k = -r; k <= r && !v; k++) { const xx = x + k; if (xx >= 0 && xx < W && mask[y * W + xx]) v = 1; } tmp[y * W + x] = v; }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let v = 0; for (let k = -r; k <= r && !v; k++) { const yy = y + k; if (yy >= 0 && yy < H && tmp[yy * W + x]) v = 1; } out[y * W + x] = v; }
  return out;
}

/**
 * CPU twin of the shader's "background keeps still" rule: on the band triangles (face weight below 0.5), where the warp maps background onto
 * background (the person mask is 0 at the source point AND at the destination pixel) the untouched frame is shown instead, so a door frame or
 * the wall does not bend with the jaw. `person` null = rule off (the plain warp).
 */
export function renderWarpWithBackgroundFreeze(source: Float32Array, warp: LiveWarpFrame, cam: Cam, person: Uint8Array | null): Float32Array {
  const { W, H } = cam;
  const out = new Float32Array(source);
  const at = (img: Float32Array | Uint8Array, x: number, y: number) => img[Math.min(H - 1, Math.max(0, Math.floor(y))) * W + Math.min(W - 1, Math.max(0, Math.floor(x)))];
  for (const tris of [warp.bandTris, warp.faceTris]) {
    for (let t = 0; t + 2 < tris.length; t += 3) {
      const i = tris[t], j = tris[t + 1], k = tris[t + 2];
      fillTriangle(warp.dstX[i], warp.dstY[i], warp.dstX[j], warp.dstY[j], warp.dstX[k], warp.dstY[k], W, H, (x, y, w0, w1, w2) => {
        const sx = w0 * warp.srcX[i] + w1 * warp.srcX[j] + w2 * warp.srcX[k], sy = w0 * warp.srcY[i] + w1 * warp.srcY[j] + w2 * warp.srcY[k];
        let c = at(source, sx, sy);
        const face = w0 * warp.faceWeight[i] + w1 * warp.faceWeight[j] + w2 * warp.faceWeight[k];
        if (person && face < 0.5) { const keep = (1 - at(person, sx, sy)) * (1 - at(person, x + 0.5, y + 0.5)); c = c * (1 - keep) + source[y * W + x] * keep; }
        out[y * W + x] = c;
      });
    }
  }
  return out;
}

// ---- the occluder rule of the mirror shader -------------------------------------------------------------------------------------

/** The cells of `mask` (0/1) shrunk by `r` cells: a segmenter that cuts the outline too tight. */
export function erodeMask(mask: Uint8Array, W: number, H: number, r: number): Uint8Array {
  const inv = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) inv[i] = mask[i] ? 0 : 1;
  const grown = dilateMask(inv, W, H, r), out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) out[i] = grown[i] ? 0 : 1;
  return out;
}

const smoothstep = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/**
 * CPU twin of the shader's occlusion mix: inside the face triangles, where the occluder mask (hand, hair, glasses; 0/1) covers the destination
 * pixel, the untouched frame is shown instead of the warped colour (`smoothstep(0.35, 0.75, mask)` x face weight). `mask` null = rule off.
 */
export function renderWarpWithOccluder(source: Float32Array, warp: LiveWarpFrame, cam: Cam, mask: Uint8Array | null): Float32Array {
  const { W, H } = cam;
  const out = new Float32Array(source);
  for (const tris of [warp.bandTris, warp.faceTris]) {
    for (let t = 0; t + 2 < tris.length; t += 3) {
      const i = tris[t], j = tris[t + 1], k = tris[t + 2];
      fillTriangle(warp.dstX[i], warp.dstY[i], warp.dstX[j], warp.dstY[j], warp.dstX[k], warp.dstY[k], W, H, (x, y, w0, w1, w2) => {
        const sx = Math.min(W - 1, Math.max(0, Math.floor(w0 * warp.srcX[i] + w1 * warp.srcX[j] + w2 * warp.srcX[k])));
        const sy = Math.min(H - 1, Math.max(0, Math.floor(w0 * warp.srcY[i] + w1 * warp.srcY[j] + w2 * warp.srcY[k])));
        let c = source[sy * W + sx];
        const face = w0 * warp.faceWeight[i] + w1 * warp.faceWeight[j] + w2 * warp.faceWeight[k];
        if (mask && face > 0) { const occ = smoothstep(0.35, 0.75, mask[y * W + x]) * face; c = c * (1 - occ) + source[y * W + x] * occ; }
        out[y * W + x] = c;
      });
    }
  }
  return out;
}
