/**
 * Multi-view texture baking into the fixed canonical UV layout.
 *
 * For every view:
 *  - visibility per vertex = facing term (fused vertex normal rotated by the view's alignment) x occlusion test
 *    against a coarse z-buffer of the fused mesh in that view x the fusion's per-vertex trust (blinks etc.);
 *  - per-vertex weight w = cos^p * smooth ramp above the grazing threshold * visibility * view quality;
 *  - per texel the weight is the barycentric interpolation of its triangle's vertex weights, so the blend
 *    between views changes smoothly across the surface (no visible seams);
 *  - the colour is sampled bilinearly at the barycentric interpolation of the view's ACTUAL 2D landmark
 *    positions, i.e. a piecewise-affine warp registered exactly to what MediaPipe saw in that frame.
 * Views are exposure / white-balance matched to the accumulated result (which starts from the reference,
 * normally frontal, view) with per-channel gains measured on overlapping texels. Uncovered texels are filled
 * by push-pull inpainting so the texture has no holes.
 */
import type { RGBAImage } from '../core/image';
import { applySim, type Similarity } from './align';
import { pushPullFill } from './inpaint';
import { smoothstep } from './math';
import { faceNormal, vertexNormals } from './mesh';
import { getTexelRaster, type TexelRaster } from './raster';

export interface BakeView {
  image: RGBAImage;
  /** Normalised MediaPipe landmarks of `image` (>= 468*3). */
  landmarks: Float32Array;
  /** Maps the mesh `positions` to the raw observation frame (x*W, -y*H, -z*W) of this view. */
  sim: Similarity;
  /** Optional per-vertex trust 0..1 (from fusion). */
  vertexWeights?: Float32Array;
  /** Relative view quality 0..1 (sharpness), default 1. */
  quality?: number;
}

export interface BakeOptions {
  size?: number;
  /** Exponent p on the facing cosine. Higher = prefer the most head-on view more strongly (sharper, less blending). */
  exponent?: number;
  /** Cosine below which a surface is considered grazing and not sampled from that view. */
  minFacing?: number;
  /** Index of the exposure reference view (processed first, slightly preferred). */
  referenceIndex?: number;
  matchExposure?: boolean;
  /** Called after each view with fraction 0..1. */
  onProgress?: (fraction: number) => void;
  /** Yield to the event loop between views (keeps the UI responsive). Default true. */
  yieldBetweenViews?: boolean;
  /** Pixels of padding beyond UV triangle edges. */
  pad?: number;
}

export interface BakeResult {
  texture: RGBAImage;
  coverage: Uint8Array;
  /** Views that contributed any texel. */
  viewsUsed: number;
  /** Per-view RGB gain applied by exposure matching. */
  gains: [number, number, number][];
}

const yieldToEventLoop = (): Promise<void> => new Promise((r) => setTimeout(r, 0));

/** Bilinear sample of channel-interleaved RGBA at continuous pixel-index coordinates (centre of pixel i = i). */
function sampleBilinear(img: RGBAImage, x: number, y: number, out: Float32Array): boolean {
  const W = img.width, H = img.height;
  if (x < -0.5 || y < -0.5 || x > W - 0.5 || y > H - 0.5) return false;
  const xc = x < 0 ? 0 : x > W - 1 ? W - 1 : x;
  const yc = y < 0 ? 0 : y > H - 1 ? H - 1 : y;
  const x0 = Math.floor(xc), y0 = Math.floor(yc);
  const x1 = x0 + 1 < W ? x0 + 1 : x0, y1 = y0 + 1 < H ? y0 + 1 : y0;
  const fx = xc - x0, fy = yc - y0;
  const d = img.data;
  const i00 = (y0 * W + x0) * 4, i01 = (y0 * W + x1) * 4, i10 = (y1 * W + x0) * 4, i11 = (y1 * W + x1) * 4;
  const w00 = (1 - fx) * (1 - fy), w01 = fx * (1 - fy), w10 = (1 - fx) * fy, w11 = fx * fy;
  out[0] = d[i00] * w00 + d[i01] * w01 + d[i10] * w10 + d[i11] * w11;
  out[1] = d[i00 + 1] * w00 + d[i01 + 1] * w01 + d[i10 + 1] * w10 + d[i11 + 1] * w11;
  out[2] = d[i00 + 2] * w00 + d[i01 + 2] * w01 + d[i10 + 2] * w10 + d[i11 + 2] * w11;
  return true;
}

/**
 * Per-vertex occlusion visibility (0..1) of the mesh seen through `sim`, using a coarse max-depth buffer
 * (depth grows toward the camera in the raw frame). Soft so weights fade instead of popping.
 */
export function occlusionVisibility(
  positions: ArrayLike<number>, triangles: ArrayLike<number>, sim: Similarity, width: number, height: number,
  toleranceCm = 0.35,
): Float32Array {
  const V = positions.length / 3;
  const cell = Math.max(1, Math.round(Math.max(width, height) / 256));
  const gw = Math.ceil(width / cell) + 1, gh = Math.ceil(height / cell) + 1;
  const zbuf = new Float32Array(gw * gh).fill(-Infinity);
  const sx = new Float64Array(V), sy = new Float64Array(V), sz = new Float64Array(V);
  for (let i = 0; i < V; i++) {
    const p = applySim(sim, positions, i);
    sx[i] = p[0] / cell; sy[i] = -p[1] / cell; sz[i] = p[2];
  }
  for (let t = 0; t < triangles.length; t += 3) {
    const a = triangles[t], b = triangles[t + 1], c = triangles[t + 2];
    const ax = sx[a], ay = sy[a], bx = sx[b], by = sy[b], cx = sx[c], cy = sy[c];
    const det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if (Math.abs(det) < 1e-9) continue;
    const x0 = Math.max(0, Math.floor(Math.min(ax, bx, cx))), x1 = Math.min(gw - 1, Math.ceil(Math.max(ax, bx, cx)));
    const y0 = Math.max(0, Math.floor(Math.min(ay, by, cy))), y1 = Math.min(gh - 1, Math.ceil(Math.max(ay, by, cy)));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const l0 = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / det;
        const l1 = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / det;
        const l2 = 1 - l0 - l1;
        if (l0 < -1e-6 || l1 < -1e-6 || l2 < -1e-6) continue;
        const z = l0 * sz[a] + l1 * sz[b] + l2 * sz[c];
        const k = y * gw + x;
        if (z > zbuf[k]) zbuf[k] = z;
      }
    }
  }
  const tol = toleranceCm * sim.s;
  const vis = new Float32Array(V);
  for (let i = 0; i < V; i++) {
    const x = Math.round(sx[i]), y = Math.round(sy[i]);
    if (x < 0 || y < 0 || x >= gw || y >= gh) { vis[i] = 0; continue; }
    const z = zbuf[y * gw + x];
    vis[i] = z === -Infinity ? 1 : 1 - smoothstep(tol, 2 * tol, z - sz[i]);
  }
  return vis;
}

export async function bakeTexture(
  positions: ArrayLike<number>, uvs: ArrayLike<number>, triangles: ArrayLike<number>,
  views: BakeView[], opts: BakeOptions = {},
): Promise<BakeResult> {
  const size = opts.size ?? 1024;
  // Strongly prefer the most head-on view per region: blending several slightly misaligned frames blurs.
  const p = opts.exponent ?? 7;
  const minFacing = opts.minFacing ?? 0.15;
  const ref = Math.min(Math.max(0, opts.referenceIndex ?? 0), Math.max(0, views.length - 1));
  const matchExposure = opts.matchExposure ?? true;
  const doYield = opts.yieldBetweenViews ?? true;
  const raster: TexelRaster = getTexelRaster(uvs, triangles, size, opts.pad ?? 4);
  const E = raster.texels.length;
  const T = triangles.length / 3;
  const V = positions.length / 3;
  const normals = vertexNormals(positions, triangles, V);

  const accR = new Float32Array(E), accG = new Float32Array(E), accB = new Float32Array(E), accW = new Float32Array(E);
  const tmpR = new Float32Array(E), tmpG = new Float32Array(E), tmpB = new Float32Array(E), tmpW = new Float32Array(E);
  const rgb = new Float32Array(3);
  const gains: [number, number, number][] = views.map(() => [1, 1, 1]);
  let viewsUsed = 0;

  // Reference first, then the rest by how frontal they are (so matching always has overlap to compare with).
  const order = views.map((_, k) => k).sort((a, b) => (a === ref ? -1 : b === ref ? 1 : views[b].sim.R[8] - views[a].sim.R[8]));

  for (let step = 0; step < order.length; step++) {
    const k = order[step];
    const view = views[k];
    const { image, landmarks, sim } = view;
    const W = image.width, H = image.height;
    const R = sim.R;
    const quality = Math.max(0.05, view.quality ?? 1) * (k === ref ? 1.5 : 1);
    const occl = occlusionVisibility(positions, triangles, sim, W, H);

    // Per-vertex blending weight.
    const vw = new Float32Array(V);
    for (let i = 0; i < V; i++) {
      const c = R[6] * normals[i * 3] + R[7] * normals[i * 3 + 1] + R[8] * normals[i * 3 + 2];
      if (c <= minFacing) continue;
      const trust = view.vertexWeights ? view.vertexWeights[i] : 1;
      vw[i] = Math.pow(c, p) * smoothstep(minFacing, minFacing + 0.25, c) * occl[i] * trust * quality;
    }
    // Landmark pixel positions (pixel-index space: centre of pixel i is at i, MediaPipe x*W has centres at i+0.5).
    const lx = new Float32Array(V), ly = new Float32Array(V);
    for (let i = 0; i < V; i++) { lx[i] = landmarks[i * 3] * W - 0.5; ly[i] = landmarks[i * 3 + 1] * H - 0.5; }

    tmpW.fill(0);
    let any = false;
    for (let t = 0; t < T; t++) {
      const a = triangles[t * 3], b = triangles[t * 3 + 1], c = triangles[t * 3 + 2];
      const wa = vw[a], wb = vw[b], wc = vw[c];
      if (wa <= 0 && wb <= 0 && wc <= 0) continue;
      const fn = faceNormal(positions, triangles, t);
      if (R[6] * fn[0] + R[7] * fn[1] + R[8] * fn[2] < minFacing * 0.5) continue;
      // Front-facing triangles are CCW in a y-up frame, i.e. negative signed area in image (y-down) pixels.
      const area2 = (lx[b] - lx[a]) * (ly[c] - ly[a]) - (lx[c] - lx[a]) * (ly[b] - ly[a]);
      if (area2 >= 0) continue;
      const gx = (lx[a] + lx[b] + lx[c]) / 3, gy = (ly[a] + ly[b] + ly[c]) / 3;
      for (let e = raster.triStart[t]; e < raster.triStart[t + 1]; e++) {
        const b0 = raster.bary[e * 3], b1 = raster.bary[e * 3 + 1], b2 = raster.bary[e * 3 + 2];
        const w = b0 * wa + b1 * wb + b2 * wc;
        if (w <= 1e-5) continue;
        let x = b0 * lx[a] + b1 * lx[b] + b2 * lx[c];
        let y = b0 * ly[a] + b1 * ly[b] + b2 * ly[c];
        if (raster.kind[raster.texels[e]] === 2) {
          // Padding texels sit on a mesh edge (often the silhouette): step 1 px inside so bilinear
          // filtering does not pull in background pixels.
          const dx = gx - x, dy = gy - y, dist = Math.hypot(dx, dy);
          if (dist > 1e-6) { const f = Math.min(1, 1 / dist); x += dx * f; y += dy * f; }
        }
        if (!sampleBilinear(image, x, y, rgb)) continue;
        tmpR[e] = rgb[0]; tmpG[e] = rgb[1]; tmpB[e] = rgb[2]; tmpW[e] = w;
        any = true;
      }
    }

    if (any) {
      viewsUsed++;
      let gr = 1, gg = 1, gb = 1;
      if (matchExposure && step > 0) {
        // Per-channel gain = ratio of overlap-weighted colour sums (accumulated / this view).
        let sa0 = 0, sa1 = 0, sa2 = 0, sv0 = 0, sv1 = 0, sv2 = 0, count = 0;
        for (let e = 0; e < E; e++) {
          const wv = tmpW[e], wa = accW[e];
          if (wv <= 0 || wa <= 0) continue;
          const m = Math.min(wv, wa);
          sa0 += (m * accR[e]) / wa; sa1 += (m * accG[e]) / wa; sa2 += (m * accB[e]) / wa;
          sv0 += m * tmpR[e]; sv1 += m * tmpG[e]; sv2 += m * tmpB[e];
          count++;
        }
        if (count > 50 && sv0 > 0 && sv1 > 0 && sv2 > 0) {
          const cl = (g: number): number => (g < 0.7 ? 0.7 : g > 1.4 ? 1.4 : g);
          gr = cl(sa0 / sv0); gg = cl(sa1 / sv1); gb = cl(sa2 / sv2);
        }
      }
      gains[k] = [gr, gg, gb];
      for (let e = 0; e < E; e++) {
        const w = tmpW[e];
        if (w <= 0) continue;
        accR[e] += w * tmpR[e] * gr; accG[e] += w * tmpG[e] * gg; accB[e] += w * tmpB[e] * gb; accW[e] += w;
      }
    }
    opts.onProgress?.((step + 1) / order.length);
    if (doYield) await yieldToEventLoop();
  }

  return { ...finishTexture(raster, accR, accG, accB, accW), viewsUsed, gains };
}

/** Normalises accumulated colours, computes coverage and fills every unobserved texel by push-pull. */
function finishTexture(
  raster: TexelRaster, accR: Float32Array, accG: Float32Array, accB: Float32Array, accW: Float32Array,
): { texture: RGBAImage; coverage: Uint8Array } {
  const size = raster.size, n = size * size, E = raster.texels.length;
  // Robust normaliser: the 95th percentile of positive accumulated weight.
  const pos: number[] = [];
  for (let e = 0; e < E; e += 7) if (accW[e] > 0) pos.push(accW[e]);
  pos.sort((a, b) => a - b);
  const p95 = pos.length ? pos[Math.min(pos.length - 1, Math.floor(pos.length * 0.95))] : 1;

  const r = new Float32Array(n), g = new Float32Array(n), b = new Float32Array(n), conf = new Float32Array(n);
  const coverage = new Uint8Array(n);
  let mr = 0, mg = 0, mb = 0, mw = 0;
  for (let e = 0; e < E; e++) {
    const w = accW[e];
    if (w <= 0) continue;
    const i = raster.texels[e];
    r[i] = accR[e] / w; g[i] = accG[e] / w; b[i] = accB[e] / w;
    // Weakly observed texels (grazing angles only) are blended with the fill rather than trusted fully.
    conf[i] = Math.min(1, w / (0.1 * p95));
    coverage[i] = Math.round(255 * Math.min(1, w / p95));
    mr += r[i]; mg += g[i]; mb += b[i]; mw++;
  }
  const fallback = mw > 0 ? [mr / mw, mg / mw, mb / mw] : [200, 160, 135];
  pushPullFill([r, g, b], conf, size, size, fallback);
  const texture: RGBAImage = { width: size, height: size, data: new Uint8ClampedArray(n * 4) };
  const d = texture.data;
  for (let i = 0; i < n; i++) {
    d[i * 4] = r[i]; d[i * 4 + 1] = g[i]; d[i * 4 + 2] = b[i]; d[i * 4 + 3] = 255;
  }
  return { texture, coverage };
}
