/**
 * Warp mesh for the photo view.
 *
 * Layers (rasterised in this order, later layers win where they overlap):
 *  - background: Delaunay triangulation (delaunator) of the fixed outer ring + image border points.
 *    It covers the whole image and never moves, so in practice it is the identity (a plain copy).
 *  - bands:      structured quad strips  oval -> ring1 -> ring2 -> ring3  along rays from the oval
 *    centroid. Ring1/ring2 carry an attenuated, loop-smoothed copy of the oval displacement and
 *    ring3 is fixed, so neck / hair / background bend gently instead of tearing at the jaw line.
 *    Building these structurally (rather than via Delaunay) guarantees the face-oval edges are
 *    shared exactly with the face triangles, so the warp is continuous across the silhouette.
 *  - face:       the 898 canonical triangles, in painter order (occluded / far triangles first).
 */
import Delaunator from 'delaunator';
import { BOUNDARY_LOOPS } from '../data/canonicalFace';

export const FACE_VERTEX_COUNT = 468;

/** Ring offsets as fractions of the mean face-oval radius, and the share of the oval displacement each ring keeps. */
export const RING_FRACTIONS = [0.15, 0.35, 0.7] as const;

export interface RingInfo {
  /** First mesh-vertex index of this ring; ring vertex j corresponds to silhouette vertex j. */
  start: number;
  /** 0..1 fraction of the (smoothed) oval displacement applied to this ring. */
  weight: number;
  /** Gaussian sigma (in loop steps) used to smooth the oval displacement along the loop. */
  sigma: number;
}

export interface WarpMesh {
  vertexCount: number;
  /** Source (photo) positions of every mesh vertex, in continuous pixel coordinates (pixel i spans [i, i+1)). */
  srcX: Float64Array;
  srcY: Float64Array;
  /** Mesh-vertex indices of the face oval, in loop order (= BOUNDARY_LOOPS.silhouette). */
  oval: number[];
  rings: RingInfo[];
  /** Vertices with index >= fixedStart never move. */
  fixedStart: number;
  faceTris: Uint32Array;
  bandTris: Uint32Array;
  backgroundTris: Uint32Array;
  /** Per face vertex 0..1 skin-blend weight (0 on the silhouette, feathered inward over a few triangle rings). */
  faceMask: Float32Array;
  centroid: [number, number];
  meanRadius: number;
}

/** Distance from (cx, cy) along unit direction (ux, uy) to the image rectangle [0,W]x[0,H]. */
function rayToRect(cx: number, cy: number, ux: number, uy: number, w: number, h: number): number {
  let t = Infinity;
  if (ux > 1e-12) t = Math.min(t, (w - cx) / ux);
  else if (ux < -1e-12) t = Math.min(t, -cx / ux);
  if (uy > 1e-12) t = Math.min(t, (h - cy) / uy);
  else if (uy < -1e-12) t = Math.min(t, -cy / uy);
  return t;
}

/**
 * Topological feather: BFS distance (in edges) from the silhouette, mapped to a soft 0..1 ramp.
 * This keeps the retouch delta from producing a visible edge at the jaw/hairline.
 */
function computeFaceMask(triangles: Uint16Array | Uint32Array, oval: readonly number[]): Float32Array {
  const adj: number[][] = Array.from({ length: FACE_VERTEX_COUNT }, () => []);
  for (let t = 0; t < triangles.length; t += 3) {
    const a = triangles[t], b = triangles[t + 1], c = triangles[t + 2];
    adj[a].push(b, c); adj[b].push(a, c); adj[c].push(a, b);
  }
  const dist = new Int32Array(FACE_VERTEX_COUNT).fill(-1);
  const queue: number[] = [];
  for (const v of oval) { dist[v] = 0; queue.push(v); }
  for (let qi = 0; qi < queue.length; qi++) {
    const v = queue[qi];
    for (const n of adj[v]) if (dist[n] < 0) { dist[n] = dist[v] + 1; queue.push(n); }
  }
  const ramp = [0, 0.45, 0.8, 1];
  const mask = new Float32Array(FACE_VERTEX_COUNT);
  for (let i = 0; i < FACE_VERTEX_COUNT; i++) {
    const d = dist[i] < 0 ? 3 : dist[i];
    mask[i] = ramp[Math.min(d, ramp.length - 1)];
  }
  return mask;
}

/**
 * Build the warp mesh.
 * @param landmarkPx 468*2 photo pixel positions of the face vertices.
 * @param faceTriangles canonical face triangles (indices < 468).
 * @param depth optional per face vertex depth toward the camera (bigger = nearer), for painter order.
 */
export interface WarpMeshOptions {
  /** Skip the (static) background Delaunay triangulation: live drawing paints the whole frame itself. */
  skipBackground?: boolean;
  /**
   * Ring offsets (fractions of the mean face radius) and the falloff of the displacement they carry.
   * Default: the photo view's three rings with a quadratic falloff. A wider set with 'smooth' (eased,
   * zero slope at the face edge) bends straight background lines less: the bend angle of a line is the
   * slope of the displacement, and the smooth falloff has half the steepest slope of the quadratic one.
   */
  ringFractions?: readonly number[];
  falloff?: 'quadratic' | 'smooth';
}

let maskCache: { tris: Uint16Array | Uint32Array; mask: Float32Array } | null = null;
/** The face mask depends only on the (fixed) face topology: compute it once per triangle array. */
function cachedFaceMask(tris: Uint16Array | Uint32Array, oval: readonly number[]): Float32Array {
  if (maskCache?.tris !== tris) maskCache = { tris, mask: computeFaceMask(tris, oval) };
  return maskCache.mask;
}

export function buildWarpMesh(
  landmarkPx: Float64Array, width: number, height: number,
  faceTriangles: Uint16Array | Uint32Array, depth?: Float64Array, opts: WarpMeshOptions = {},
): WarpMesh {
  const oval = [...BOUNDARY_LOOPS.silhouette] as number[];
  const L = oval.length;

  let cx = 0, cy = 0;
  for (const v of oval) { cx += landmarkPx[v * 2]; cy += landmarkPx[v * 2 + 1]; }
  cx /= L; cy /= L;
  let meanRadius = 0;
  for (const v of oval) meanRadius += Math.hypot(landmarkPx[v * 2] - cx, landmarkPx[v * 2 + 1] - cy);
  meanRadius = Math.max(1, meanRadius / L);

  // --- ring vertices along rays centroid -> oval vertex --------------------------------------
  const fractions = opts.ringFractions ?? RING_FRACTIONS;
  const outer = fractions[fractions.length - 1];
  const ringPts: number[] = [];
  for (let k = 0; k < fractions.length; k++) {
    for (let j = 0; j < L; j++) {
      const ox = landmarkPx[oval[j] * 2], oy = landmarkPx[oval[j] * 2 + 1];
      let ux = ox - cx, uy = oy - cy;
      const d = Math.hypot(ux, uy) || 1;
      ux /= d; uy /= d;
      // Keep the fixed outer ring inside the image (so image corners/edges never move), but never
      // squash the rings below 15% of their nominal width (face touching the frame edge).
      const room = rayToRect(cx, cy, ux, uy, width, height) - d;
      const scale = Math.min(1, Math.max(0.15, (0.95 * room) / (outer * meanRadius)));
      const off = fractions[k] * meanRadius * scale;
      ringPts.push(ox + ux * off, oy + uy * off);
    }
  }

  // --- image border points (fixed) -------------------------------------------------------------
  const border: number[] = [];
  const step = Math.max(32, Math.max(width, height) / 8);
  const nx = Math.max(1, Math.round(width / step));
  const ny = Math.max(1, Math.round(height / step));
  for (let i = 0; i <= nx; i++) { const x = (i / nx) * width; border.push(x, 0, x, height); }
  for (let i = 1; i < ny; i++) { const y = (i / ny) * height; border.push(0, y, width, y); }

  const ringStart = FACE_VERTEX_COUNT;
  const vertexCount = FACE_VERTEX_COUNT + ringPts.length / 2 + border.length / 2;
  const srcX = new Float64Array(vertexCount);
  const srcY = new Float64Array(vertexCount);
  for (let i = 0; i < FACE_VERTEX_COUNT; i++) { srcX[i] = landmarkPx[i * 2]; srcY[i] = landmarkPx[i * 2 + 1]; }
  for (let i = 0; i < ringPts.length / 2; i++) { srcX[ringStart + i] = ringPts[i * 2]; srcY[ringStart + i] = ringPts[i * 2 + 1]; }
  const borderStart = ringStart + ringPts.length / 2;
  for (let i = 0; i < border.length / 2; i++) { srcX[borderStart + i] = border[i * 2]; srcY[borderStart + i] = border[i * 2 + 1]; }

  const rings: RingInfo[] = fractions.map((f, k) => {
    const t = f / outer;
    return {
      start: ringStart + k * L,
      // To exactly 0 at the outer ring. Quadratic: 0.62, 0.25, 0 (photo view). Smooth: 1 - smoothstep.
      weight: opts.falloff === 'smooth' ? 1 - t * t * (3 - 2 * t) : (1 - t) ** 2,
      sigma: 0.75 + 1.25 * Math.min(k, 3),
    };
  });
  const fixedStart = rings[rings.length - 1].start;

  // --- band triangles ----------------------------------------------------------------------------
  const band: number[] = [];
  const loops: number[][] = [oval, ...rings.map((r) => Array.from({ length: L }, (_, j) => r.start + j))];
  for (let k = 0; k + 1 < loops.length; k++) {
    const a = loops[k], b = loops[k + 1];
    for (let j = 0; j < L; j++) {
      const n = (j + 1) % L;
      band.push(a[j], b[j], b[n], a[j], b[n], a[n]);
    }
  }

  // --- background: Delaunay of fixed outer ring + border (covers the full image, never moves) -----
  let backgroundTris = new Uint32Array(0);
  if (!opts.skipBackground) {
    const bgIdx: number[] = [];
    for (let i = fixedStart; i < vertexCount; i++) bgIdx.push(i);
    const coords = new Float64Array(bgIdx.length * 2);
    bgIdx.forEach((v, i) => { coords[i * 2] = srcX[v]; coords[i * 2 + 1] = srcY[v]; });
    const del = new Delaunator(coords);
    backgroundTris = new Uint32Array(del.triangles.length);
    for (let i = 0; i < del.triangles.length; i++) backgroundTris[i] = bgIdx[del.triangles[i]];
  }

  // --- face triangles in painter order -------------------------------------------------------------
  const triCount = faceTriangles.length / 3;
  const area = new Float64Array(triCount);
  let posArea = 0;
  for (let t = 0; t < triCount; t++) {
    const a = faceTriangles[t * 3], b = faceTriangles[t * 3 + 1], c = faceTriangles[t * 3 + 2];
    area[t] = (srcX[b] - srcX[a]) * (srcY[c] - srcY[a]) - (srcX[c] - srcX[a]) * (srcY[b] - srcY[a]);
    posArea += area[t] > 0 ? area[t] : 0;
  }
  let negArea = 0;
  for (let t = 0; t < triCount; t++) negArea += area[t] < 0 ? -area[t] : 0;
  const frontSign = posArea >= negArea ? 1 : -1;
  const order = Array.from({ length: triCount }, (_, t) => t);
  const triDepth = (t: number) => depth
    ? (depth[faceTriangles[t * 3]] + depth[faceTriangles[t * 3 + 1]] + depth[faceTriangles[t * 3 + 2]]) / 3
    : 0;
  // Back-facing (folded, i.e. occluded in the photo) first, then far-to-near.
  order.sort((s, t) => {
    const fs = area[s] * frontSign > 0 ? 1 : 0, ft = area[t] * frontSign > 0 ? 1 : 0;
    return fs !== ft ? fs - ft : triDepth(s) - triDepth(t);
  });
  const faceTris = new Uint32Array(triCount * 3);
  order.forEach((t, i) => {
    faceTris[i * 3] = faceTriangles[t * 3];
    faceTris[i * 3 + 1] = faceTriangles[t * 3 + 1];
    faceTris[i * 3 + 2] = faceTriangles[t * 3 + 2];
  });

  return {
    vertexCount, srcX, srcY, oval, rings, fixedStart,
    faceTris, bandTris: new Uint32Array(band), backgroundTris,
    faceMask: cachedFaceMask(faceTriangles, oval),
    centroid: [cx, cy], meanRadius,
  };
}

/**
 * Propagate the oval displacement to the moving rings: circular Gaussian smoothing along the loop
 * (wider for outer rings), times the ring weight. Writes into dispX/dispY for ring vertices.
 */
export function propagateRingDisplacement(mesh: WarpMesh, dispX: Float64Array, dispY: Float64Array): void {
  const L = mesh.oval.length;
  for (const ring of mesh.rings) {
    if (ring.weight <= 0) {
      for (let j = 0; j < L; j++) { dispX[ring.start + j] = 0; dispY[ring.start + j] = 0; }
      continue;
    }
    const r = Math.ceil(ring.sigma * 3);
    for (let j = 0; j < L; j++) {
      let sx = 0, sy = 0, sw = 0;
      for (let o = -r; o <= r; o++) {
        const w = Math.exp(-(o * o) / (2 * ring.sigma * ring.sigma));
        const v = mesh.oval[(((j + o) % L) + L) % L];
        sx += w * dispX[v]; sy += w * dispY[v]; sw += w;
      }
      dispX[ring.start + j] = (ring.weight * sx) / sw;
      dispY[ring.start + j] = (ring.weight * sy) / sw;
    }
  }
}
