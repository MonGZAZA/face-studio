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

/**
 * The outline takes over from the oval only where it lies clearly beyond it: 0.15 -> 0.3 face radii (a head turned ~50 deg or more, where the
 * nose and lips form the far-side profile). Measured (note 89): a smaller ramp (0 -> 0.06) made 30-40 deg turns worse; this one leaves
 * face-on to 45 deg unchanged and cuts the error at 55 deg by 4-10%.
 */
export const PROFILE_RAMP = [0.15, 0.3] as const;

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
  /**
   * Present when built with `profile`: per oval-loop index j, where the ray from the centroid through oval vertex j leaves the image outline of
   * ALL face points (their convex hull): the hull edge (a, b, t along it) and how far that lies beyond the oval vertex (px, >= 0). On a turned
   * head the far side's oval is hidden behind the nose and lips, which form the visible outline; the rings start from that outline instead.
   */
  profile?: { a: Int32Array; b: Int32Array; t: Float64Array; beyond: Float64Array; w: Float64Array };
}

/** Convex hull (counter-clockwise in image coordinates, i.e. y down) of the first n points, as indices. Monotone chain. */
export function convexHullIdx(px: ArrayLike<number>, n: number): number[] {
  const idx = Array.from({ length: n }, (_, i) => i).sort((p, q) => px[p * 2] - px[q * 2] || px[p * 2 + 1] - px[q * 2 + 1]);
  const cross = (o: number, a: number, b: number) => (px[a * 2] - px[o * 2]) * (px[b * 2 + 1] - px[o * 2 + 1]) - (px[a * 2 + 1] - px[o * 2 + 1]) * (px[b * 2] - px[o * 2]);
  const lower: number[] = [], upper: number[] = [];
  for (const i of idx) { while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], i) <= 0) lower.pop(); lower.push(i); }
  for (let k = idx.length - 1; k >= 0; k--) { const i = idx[k]; while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], i) <= 0) upper.pop(); upper.push(i); }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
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
  /** Start the rings from the image outline of all face points where it lies beyond the oval (turned heads); see WarpMesh.profile. */
  profile?: boolean;
  /** Where the outline counts as the profile: from r0 to r1 face radii beyond the oval (eased in between). Default PROFILE_RAMP. */
  profileRamp?: readonly [number, number];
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
  let profile: WarpMesh['profile'];
  if (opts.profile) {
    const hull = convexHullIdx(landmarkPx, FACE_VERTEX_COUNT);
    profile = { a: new Int32Array(L).fill(-1), b: new Int32Array(L).fill(-1), t: new Float64Array(L), beyond: new Float64Array(L), w: new Float64Array(L) };
    const [r0, r1] = opts.profileRamp ?? PROFILE_RAMP;
    for (let j = 0; j < L; j++) {
      const ox = landmarkPx[oval[j] * 2], oy = landmarkPx[oval[j] * 2 + 1];
      const d = Math.hypot(ox - cx, oy - cy) || 1, ux = (ox - cx) / d, uy = (oy - cy) / d;
      let best = -1, bestT = 0, bestA = -1, bestB = -1;
      for (let h = 0; h < hull.length; h++) {
        const a = hull[h], b = hull[(h + 1) % hull.length];
        const ax = landmarkPx[a * 2] - cx, ay = landmarkPx[a * 2 + 1] - cy, ex = landmarkPx[b * 2] - landmarkPx[a * 2], ey = landmarkPx[b * 2 + 1] - landmarkPx[a * 2 + 1];
        const den = ux * ey - uy * ex;
        if (Math.abs(den) < 1e-12) continue;
        const s = (ax * ey - ay * ex) / den, t = (ax * uy - ay * ux) / den; // centroid + s u = a + t e
        if (s > 0 && t >= -1e-9 && t <= 1 + 1e-9 && s > best) { best = s; bestT = Math.min(1, Math.max(0, t)); bestA = a; bestB = b; }
      }
      if (bestA >= 0) { profile.a[j] = bestA; profile.b[j] = bestB; profile.t[j] = bestT; profile.beyond[j] = Math.max(0, best - d); const u = Math.min(1, Math.max(0, (profile.beyond[j] - r0 * meanRadius) / ((r1 - r0) * meanRadius))); profile.w[j] = u * u * (3 - 2 * u); }
    }
  }
  for (let k = 0; k < fractions.length; k++) {
    for (let j = 0; j < L; j++) {
      let ox = landmarkPx[oval[j] * 2], oy = landmarkPx[oval[j] * 2 + 1];
      let ux = ox - cx, uy = oy - cy;
      let d = Math.hypot(ux, uy) || 1;
      ux /= d; uy /= d;
      if (profile && profile.w[j] > 0) { d += profile.beyond[j] * profile.w[j]; ox = cx + ux * d; oy = cy + uy * d; }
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
    centroid: [cx, cy], meanRadius, profile,
  };
}

/**
 * Propagate the oval displacement to the moving rings: circular Gaussian smoothing along the loop
 * (wider for outer rings), times the ring weight. Writes into dispX/dispY for ring vertices.
 */
export function propagateRingDisplacement(mesh: WarpMesh, dispX: Float64Array, dispY: Float64Array): void {
  const L = mesh.oval.length;
  const pr = mesh.profile;
  if (pr) {
    // Where the outline lies clearly beyond the oval (PROFILE_RAMP), the rings follow the outline's own displacement
    // (interpolated along the hull edge) instead of the hidden oval vertex's.
    const srcX = new Float64Array(L), srcY = new Float64Array(L);
    for (let j = 0; j < L; j++) {
      const v = mesh.oval[j];
      let x = dispX[v], y = dispY[v];
      if (pr.a[j] >= 0 && pr.w[j] > 0) {
        const w = pr.w[j], t = pr.t[j];
        x += w * ((1 - t) * dispX[pr.a[j]] + t * dispX[pr.b[j]] - x);
        y += w * ((1 - t) * dispY[pr.a[j]] + t * dispY[pr.b[j]] - y);
      }
      srcX[j] = x; srcY[j] = y;
    }
    for (const ring of mesh.rings) {
      const r = Math.ceil(ring.sigma * 3);
      for (let j = 0; j < L; j++) {
        if (ring.weight <= 0) { dispX[ring.start + j] = 0; dispY[ring.start + j] = 0; continue; }
        let sx = 0, sy = 0, sw = 0;
        for (let o = -r; o <= r; o++) {
          const w = Math.exp(-(o * o) / (2 * ring.sigma * ring.sigma)), jj = (((j + o) % L) + L) % L;
          sx += w * srcX[jj]; sy += w * srcY[jj]; sw += w;
        }
        dispX[ring.start + j] = (ring.weight * sx) / sw;
        dispY[ring.start + j] = (ring.weight * sy) / sw;
      }
    }
    return;
  }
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
