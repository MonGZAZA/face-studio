/**
 * Live mirror ("try it on"): warps a live camera frame so the person sees their planned edits on
 * their own moving face, like a camera filter.
 *
 * Per frame (the 3D-guided warp of Tang et al., "Parametric Reshaping of Portraits in Videos", 2021,
 * but with the person's own scanned face instead of a generic model):
 *  1. Fit the scanned (unedited) face to the live landmarks using RIGID points only (bridge, forehead,
 *     eye corners, cheekbones), so smiling or talking does not throw off the head pose.
 *  2. Rotate the edit displacement (edited - original, model cm) into the camera, add perspective
 *     gain (near parts move more), and move the face mesh by it. Rings outside the face oval carry a
 *     fading share of the jaw displacement; an outer fixed ring keeps the rest of the frame still.
 *  3. Optional shading: fit the room light to the live skin brightness and return a per-vertex
 *     brightness ratio light(edited normal) / light(original normal) (see shading.ts).
 * Pure (typed arrays), unit-tested in Node; the WebGL drawing is in LiveMirror.tsx.
 */
import { fitProjection, perspectiveGains, photoDistanceCm } from '../photo/projection';
import { buildWarpMesh, propagateRingDisplacement, FACE_VERTEX_COUNT } from '../photo/mesh';
import { LM } from '../core/landmarks';
import { fitLight, mixLight, rotateNormals, shadingRatio, type Light } from './shading';

export interface LiveWarpFrame {
  vertexCount: number;
  /** Source (camera) pixel positions per mesh vertex. */
  srcX: Float64Array; srcY: Float64Array;
  /** Warped pixel positions per mesh vertex. */
  dstX: Float64Array; dstY: Float64Array;
  /** Band (ring) triangles, drawn first; they never get the occlusion mask or shading. */
  bandTris: Uint32Array;
  /** Face triangles, back to front. */
  faceTris: Uint32Array;
  /** Per mesh vertex brightness multiplier (1 = unchanged). */
  shade: Float32Array;
  /** Per mesh vertex 0..1: how much the occlusion mask applies (1 inside the face, 0 on the band). */
  faceWeight: Float32Array;
  /** Fit quality (px rms over the rigid points); large = poor tracking or someone else. */
  rmsPx: number;
  /** Largest displacement in px (0 when there is nothing to show). */
  maxShiftPx: number;
  /** The light used for shading (pass back next frame as `prevLight` for temporal smoothing). */
  light: Light | null;
}

export interface LiveWarpOptions {
  /** 0..1 blend (0 = original face, 1 = full edit), for hold-to-compare and fades. */
  strength?: number;
  /** Fit the pose to expression-stable points only (default true). */
  rigidFit?: boolean;
  /** Shading inputs: normals of the original and edited mesh (model frame, 468*3) and a brightness sampler (px -> 0..1). */
  shading?: { nBase: Float32Array; nEdit: Float32Array; sampleLum: (x: number, y: number) => number; prevLight?: Light | null };
}

const N = FACE_VERTEX_COUNT;

/** Extra rigid points (forehead band, temples, nose base) on top of LM.rigid, for a well-spread fit. */
const RIGID = [...new Set<number>([...LM.rigid, 109, 338, 67, 297, 8, 168, 193, 417, 245, 465, 6, 197])];

let skinCache: { base: Float32Array; w: Float32Array } | null = null;
/** 1 for skin vertices good for light estimation; 0 for eyes, brows, lips (different albedo). */
export function skinWeights(base: Float32Array): Float32Array {
  if (skinCache?.base === base) return skinCache.w;
  const w = new Float32Array(N).fill(1);
  const boxes = [LM.eyeLeft, LM.eyeRight, LM.browLeft, LM.browRight, LM.lipsOuter].map((loop) => {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const i of loop) { x0 = Math.min(x0, base[i * 3]); x1 = Math.max(x1, base[i * 3]); y0 = Math.min(y0, base[i * 3 + 1]); y1 = Math.max(y1, base[i * 3 + 1]); }
    return [x0 - 0.3, x1 + 0.3, y0 - 0.3, y1 + 0.3];
  });
  for (let i = 0; i < N; i++) {
    const x = base[i * 3], y = base[i * 3 + 1];
    if (boxes.some(([x0, x1, y0, y1]) => x >= x0 && x <= x1 && y >= y0 && y <= y1)) w[i] = 0;
  }
  skinCache = { base, w };
  return w;
}

export function computeLiveWarp(
  base: Float32Array, edited: Float32Array, landmarks: Float32Array, width: number, height: number,
  triangles: Uint16Array | Uint32Array, opts: LiveWarpOptions | number = {},
): LiveWarpFrame {
  const o: LiveWarpOptions = typeof opts === 'number' ? { strength: opts } : opts;
  const lmPx = new Float64Array(N * 2);
  for (let i = 0; i < N; i++) { lmPx[i * 2] = landmarks[i * 3] * width; lmPx[i * 2 + 1] = landmarks[i * 3 + 1] * height; }

  let proj;
  if (o.rigidFit !== false) {
    const k = RIGID.length;
    const b = new Float32Array(k * 3), l = new Float32Array(k * 3);
    RIGID.forEach((v, j) => { for (let c = 0; c < 3; c++) { b[j * 3 + c] = base[v * 3 + c]; l[j * 3 + c] = landmarks[v * 3 + c]; } });
    proj = fitProjection(b, l, width, height, k);
  } else proj = fitProjection(base, landmarks, width, height, N);
  const R = proj.rotation, m = proj.m;

  const depth = new Float64Array(N);
  for (let i = 0; i < N; i++) depth[i] = R[6] * base[i * 3] + R[7] * base[i * 3 + 1] + R[8] * base[i * 3 + 2];
  const mesh = buildWarpMesh(lmPx, width, height, triangles, depth);
  const persp = perspectiveGains(depth, photoDistanceCm(landmarks, width, height));
  const cx = width / 2, cy = height / 2;

  const V = mesh.vertexCount;
  const dispX = new Float64Array(V), dispY = new Float64Array(V);
  const s = Math.max(0, Math.min(1, o.strength ?? 1));
  for (let i = 0; i < N; i++) {
    const ex = (edited[i * 3] - base[i * 3]) * s, ey = (edited[i * 3 + 1] - base[i * 3 + 1]) * s, ez = (edited[i * 3 + 2] - base[i * 3 + 2]) * s;
    const g = persp.gain[i];
    const dz = (R[6] * ex + R[7] * ey + R[8] * ez) * persp.radial[i];
    dispX[i] = g * (m[0] * ex + m[1] * ey + m[2] * ez) + (lmPx[i * 2] - cx) * dz;
    dispY[i] = g * (m[3] * ex + m[4] * ey + m[5] * ez) + (lmPx[i * 2 + 1] - cy) * dz;
  }
  propagateRingDisplacement(mesh, dispX, dispY);
  const dstX = new Float64Array(V), dstY = new Float64Array(V);
  let maxShift = 0;
  for (let i = 0; i < V; i++) {
    let dx = i >= mesh.fixedStart ? 0 : dispX[i], dy = i >= mesh.fixedStart ? 0 : dispY[i];
    if (!Number.isFinite(dx) || !Number.isFinite(dy)) { dx = 0; dy = 0; }
    dstX[i] = mesh.srcX[i] + dx; dstY[i] = mesh.srcY[i] + dy;
    maxShift = Math.max(maxShift, Math.hypot(dx, dy));
  }

  const faceWeight = new Float32Array(V);
  for (let i = 0; i < N; i++) faceWeight[i] = mesh.faceMask[i];

  const shade = new Float32Array(V).fill(1);
  let light: Light | null = o.shading?.prevLight ?? null;
  if (o.shading && s > 0.001) {
    const { nBase, nEdit, sampleLum } = o.shading;
    const nb = rotateNormals(nBase, R), ne0 = rotateNormals(nEdit, R);
    // Blend edited normals by strength (hold-to-compare fades the shading too).
    const ne = new Float32Array(nb.length);
    for (let i = 0; i < ne.length; i++) ne[i] = nb[i] + (ne0[i] - nb[i]) * s;
    const lum = new Float32Array(N);
    const w = skinWeights(base);
    const wf = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      // Only vertices facing the camera, away from the edge, inside the frame.
      const facing = nb[i * 3 + 2];
      const x = lmPx[i * 2], y = lmPx[i * 2 + 1];
      const inside = x > 1 && y > 1 && x < width - 1 && y < height - 1;
      wf[i] = inside && facing > 0.2 ? w[i] * mesh.faceMask[i] : 0;
      lum[i] = wf[i] > 0 ? sampleLum(x, y) : 0;
    }
    const fit = fitLight(nb, lum, wf);
    if (fit) light = mixLight(o.shading.prevLight ?? null, fit, 0.15);
    if (light) {
      const ratio = shadingRatio(light, nb, ne, mesh.faceMask);
      for (let i = 0; i < N; i++) shade[i] = ratio[i];
    }
  }

  return {
    vertexCount: V, srcX: mesh.srcX, srcY: mesh.srcY, dstX, dstY,
    bandTris: mesh.bandTris, faceTris: mesh.faceTris, shade, faceWeight,
    rmsPx: proj.rmsPx, maxShiftPx: maxShift, light,
  };
}
