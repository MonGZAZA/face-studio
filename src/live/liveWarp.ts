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
import { depthToNdc } from './liveHybrid';
import { assumedFocalPx, fitProjection, perspectiveGains, photoDistanceCm } from '../photo/projection';
import { buildWarpMesh, propagateRingDisplacement, FACE_VERTEX_COUNT } from '../photo/mesh';
import { LM } from '../core/landmarks';
import { poseFromRotation } from '../reconstruct/fusion';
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
  /** Per mesh vertex displacement in px (the shader sharpens where the image was resampled). */
  shift: Float32Array;
  /** Per mesh vertex 0..1: skin that live smoothing may touch (0 on eyes, brows, lips and outside the face). */
  skin: Float32Array;
  /** Face width in the image, px (sets the live skin filter radius). */
  faceWidthPx: number;
  /** Head pose from the rigid-point fit (degrees; yaw > 0 = the face's forward points to the image's right). */
  pose: { yawDeg: number; pitchDeg: number; rollDeg: number };
  /** Scale of the fit: image px per cm of face (turns pixel measurements into centimetres). */
  pxPerCm: number;
  /** Fit quality (px rms over the rigid points); large = poor tracking or someone else. */
  rmsPx: number;
  /** rmsPx as a fraction of the face width in the image: 0 = perfect fit. */
  fitError: number;
  /** Largest displacement in px (0 when there is nothing to show). */
  maxShiftPx: number;
  /** The light used for shading (pass back next frame as `prevLight` for temporal smoothing). */
  light: Light | null;
  /** Per mesh vertex NDC z for the GPU depth test (edited surface depth for the face, far for the band and background). */
  depth: Float32Array;
  /** Hybrid 3D, filled in by the caller (liveHybrid.ts): scan-texture blend 0..1 and its brightness gain per vertex. */
  fill?: Float32Array; gain?: Float32Array;
}

export interface LiveWarpOptions {
  /** 0..1 blend (0 = original face, 1 = full edit), for hold-to-compare and fades. */
  strength?: number;
  /** Use the pinhole displacement model (default on; off = the earlier affine scale with perspective gains, for comparison). */
  projective?: boolean;
  /** Fit the pose to expression-stable points only (default true). */
  rigidFit?: boolean;
  /** Shading inputs: normals of the original and edited mesh (model frame, 468*3) and a brightness sampler (px -> 0..1). */
  shading?: { nBase: Float32Array; nEdit: Float32Array; sampleLum: (x: number, y: number) => number; prevLight?: Light | null };
}

const N = FACE_VERTEX_COUNT;

/**
 * How much of the modelled light change to apply. The light model (ambient + one direction, fitted to the frame) predicts the change in
 * brightness when the shape changes; a real face is lit more softly than that (room light from many directions, light scattering under
 * the skin), so the full prediction overshoots. Against the true edited render of a physically lit head (studio renderer, room-style
 * environment light; docs/mirror-oracle.js) the error is lowest at 0.5-0.6 in all 15 cases (5 looks x 3 head angles): total 3.78 at 1.0
 * -> 3.14 at 0.55 (-17%), no shading 3.98 (note 83). The earlier CPU oracle put the optimum at 1-1.5, but its own light WAS this model.
 */
export const SHADE_GAIN = 0.55;

/** Four rings out to ~1.05 face radii, eased: gentle background (see WarpMeshOptions.ringFractions). */
export const LIVE_RINGS = [0.12, 0.3, 0.6, 1.05] as const;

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

/**
 * How much of the edit to show given the tracking fit: full when the live landmarks agree with the
 * scanned face, fading to nothing when they do not (lost tracking, a different face, extreme angle),
 * so the filter never wobbles on bad data. fitError = rmsPx / face width.
 */
export function trackingQuality(fitError: number): number {
  const t = Math.min(1, Math.max(0, (fitError - 0.045) / 0.05));
  return 1 - t * t * (3 - 2 * t);
}

/**
 * Untangle: where an edit would fold a visible triangle over itself (steep triangles at the side of a
 * turned head: nostril flank, temple), shrink the displacement of just that triangle's vertices until it
 * no longer flips. Front-facing means the triangle has the orientation most of the face has in the
 * camera view; back-facing ones are hidden anyway. Returns the number of triangles that needed it.
 */
export function untangle(
  srcX: Float64Array, srcY: Float64Array, dstX: Float64Array, dstY: Float64Array,
  tris: ArrayLike<number>, fixedStart: number, maxIter = 12, keepInverted = false,
): number {
  const area = (X: Float64Array, Y: Float64Array, a: number, b: number, c: number) => (X[b] - X[a]) * (Y[c] - Y[a]) - (X[c] - X[a]) * (Y[b] - Y[a]);
  let pos = 0, neg = 0;
  for (let t = 0; t + 2 < tris.length; t += 3) { const s = area(srcX, srcY, tris[t], tris[t + 1], tris[t + 2]); if (s > 0) pos += s; else neg -= s; }
  const front = pos >= neg ? 1 : -1;
  let fixed = 0;
  for (let it = 0; it < maxIter; it++) {
    let any = false;
    for (let t = 0; t + 2 < tris.length; t += 3) {
      const a = tris[t], b = tris[t + 1], c = tris[t + 2];
      const s0 = area(srcX, srcY, a, b, c) * front;
      if (s0 < 3) continue; // hidden, edge-on or degenerate in the camera view
      const s1 = area(dstX, dstY, a, b, c) * front;
      if (s1 > 0.12 * s0) continue; // still clearly the right way round
      if (keepInverted && s1 <= 0) continue; // turned inside out: the caller hides it (cullInverted) instead of shrinking the edit
      any = true;
      if (it === 0) fixed++;
      for (const v of [a, b, c]) {
        if (v >= fixedStart) continue;
        dstX[v] = srcX[v] + (dstX[v] - srcX[v]) * 0.6;
        dstY[v] = srcY[v] + (dstY[v] - srcY[v]) * 0.6;
      }
    }
    if (!any) break;
  }
  return fixed;
}

/**
 * Triangles of the visible surface that the edit turned inside out (a steep triangle at the jaw or cheek corner of a frontal face: the
 * jaw edit slides its outer vertices past its inner one) would be drawn mirrored over their neighbours. The true surface hides such a
 * triangle behind the silhouette, and the neighbours already cover its footprint, so it is dropped (made degenerate) rather than
 * shrinking the whole edit at that corner. Returns the same array when nothing is inverted.
 */
export function cullInverted(
  srcX: Float64Array, srcY: Float64Array, dstX: Float64Array, dstY: Float64Array, tris: Uint32Array,
): Uint32Array {
  const area = (X: Float64Array, Y: Float64Array, a: number, b: number, c: number) => (X[b] - X[a]) * (Y[c] - Y[a]) - (X[c] - X[a]) * (Y[b] - Y[a]);
  let pos = 0, neg = 0;
  for (let t = 0; t + 2 < tris.length; t += 3) { const s = area(srcX, srcY, tris[t], tris[t + 1], tris[t + 2]); if (s > 0) pos += s; else neg -= s; }
  const front = pos >= neg ? 1 : -1;
  let out: Uint32Array | null = null;
  for (let t = 0; t + 2 < tris.length; t += 3) {
    const a = tris[t], b = tris[t + 1], c = tris[t + 2];
    if (area(srcX, srcY, a, b, c) * front < 3) continue;
    if (area(dstX, dstY, a, b, c) * front > 0) continue;
    out ??= Uint32Array.from(tris);
    out[t + 1] = a; out[t + 2] = a;
  }
  return out ?? tris;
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
    // Trimmed refit: a few of the 'rigid' points still move with the expression (a raised or frowning brow, a squint, a smile pulling the
    // cheek), and a plain least-squares fit lets them tilt the pose. Drop the points that disagree most and fit again.
    const res = new Float64Array(k);
    for (let j = 0; j < k; j++) {
      const x = b[j * 3], y = b[j * 3 + 1], z = b[j * 3 + 2];
      res[j] = Math.hypot(proj.m[0] * x + proj.m[1] * y + proj.m[2] * z + proj.t[0] - l[j * 3] * width, proj.m[3] * x + proj.m[4] * y + proj.m[5] * z + proj.t[1] - l[j * 3 + 1] * height);
    }
    const sorted = Array.from(res).sort((a, c) => a - c);
    const limit = Math.max(2.5 * sorted[k >> 1], 0.004 * width);
    const keep: number[] = [];
    for (let j = 0; j < k; j++) if (res[j] <= limit) keep.push(j);
    if (keep.length < k && keep.length >= 14) {
      const b2 = new Float32Array(keep.length * 3), l2 = new Float32Array(keep.length * 3);
      keep.forEach((j, n2) => { for (let c = 0; c < 3; c++) { b2[n2 * 3 + c] = b[j * 3 + c]; l2[n2 * 3 + c] = l[j * 3 + c]; } });
      proj = fitProjection(b2, l2, width, height, keep.length);
    }
  } else proj = fitProjection(base, landmarks, width, height, N);
  const R = proj.rotation, m = proj.m;
  // Face width in the image as if seen from the front: the fit's scale (px per cm) times the scanned face's real width.
  // A turned head looks narrower, but it is not smaller: size must not depend on the turn.
  const modelWidthCm = Math.hypot(
    base[LM.cheekboneRight * 3] - base[LM.cheekboneLeft * 3], base[LM.cheekboneRight * 3 + 1] - base[LM.cheekboneLeft * 3 + 1],
    base[LM.cheekboneRight * 3 + 2] - base[LM.cheekboneLeft * 3 + 2]);
  const faceW = Math.max(20, Math.hypot(m[3], m[4], m[5]) * modelWidthCm);

  const depth = new Float64Array(N);
  for (let i = 0; i < N; i++) depth[i] = R[6] * base[i * 3] + R[7] * base[i * 3 + 1] + R[8] * base[i * 3 + 2];
  const mesh = buildWarpMesh(lmPx, width, height, triangles, depth, { skipBackground: true, ringFractions: LIVE_RINGS, falloff: 'smooth', profile: true });
  const distCm = photoDistanceCm(landmarks, width, height);
  const persp = perspectiveGains(depth, distCm);
  const cx = width / 2, cy = height / 2;

  const V = mesh.vertexCount;
  const dispX = new Float64Array(V), dispY = new Float64Array(V);
  const s = Math.max(0, Math.min(1, o.strength ?? 1));
  // Projective displacement (pinhole): a vertex at camera distance Z_i that moves by e (camera frame: x right, y up, z toward the camera) moves in the
  // image by [f ex + (u - cx) ez] / (Z_i - ez) (and the same for y, flipped). f / Z_i comes straight from the measured iris size, so it does not depend on
  // the assumed field of view; Z_i is the iris distance corrected by the vertex depth relative to the eye plane. This replaced the affine fit's scale
  // times a perspective gain, which understated every edit by ~12% face-on (note 75). Without iris landmarks the affine path below is kept.
  // The iris-derived scale is only trusted while it agrees with the pose fit's (a blink or a hand can collapse the iris points, which would shrink every
  // displacement for a few frames): at the fit points' mean depth the two must agree within 10%, otherwise the affine path below is used.
  const f0 = assumedFocalPx(height);
  const zEye = (depth[33] + depth[133] + depth[362] + depth[263]) / 4;
  let irisTrusted = false;
  if (distCm !== null && o.projective !== false) {
    let zFit = 0; for (const v of RIGID) zFit += depth[v]; zFit /= RIGID.length;
    const magIris = f0 / Math.max(1, distCm - (zFit - zEye)), magFit = Math.hypot(m[3], m[4], m[5]);
    irisTrusted = magFit > 0 && Math.abs(magIris / magFit - 1) <= 0.1;
  }
  if (irisTrusted && distCm !== null) {
    for (let i = 0; i < N; i++) {
      const ex = (edited[i * 3] - base[i * 3]) * s, ey = (edited[i * 3 + 1] - base[i * 3 + 1]) * s, ez = (edited[i * 3 + 2] - base[i * 3 + 2]) * s;
      const xc = R[0] * ex + R[1] * ey + R[2] * ez, yc = R[3] * ex + R[4] * ey + R[5] * ez, zc = R[6] * ex + R[7] * ey + R[8] * ez;
      const Zi = Math.min(2 * distCm, Math.max(0.5 * distCm, distCm - (depth[i] - zEye)));
      const den = Math.max(0.25 * Zi, Zi - zc);
      dispX[i] = (f0 * xc + (lmPx[i * 2] - cx) * zc) / den;
      dispY[i] = (-f0 * yc + (lmPx[i * 2 + 1] - cy) * zc) / den;
    }
  } else {
    for (let i = 0; i < N; i++) {
      const ex = (edited[i * 3] - base[i * 3]) * s, ey = (edited[i * 3 + 1] - base[i * 3 + 1]) * s, ez = (edited[i * 3 + 2] - base[i * 3 + 2]) * s;
      const g = persp.gain[i];
      const dz = (R[6] * ex + R[7] * ey + R[8] * ez) * persp.radial[i];
      dispX[i] = g * (m[0] * ex + m[1] * ey + m[2] * ez) + (lmPx[i * 2] - cx) * dz;
      dispY[i] = g * (m[3] * ex + m[4] * ey + m[5] * ez) + (lmPx[i * 2 + 1] - cy) * dz;
    }
  }
  propagateRingDisplacement(mesh, dispX, dispY);
  const dstX = new Float64Array(V), dstY = new Float64Array(V);
  for (let i = 0; i < V; i++) {
    let dx = i >= mesh.fixedStart ? 0 : dispX[i], dy = i >= mesh.fixedStart ? 0 : dispY[i];
    if (!Number.isFinite(dx) || !Number.isFinite(dy)) { dx = 0; dy = 0; }
    dstX[i] = mesh.srcX[i] + dx; dstY[i] = mesh.srcY[i] + dy;
  }
  // Never let the warp fold a visible triangle over itself (the face first, then the ring band).
  untangle(mesh.srcX, mesh.srcY, dstX, dstY, mesh.faceTris, mesh.fixedStart, 12, true);
  untangle(mesh.srcX, mesh.srcY, dstX, dstY, mesh.bandTris, mesh.fixedStart);
  untangle(mesh.srcX, mesh.srcY, dstX, dstY, mesh.faceTris, mesh.fixedStart, 12, true);
  const faceTris = cullInverted(mesh.srcX, mesh.srcY, dstX, dstY, mesh.faceTris);
  const shift = new Float32Array(V);
  let maxShift = 0;
  for (let i = 0; i < V; i++) {
    shift[i] = Math.hypot(dstX[i] - mesh.srcX[i], dstY[i] - mesh.srcY[i]);
    maxShift = Math.max(maxShift, shift[i]);
  }

  const faceWeight = new Float32Array(V);
  for (let i = 0; i < N; i++) faceWeight[i] = mesh.faceMask[i];
  const skin = new Float32Array(V);
  const sw = skinWeights(base);
  for (let i = 0; i < N; i++) skin[i] = sw[i] * mesh.faceMask[i];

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
      for (let i = 0; i < N; i++) shade[i] = 1 + (ratio[i] - 1) * SHADE_GAIN;
    }
  }

  // Depth of the EDITED surface (camera space) for the depth test: a nose raised by the edit really is nearer the camera.
  const editDepth = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const x = base[i * 3] + (edited[i * 3] - base[i * 3]) * s, y = base[i * 3 + 1] + (edited[i * 3 + 1] - base[i * 3 + 1]) * s, z = base[i * 3 + 2] + (edited[i * 3 + 2] - base[i * 3 + 2]) * s;
    editDepth[i] = R[6] * x + R[7] * y + R[8] * z;
  }
  const depthNdc = depthToNdc(editDepth, N, V);

  return {
    vertexCount: V, srcX: mesh.srcX, srcY: mesh.srcY, dstX, dstY, depth: depthNdc,
    bandTris: mesh.bandTris, faceTris, shade, faceWeight, shift, skin, faceWidthPx: faceW,
    pose: poseFromRotation(Array.from(R) as never), pxPerCm: Math.hypot(m[3], m[4], m[5]),
    rmsPx: proj.rmsPx, fitError: proj.rmsPx / faceW, maxShiftPx: maxShift, light,
  };
}
