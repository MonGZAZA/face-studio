/**
 * Live mirror ("try it on"): warps a live camera frame so the person sees their planned edits on
 * their own moving face, like a camera filter.
 *
 * Per frame: fit the scanned (unedited) model to the live landmarks (rotation + affine camera, the
 * same fit the Photo view uses), rotate the edit displacement (edited - original, model cm) into the
 * camera, add perspective gain, and move the face mesh by it. Three rings outside the face oval carry
 * a fading share of the jaw displacement and an outer fixed ring keeps the rest of the frame still,
 * so the warp has no visible edge. Pure (typed arrays), so it is unit-tested in Node; the WebGL
 * drawing is in LiveMirror.tsx.
 */
import { fitProjection, perspectiveGains, photoDistanceCm } from '../photo/projection';
import { buildWarpMesh, propagateRingDisplacement, FACE_VERTEX_COUNT } from '../photo/mesh';

export interface LiveWarpFrame {
  vertexCount: number;
  /** Source (camera) pixel positions per mesh vertex. */
  srcX: Float64Array; srcY: Float64Array;
  /** Warped pixel positions per mesh vertex. */
  dstX: Float64Array; dstY: Float64Array;
  /** Triangles to draw over the plain frame: band (rings) first, then the face back-to-front. */
  tris: Uint32Array;
  /** Fit quality (px rms) of the model to the live landmarks; large = poor tracking or someone else. */
  rmsPx: number;
  /** Largest displacement in px (0 when there is nothing to show). */
  maxShiftPx: number;
}

const N = FACE_VERTEX_COUNT;

/**
 * @param base 468*3 unedited model positions (cm) - the scanned face.
 * @param edited 468*3 edited positions (cm).
 * @param landmarks live normalised MediaPipe landmarks (>= 468*3; 478*3 with iris gives perspective).
 * @param strength 0..1 blend (0 = original face, 1 = full edit), for hold-to-compare and fades.
 */
export function computeLiveWarp(
  base: Float32Array, edited: Float32Array, landmarks: Float32Array, width: number, height: number,
  triangles: Uint16Array | Uint32Array, strength = 1,
): LiveWarpFrame {
  const lmPx = new Float64Array(N * 2);
  for (let i = 0; i < N; i++) { lmPx[i * 2] = landmarks[i * 3] * width; lmPx[i * 2 + 1] = landmarks[i * 3 + 1] * height; }
  const proj = fitProjection(base, landmarks, width, height, N);
  const R = proj.rotation, m = proj.m;
  const depth = new Float64Array(N);
  for (let i = 0; i < N; i++) depth[i] = R[6] * base[i * 3] + R[7] * base[i * 3 + 1] + R[8] * base[i * 3 + 2];
  const mesh = buildWarpMesh(lmPx, width, height, triangles, depth);
  const persp = perspectiveGains(depth, photoDistanceCm(landmarks, width, height));
  const cx = width / 2, cy = height / 2;

  const V = mesh.vertexCount;
  const dispX = new Float64Array(V), dispY = new Float64Array(V);
  const s = Math.max(0, Math.min(1, strength));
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
  const tris = new Uint32Array(mesh.bandTris.length + mesh.faceTris.length);
  tris.set(mesh.bandTris, 0);
  tris.set(mesh.faceTris, mesh.bandTris.length);
  return { vertexCount: V, srcX: mesh.srcX, srcY: mesh.srcY, dstX, dstY, tris, rmsPx: proj.rmsPx, maxShiftPx: maxShift };
}
