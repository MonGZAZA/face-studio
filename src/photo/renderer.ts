/**
 * Photo view renderer: the user's frontal photo, liquified to the edited mesh, with the skin
 * retouch delta (retouched texture - original texture) blended over the face.
 *
 * Pure data (RGBAImage / typed arrays) so it runs and is tested in Node.
 */
import type { FaceModel, PhotoRenderer } from '../core/types';
import type { RGBAImage } from '../core/image';
import { cloneImage } from '../core/image';
import { fitProjection, perspectiveGains, photoDistanceCm, type PhotoProjection } from './projection';
import { buildWarpMesh, propagateRingDisplacement, FACE_VERTEX_COUNT, type WarpMesh } from './mesh';
import { copyTriangle, rasterTriangle, TRI_PARAMS, type SkinDelta } from './raster';

/**
 * Displacements below this (px) count as "not moved": such a vertex is drawn at its source
 * position. 0.02 px is far below what bilinear resampling can show, but it lets the large, almost
 * still parts of a smooth edit field take the identity fast path (a row copy, no resampling).
 */
const MOVE_EPS_PX = 0.02;
/** Retouch-change tiles (texels per side) used to find which face triangles need the skin blend. */
const TILE = 16;

export interface PhotoRenderStats {
  trianglesRastered: number;
  pixelsWritten: number;
  skinApplied: boolean;
  ms: number;
}

export interface DetailedPhotoRenderer extends PhotoRenderer {
  readonly projection: PhotoProjection;
  readonly mesh: WarpMesh;
  /** 468*2 photo pixel positions of the unedited face vertices. */
  readonly landmarkPx: Float64Array;
  /** Statistics of the most recent render() call. */
  readonly lastStats: PhotoRenderStats;
  /** Photo-space pixel position of each face vertex for the given edited positions (468*2). */
  projectEdited(positions: Float32Array, out?: Float64Array): Float64Array;
  /**
   * Same as render(), but `full: true` rasterises every triangle of every layer (background, bands,
   * face) without first copying the photo into `out`. Slower; used to verify mesh coverage.
   */
  render(positions: Float32Array, texture: RGBAImage, out: RGBAImage, opts?: { full?: boolean }): void;
}

const now = (): number => (globalThis.performance ? globalThis.performance.now() : Date.now());

export function createPhotoRenderer(model: FaceModel): DetailedPhotoRenderer | null {
  const frontal = model.frontal;
  if (!frontal) return null;
  const photo = frontal.image;
  const W = photo.width, H = photo.height;
  const N = FACE_VERTEX_COUNT;
  if (W < 2 || H < 2 || frontal.landmarks.length < N * 3 || model.positions.length < N * 3) return null;

  const base = new Float32Array(model.positions.subarray(0, N * 3));
  const originalTexture = cloneImage(model.texture);
  const tw = originalTexture.width, th = originalTexture.height;

  const landmarkPx = new Float64Array(N * 2);
  for (let i = 0; i < N; i++) {
    landmarkPx[i * 2] = frontal.landmarks[i * 3] * W;
    landmarkPx[i * 2 + 1] = frontal.landmarks[i * 3 + 1] * H;
  }

  const projection = fitProjection(base, frontal.landmarks, W, H, N);
  const R = projection.rotation;
  const depth = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    depth[i] = R[6] * base[i * 3] + R[7] * base[i * 3 + 1] + R[8] * base[i * 3 + 2];
  }
  const mesh = buildWarpMesh(landmarkPx, W, H, model.triangles, depth);
  // Perspective: edit displacements are magnified by the vertex's own depth (nose tip more than the
  // cheek edge), as in the real photo, so photo-view edits match the 3D view (see perspectiveGains).
  const persp = perspectiveGains(depth, photoDistanceCm(frontal.landmarks, W, H));
  const cx = W / 2, cy = H / 2;

  /** Photo-pixel displacement of face vertex i for a model-space displacement (ex, ey, ez). */
  function displacePx(i: number, ex: number, ey: number, ez: number, out: Float64Array, o: number): void {
    const m = projection.m, g = persp.gain[i];
    const dz = (R[6] * ex + R[7] * ey + R[8] * ez) * persp.radial[i];
    out[o] = g * (m[0] * ex + m[1] * ey + m[2] * ez) + (landmarkPx[i * 2] - cx) * dz;
    out[o + 1] = g * (m[3] * ex + m[4] * ey + m[5] * ez) + (landmarkPx[i * 2 + 1] - cy) * dz;
  }
  const dTmp = new Float64Array(2);
  const V = mesh.vertexCount;

  // Per face vertex texel coordinates (index space: texel centres at integers). Row 0 = v 1.
  const texX = new Float64Array(N), texY = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    texX[i] = model.uvs[i * 2] * tw - 0.5;
    texY[i] = (1 - model.uvs[i * 2 + 1]) * th - 0.5;
  }

  // Static per-face-triangle texture tile ranges (UV bbox, +1 texel for the bilinear footprint).
  const tilesX = Math.ceil(tw / TILE), tilesY = Math.ceil(th / TILE);
  const faceTriCount = mesh.faceTris.length / 3;
  const triTiles = new Int32Array(faceTriCount * 4);
  for (let t = 0; t < faceTriCount; t++) {
    const a = mesh.faceTris[t * 3], b = mesh.faceTris[t * 3 + 1], c = mesh.faceTris[t * 3 + 2];
    const clampT = (v: number, n: number) => Math.min(n - 1, Math.max(0, v));
    triTiles[t * 4] = clampT(Math.floor((Math.min(texX[a], texX[b], texX[c]) - 1) / TILE), tilesX);
    triTiles[t * 4 + 1] = clampT(Math.floor((Math.min(texY[a], texY[b], texY[c]) - 1) / TILE), tilesY);
    triTiles[t * 4 + 2] = clampT(Math.floor((Math.max(texX[a], texX[b], texX[c]) + 2) / TILE), tilesX);
    triTiles[t * 4 + 3] = clampT(Math.floor((Math.max(texY[a], texY[b], texY[c]) + 2) / TILE), tilesY);
  }

  // Reusable buffers.
  const dispX = new Float64Array(V), dispY = new Float64Array(V);
  const dstX = new Float64Array(V), dstY = new Float64Array(V);
  const moved = new Uint8Array(V);
  const params = new Float64Array(TRI_PARAMS);
  const tileDirty = new Uint8Array(tilesX * tilesY);
  let deltaBuf: Int16Array | null = null;
  // The last skin delta, keyed by texture identity (+ its data buffer): while a SHAPE slider is
  // dragged the retouched texture does not change, so the 1024^2 diff is not recomputed per frame.
  // Textures are treated as immutable (every skin render returns a new image).
  let deltaKey: { tex: RGBAImage; data: Uint8ClampedArray } | null = null;
  let deltaResult: SkinDelta | null = null;
  let prevKey: { tex: RGBAImage; data: Uint8ClampedArray } | null = null;
  let prevResult: SkinDelta | null = null;
  const src32 = new Uint32Array(photo.data.buffer, photo.data.byteOffset, W * H);
  let lastStats: PhotoRenderStats = { trianglesRastered: 0, pixelsWritten: 0, skinApplied: false, ms: 0 };

  function projectEdited(positions: Float32Array, out = new Float64Array(N * 2)): Float64Array {
    for (let i = 0; i < N; i++) {
      displacePx(i, positions[i * 3] - base[i * 3], positions[i * 3 + 1] - base[i * 3 + 1], positions[i * 3 + 2] - base[i * 3 + 2], dTmp, 0);
      out[i * 2] = landmarkPx[i * 2] + dTmp[0];
      out[i * 2 + 1] = landmarkPx[i * 2 + 1] + dTmp[1];
    }
    return out;
  }

  /** delta = texture - original into deltaBuf; marks changed tiles. Returns null when nothing changed. */
  function computeSkinDelta(texture: RGBAImage): SkinDelta | null {
    if (texture === originalTexture || texture.width !== tw || texture.height !== th) return null;
    if (deltaKey && deltaKey.tex === texture && deltaKey.data === texture.data) return deltaResult;
    // Holding "compare" alternates two textures: a second cache slot keeps the toggle from redoing the full diff.
    if (prevKey && prevKey.tex === texture && prevKey.data === texture.data) {
      [deltaKey, prevKey] = [prevKey, deltaKey]; [deltaResult, prevResult] = [prevResult, deltaResult];
      return deltaResult;
    }
    prevKey = deltaKey; prevResult = deltaResult;
    // diffSkin overwrites the shared buffer, so the older slot's result is only reusable if it was null (nothing changed).
    if (prevResult) { prevKey = null; prevResult = null; }
    deltaResult = diffSkin(texture);
    deltaKey = { tex: texture, data: texture.data };
    return deltaResult;
  }

  function diffSkin(texture: RGBAImage): SkinDelta | null {
    const a = texture.data, b = originalTexture.data;
    if (!deltaBuf) deltaBuf = new Int16Array(tw * th * 3);
    const d = deltaBuf;
    tileDirty.fill(0);
    let any = false;
    for (let y = 0; y < th; y++) {
      const tileRow = (y / TILE | 0) * tilesX;
      let i = y * tw * 4, j = y * tw * 3;
      for (let x = 0; x < tw; x++, i += 4, j += 3) {
        const dr = a[i] - b[i], dg = a[i + 1] - b[i + 1], db = a[i + 2] - b[i + 2];
        d[j] = dr; d[j + 1] = dg; d[j + 2] = db;
        if (dr !== 0 || dg !== 0 || db !== 0) { tileDirty[tileRow + (x / TILE | 0)] = 1; any = true; }
      }
    }
    return any ? { delta: d, width: tw, height: th } : null;
  }

  function triSkinDirty(t: number): boolean {
    const x0 = triTiles[t * 4], y0 = triTiles[t * 4 + 1], x1 = triTiles[t * 4 + 2], y1 = triTiles[t * 4 + 3];
    for (let ty = y0; ty <= y1; ty++) for (let tx = x0; tx <= x1; tx++) if (tileDirty[ty * tilesX + tx]) return true;
    return false;
  }

  function loadGeometry(tris: Uint32Array, t: number): void {
    const a = tris[t * 3], b = tris[t * 3 + 1], c = tris[t * 3 + 2];
    params[0] = dstX[a]; params[1] = dstY[a]; params[2] = dstX[b]; params[3] = dstY[b]; params[4] = dstX[c]; params[5] = dstY[c];
    params[6] = mesh.srcX[a]; params[7] = mesh.srcY[a]; params[8] = mesh.srcX[b]; params[9] = mesh.srcY[b]; params[10] = mesh.srcX[c]; params[11] = mesh.srcY[c];
  }

  function loadSkin(t: number): void {
    const a = mesh.faceTris[t * 3], b = mesh.faceTris[t * 3 + 1], c = mesh.faceTris[t * 3 + 2];
    params[12] = texX[a]; params[13] = texY[a]; params[14] = texX[b]; params[15] = texY[b]; params[16] = texX[c]; params[17] = texY[c];
    params[18] = mesh.faceMask[a]; params[19] = mesh.faceMask[b]; params[20] = mesh.faceMask[c];
  }

  function render(positions: Float32Array, texture: RGBAImage, out: RGBAImage, opts?: { full?: boolean }): void {
    const t0 = now();
    if (out.width !== W || out.height !== H || out.data.length !== W * H * 4) {
      throw new Error(`PhotoRenderer: out must be ${W}x${H}, got ${out.width}x${out.height}`);
    }
    if (positions.length < N * 3) throw new Error('PhotoRenderer: positions must have 468*3 values');
    const full = opts?.full === true;

    // 1. Vertex displacements: face vertices via the projection, rings by propagation, rest fixed.
    for (let i = 0; i < N; i++) {
      displacePx(i, positions[i * 3] - base[i * 3], positions[i * 3 + 1] - base[i * 3 + 1], positions[i * 3 + 2] - base[i * 3 + 2], dTmp, 0);
      dispX[i] = dTmp[0];
      dispY[i] = dTmp[1];
    }
    propagateRingDisplacement(mesh, dispX, dispY);
    for (let i = mesh.fixedStart; i < V; i++) { dispX[i] = 0; dispY[i] = 0; }
    for (let i = 0; i < V; i++) {
      // Non-finite input (NaN from a broken edit) degrades to "unmoved" rather than corrupting the photo.
      if (!Number.isFinite(dispX[i]) || !Number.isFinite(dispY[i])) { dispX[i] = 0; dispY[i] = 0; }
      moved[i] = Math.abs(dispX[i]) + Math.abs(dispY[i]) > MOVE_EPS_PX ? 1 : 0;
      if (!moved[i]) { dispX[i] = 0; dispY[i] = 0; }
      dstX[i] = mesh.srcX[i] + dispX[i];
      dstY[i] = mesh.srcY[i] + dispY[i];
    }

    // 2. Retouch delta.
    const skin = computeSkinDelta(texture);

    // 3. Start from the original photo: every pixel written, unchanged regions exact. (The full
    //    path deliberately skips this so tests can prove the mesh alone covers every pixel.)
    if (!full) out.data.set(photo.data);
    const src = photo.data, dst = out.data;
    const dst32v = new Uint32Array(dst.buffer, dst.byteOffset, W * H);
    let tris = 0, pixels = 0;

    if (full) {
      for (let t = 0; t < mesh.backgroundTris.length / 3; t++) {
        loadGeometry(mesh.backgroundTris, t);
        pixels += rasterTriangle(src, dst, W, H, params, null); tris++;
      }
      for (let t = 0; t < mesh.bandTris.length / 3; t++) {
        loadGeometry(mesh.bandTris, t);
        pixels += rasterTriangle(src, dst, W, H, params, null); tris++;
      }
      for (let t = 0; t < faceTriCount; t++) {
        loadGeometry(mesh.faceTris, t);
        const s = skin && triSkinDirty(t) ? skin : null;
        if (s) loadSkin(t);
        pixels += rasterTriangle(src, dst, W, H, params, s); tris++;
      }
      lastStats = { trianglesRastered: tris, pixelsWritten: pixels, skinApplied: skin !== null, ms: now() - t0 };
      return;
    }

    // 4. Incremental path: dirty rectangle = union of (source U destination) bboxes of every
    //    triangle that moved or needs the skin blend. Moved band triangles are drawn, then every
    //    face triangle touching the rectangle is redrawn in painter order, so overlaps (folds near
    //    the nose / silhouette) resolve exactly as in a full render.
    let rx0 = Infinity, ry0 = Infinity, rx1 = -Infinity, ry1 = -Infinity;
    const grow = (v: number) => {
      const xa = mesh.srcX[v], ya = mesh.srcY[v], xb = dstX[v], yb = dstY[v];
      if (xa < rx0) rx0 = xa; if (xb < rx0) rx0 = xb; if (xa > rx1) rx1 = xa; if (xb > rx1) rx1 = xb;
      if (ya < ry0) ry0 = ya; if (yb < ry0) ry0 = yb; if (ya > ry1) ry1 = ya; if (yb > ry1) ry1 = yb;
    };
    const bandTris = mesh.bandTris;
    const bandMoved: number[] = [];
    for (let t = 0; t < bandTris.length / 3; t++) {
      const a = bandTris[t * 3], b = bandTris[t * 3 + 1], c = bandTris[t * 3 + 2];
      if (moved[a] | moved[b] | moved[c]) { bandMoved.push(t); grow(a); grow(b); grow(c); }
    }
    const faceTris = mesh.faceTris;
    const skinTri = new Uint8Array(faceTriCount);
    for (let t = 0; t < faceTriCount; t++) {
      const a = faceTris[t * 3], b = faceTris[t * 3 + 1], c = faceTris[t * 3 + 2];
      const sd = skin !== null && triSkinDirty(t);
      skinTri[t] = sd ? 1 : 0;
      if (sd || (moved[a] | moved[b] | moved[c])) { grow(a); grow(b); grow(c); }
    }
    if (rx0 > rx1) {
      lastStats = { trianglesRastered: 0, pixelsWritten: 0, skinApplied: false, ms: now() - t0 };
      return;
    }
    rx0 -= 1; ry0 -= 1; rx1 += 1; ry1 += 1;

    for (const t of bandMoved) {
      loadGeometry(bandTris, t);
      pixels += rasterTriangle(src, dst, W, H, params, null); tris++;
    }
    for (let t = 0; t < faceTriCount; t++) {
      const a = faceTris[t * 3], b = faceTris[t * 3 + 1], c = faceTris[t * 3 + 2];
      const minX = Math.min(dstX[a], dstX[b], dstX[c]), maxX = Math.max(dstX[a], dstX[b], dstX[c]);
      const minY = Math.min(dstY[a], dstY[b], dstY[c]), maxY = Math.max(dstY[a], dstY[b], dstY[c]);
      if (maxX < rx0 || minX > rx1 || maxY < ry0 || minY > ry1) continue;
      loadGeometry(faceTris, t);
      const s = skinTri[t] ? skin : null;
      if (s) loadSkin(t);
      // An unmoved triangle without skin blend is the identity: copy its pixels (it may still have
      // to overwrite a moved triangle drawn earlier in painter order).
      const identity = !s && !(moved[a] | moved[b] | moved[c]);
      pixels += identity ? copyTriangle(src32, dst32v, W, H, params) : rasterTriangle(src, dst, W, H, params, s);
      tris++;
    }
    lastStats = { trianglesRastered: tris, pixelsWritten: pixels, skinApplied: skin !== null, ms: now() - t0 };
  }

  return {
    width: W,
    height: H,
    projection,
    mesh,
    landmarkPx,
    get lastStats() { return lastStats; },
    projectEdited,
    render,
  };
}
