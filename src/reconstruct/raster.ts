/**
 * UV-space texel rasterisation of a triangle mesh, computed once and reused by every view of every bake.
 *
 * Texel (x, y) of a size x size texture has its centre at u = (x + 0.5) / size, v = 1 - (y + 0.5) / size
 * (row 0 = top = v 1, matching FaceModel.texture). Each texel covered by a triangle stores that triangle and
 * its barycentric coordinates. Texels within `pad` pixels outside the mesh are also assigned to the nearest
 * neighbouring triangle with clamped barycentrics, so the baked colour extends past UV edges (no dark seams
 * when the GPU filters across an edge or samples a smaller mip level).
 */

export interface TexelRaster {
  size: number;
  triangleCount: number;
  /** Entries of triangle t are [triStart[t], triStart[t+1]). */
  triStart: Uint32Array;
  /** Texel index (y * size + x) per entry. */
  texels: Uint32Array;
  /** 3 barycentric weights per entry (for the triangle's vertices in index order). */
  bary: Float32Array;
  /** Per texel: 0 = empty, 1 = inside a triangle, 2 = padding. */
  kind: Uint8Array;
  /** Per texel: entry index or -1. */
  entryOf: Int32Array;
}

/** Barycentrics of point (px, py) in triangle (a, b, c) given in pixel space. Returns false if degenerate. */
function barycentric(
  px: number, py: number, ax: number, ay: number, bx: number, by: number, cx: number, cy: number, out: Float64Array,
): boolean {
  const det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
  if (Math.abs(det) < 1e-12) return false;
  const l0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / det;
  const l1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / det;
  out[0] = l0; out[1] = l1; out[2] = 1 - l0 - l1;
  return true;
}

export function buildTexelRaster(uvs: ArrayLike<number>, triangles: ArrayLike<number>, size: number, pad = 4): TexelRaster {
  const T = triangles.length / 3;
  const n = size * size;
  const owner = new Int32Array(n).fill(-1);
  const baryFull = new Float32Array(n * 3);
  const kind = new Uint8Array(n);
  const b = new Float64Array(3);
  const px = (v: number): number => uvs[v * 2] * size;
  const py = (v: number): number => (1 - uvs[v * 2 + 1]) * size;

  for (let t = 0; t < T; t++) {
    const i0 = triangles[t * 3], i1 = triangles[t * 3 + 1], i2 = triangles[t * 3 + 2];
    const ax = px(i0), ay = py(i0), bx = px(i1), by = py(i1), cx = px(i2), cy = py(i2);
    const x0 = Math.max(0, Math.floor(Math.min(ax, bx, cx) - 0.5));
    const x1 = Math.min(size - 1, Math.ceil(Math.max(ax, bx, cx) - 0.5));
    const y0 = Math.max(0, Math.floor(Math.min(ay, by, cy) - 0.5));
    const y1 = Math.min(size - 1, Math.ceil(Math.max(ay, by, cy) - 0.5));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const idx = y * size + x;
        if (owner[idx] >= 0) continue;
        if (!barycentric(x + 0.5, y + 0.5, ax, ay, bx, by, cx, cy, b)) continue;
        if (b[0] < -1e-7 || b[1] < -1e-7 || b[2] < -1e-7) continue;
        owner[idx] = t; kind[idx] = 1;
        baryFull[idx * 3] = b[0]; baryFull[idx * 3 + 1] = b[1]; baryFull[idx * 3 + 2] = b[2];
      }
    }
  }

  // Dilation rings: each pass assigns empty texels touching the previous ring to that neighbour's triangle.
  const NB = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, 1], [1, -1], [-1, -1]];
  for (let pass = 0; pass < pad; pass++) {
    const snapshot = owner.slice();
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const idx = y * size + x;
        if (snapshot[idx] >= 0) continue;
        let t = -1;
        for (const [dx, dy] of NB) {
          const xx = x + dx, yy = y + dy;
          if (xx < 0 || yy < 0 || xx >= size || yy >= size) continue;
          const o = snapshot[yy * size + xx];
          if (o >= 0) { t = o; break; }
        }
        if (t < 0) continue;
        const i0 = triangles[t * 3], i1 = triangles[t * 3 + 1], i2 = triangles[t * 3 + 2];
        if (!barycentric(x + 0.5, y + 0.5, px(i0), py(i0), px(i1), py(i1), px(i2), py(i2), b)) continue;
        // Clamp to the triangle (approximate nearest point): drop negative weights and renormalise.
        let s = 0;
        for (let k = 0; k < 3; k++) { if (b[k] < 0) b[k] = 0; s += b[k]; }
        if (s <= 0) continue;
        owner[idx] = t; kind[idx] = 2;
        baryFull[idx * 3] = b[0] / s; baryFull[idx * 3 + 1] = b[1] / s; baryFull[idx * 3 + 2] = b[2] / s;
      }
    }
  }

  // Group entries by triangle (counting sort) for cache-friendly per-triangle processing.
  const triStart = new Uint32Array(T + 1);
  for (let i = 0; i < n; i++) if (owner[i] >= 0) triStart[owner[i] + 1]++;
  for (let t = 0; t < T; t++) triStart[t + 1] += triStart[t];
  const total = triStart[T];
  const texels = new Uint32Array(total);
  const bary = new Float32Array(total * 3);
  const entryOf = new Int32Array(n).fill(-1);
  const cursor = triStart.slice(0, T);
  for (let i = 0; i < n; i++) {
    const t = owner[i];
    if (t < 0) continue;
    const e = cursor[t]++;
    texels[e] = i;
    entryOf[i] = e;
    bary[e * 3] = baryFull[i * 3]; bary[e * 3 + 1] = baryFull[i * 3 + 1]; bary[e * 3 + 2] = baryFull[i * 3 + 2];
  }
  return { size, triangleCount: T, triStart, texels, bary, kind, entryOf };
}

const cache = new Map<string, { uvs: ArrayLike<number>; triangles: ArrayLike<number>; raster: TexelRaster }>();

/** Cached raster: the canonical UV layout never changes, so this is built once per texture size. */
export function getTexelRaster(uvs: ArrayLike<number>, triangles: ArrayLike<number>, size: number, pad = 4): TexelRaster {
  const key = `${size}:${pad}`;
  const hit = cache.get(key);
  if (hit && hit.uvs === uvs && hit.triangles === triangles) return hit.raster;
  const raster = buildTexelRaster(uvs, triangles, size, pad);
  cache.set(key, { uvs, triangles, raster });
  return raster;
}
