/**
 * Pure mesh helpers for the 3D viewer (unit-tested in Node):
 *  - area-weighted vertex normals
 *  - one level of interpolating subdivision ("Phong tessellation" midpoints) so the coarse
 *    468-vertex canonical mesh renders with smooth silhouettes. Original vertices never
 *    move, so the texture stays exactly where the reconstruction put it.
 *  - geodesic distance to the silhouette loop, used to fade the face edge softly instead of
 *    showing a hard cut-out mask.
 */

export interface RefinePlan {
  baseVertexCount: number;
  /** Unique undirected edges as vertex pairs; edge e becomes refined vertex baseVertexCount + e. */
  edges: Uint32Array;
  /** Refined triangle indices (4 per base triangle, same winding). */
  triangles: Uint32Array;
  vertexCount: number;
}

export function buildRefinePlan(triangles: ArrayLike<number>, baseVertexCount: number): RefinePlan {
  const edgeIndex = new Map<number, number>();
  const edgeList: number[] = [];
  const keyOf = (a: number, b: number) => (a < b ? a * baseVertexCount + b : b * baseVertexCount + a);
  const edgeVertex = (a: number, b: number): number => {
    const k = keyOf(a, b);
    let e = edgeIndex.get(k);
    if (e === undefined) {
      e = edgeList.length / 2;
      edgeIndex.set(k, e);
      edgeList.push(Math.min(a, b), Math.max(a, b));
    }
    return baseVertexCount + e;
  };
  const triCount = Math.floor(triangles.length / 3);
  const out = new Uint32Array(triCount * 12);
  for (let t = 0; t < triCount; t++) {
    const a = triangles[t * 3], b = triangles[t * 3 + 1], c = triangles[t * 3 + 2];
    const ab = edgeVertex(a, b), bc = edgeVertex(b, c), ca = edgeVertex(c, a);
    out.set([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca], t * 12);
  }
  return {
    baseVertexCount,
    edges: Uint32Array.from(edgeList),
    triangles: out,
    vertexCount: baseVertexCount + edgeList.length / 2,
  };
}

/** Area-weighted, normalised vertex normals. */
export function computeNormals(positions: ArrayLike<number>, triangles: ArrayLike<number>, vertexCount: number, out?: Float32Array): Float32Array {
  const n = out ?? new Float32Array(vertexCount * 3);
  n.fill(0);
  for (let t = 0; t + 2 < triangles.length; t += 3) {
    const a = triangles[t] * 3, b = triangles[t + 1] * 3, c = triangles[t + 2] * 3;
    const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
    // Unnormalised cross product = 2 * area * face normal, so summing gives area weighting.
    const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
    n[a] += cx; n[a + 1] += cy; n[a + 2] += cz;
    n[b] += cx; n[b + 1] += cy; n[b + 2] += cz;
    n[c] += cx; n[c + 1] += cy; n[c + 2] += cz;
  }
  for (let i = 0; i < vertexCount; i++) {
    const x = n[i * 3], y = n[i * 3 + 1], z = n[i * 3 + 2];
    const l = Math.hypot(x, y, z) || 1;
    n[i * 3] = x / l; n[i * 3 + 1] = y / l; n[i * 3 + 2] = z / l;
  }
  return n;
}

/**
 * Refine positions: base vertices are copied; each edge midpoint is pushed onto the curved
 * surface implied by the endpoint normals (Phong tessellation, Boubekeur & Alexa 2008):
 *   m = (a+b)/2,  pA = m - ((m-a)·nA) nA,  pB = m - ((m-b)·nB) nB,
 *   p = (1-α) m + α (pA+pB)/2.
 * α = 0.75 is the authors' recommended shape factor.
 */
export function refinePositions(plan: RefinePlan, base: ArrayLike<number>, normals: ArrayLike<number>, out?: Float32Array, alpha = 0.75): Float32Array {
  const res = out ?? new Float32Array(plan.vertexCount * 3);
  const nb = plan.baseVertexCount;
  for (let i = 0; i < nb * 3; i++) res[i] = base[i];
  const E = plan.edges.length / 2;
  for (let e = 0; e < E; e++) {
    const a = plan.edges[e * 2] * 3, b = plan.edges[e * 2 + 1] * 3;
    const mx = (base[a] + base[b]) / 2, my = (base[a + 1] + base[b + 1]) / 2, mz = (base[a + 2] + base[b + 2]) / 2;
    const da = (mx - base[a]) * normals[a] + (my - base[a + 1]) * normals[a + 1] + (mz - base[a + 2]) * normals[a + 2];
    const db = (mx - base[b]) * normals[b] + (my - base[b + 1]) * normals[b + 1] + (mz - base[b + 2]) * normals[b + 2];
    const px = (mx - da * normals[a] + mx - db * normals[b]) / 2;
    const py = (my - da * normals[a + 1] + my - db * normals[b + 1]) / 2;
    const pz = (mz - da * normals[a + 2] + mz - db * normals[b + 2]) / 2;
    const o = (nb + e) * 3;
    res[o] = (1 - alpha) * mx + alpha * px;
    res[o + 1] = (1 - alpha) * my + alpha * py;
    res[o + 2] = (1 - alpha) * mz + alpha * pz;
  }
  return res;
}

/** Linear refinement of any per-vertex attribute with `size` components (UVs, fade, masks). */
export function refineLinear(plan: RefinePlan, base: ArrayLike<number>, size: number, out?: Float32Array): Float32Array {
  const res = out ?? new Float32Array(plan.vertexCount * size);
  const nb = plan.baseVertexCount;
  for (let i = 0; i < nb * size; i++) res[i] = base[i];
  const E = plan.edges.length / 2;
  for (let e = 0; e < E; e++) {
    const a = plan.edges[e * 2] * size, b = plan.edges[e * 2 + 1] * size, o = (nb + e) * size;
    for (let k = 0; k < size; k++) res[o + k] = (base[a + k] + base[b + k]) / 2;
  }
  return res;
}

/** Base-mesh vertices that a refined vertex is made from (itself, or the two edge endpoints). */
export function sourceVertices(plan: RefinePlan, refinedIndex: number): number[] {
  if (refinedIndex < plan.baseVertexCount) return [refinedIndex];
  const e = refinedIndex - plan.baseVertexCount;
  return [plan.edges[e * 2], plan.edges[e * 2 + 1]];
}

/** Geodesic (edge-path) distance from every vertex to the nearest vertex of `loop`. O(V^2) Dijkstra; V = 468. */
export function distanceToLoop(positions: ArrayLike<number>, triangles: ArrayLike<number>, vertexCount: number, loop: ArrayLike<number>): Float32Array {
  const adj: { to: number; w: number }[][] = Array.from({ length: vertexCount }, () => []);
  const seen = new Set<number>();
  const link = (a: number, b: number) => {
    const k = a < b ? a * vertexCount + b : b * vertexCount + a;
    if (seen.has(k)) return;
    seen.add(k);
    const w = Math.hypot(positions[a * 3] - positions[b * 3], positions[a * 3 + 1] - positions[b * 3 + 1], positions[a * 3 + 2] - positions[b * 3 + 2]);
    adj[a].push({ to: b, w }); adj[b].push({ to: a, w });
  };
  for (let t = 0; t + 2 < triangles.length; t += 3) {
    link(triangles[t], triangles[t + 1]); link(triangles[t + 1], triangles[t + 2]); link(triangles[t + 2], triangles[t]);
  }
  const dist = new Float32Array(vertexCount).fill(Infinity);
  const done = new Uint8Array(vertexCount);
  for (let i = 0; i < loop.length; i++) dist[loop[i]] = 0;
  for (let iter = 0; iter < vertexCount; iter++) {
    let u = -1, best = Infinity;
    for (let i = 0; i < vertexCount; i++) if (!done[i] && dist[i] < best) { best = dist[i]; u = i; }
    if (u < 0) break;
    done[u] = 1;
    for (const { to, w } of adj[u]) if (dist[u] + w < dist[to]) dist[to] = dist[u] + w;
  }
  return dist;
}

/** Edge fade: 0 at the silhouette, smoothly 1 after `widthCm`. Unreachable vertices stay opaque. */
export function edgeFade(dist: Float32Array, widthCm: number): Float32Array {
  const out = new Float32Array(dist.length);
  for (let i = 0; i < dist.length; i++) {
    const d = dist[i];
    if (!isFinite(d)) { out[i] = 1; continue; }
    const t = Math.min(1, Math.max(0, d / widthCm));
    out[i] = t * t * (3 - 2 * t);
  }
  return out;
}

/** Axis-aligned bounds of an xyz array. */
export function bounds(positions: ArrayLike<number>): { min: [number, number, number]; max: [number, number, number] } {
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i + 2 < positions.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const v = positions[i + k];
      if (v < min[k]) min[k] = v;
      if (v > max[k]) max[k] = v;
    }
  }
  return { min, max };
}

/** Copy an RGBA image into a GPU upload buffer flipped vertically, forcing alpha opaque. */
export function flipRowsOpaque(src: ArrayLike<number>, width: number, height: number, out: Uint8Array): Uint8Array {
  const row = width * 4;
  for (let y = 0; y < height; y++) {
    const s = y * row, d = (height - 1 - y) * row;
    for (let x = 0; x < row; x += 4) {
      out[d + x] = src[s + x];
      out[d + x + 1] = src[s + x + 1];
      out[d + x + 2] = src[s + x + 2];
      out[d + x + 3] = 255;
    }
  }
  return out;
}

/** Change-map colour (linear RGB 0..1) for a signed surface change in mm: blue = in, grey = none, red = out. */
export function heatColor(mm: number, maxMm = 4): [number, number, number] {
  const t = Math.max(-1, Math.min(1, mm / maxMm));
  const N0 = 0.36; // neutral grey where unchanged (lit, so it reads mid-grey)
  if (t >= 0) return [N0 + (0.95 - N0) * t, N0 - (N0 - 0.12) * t, N0 - (N0 - 0.1) * t];
  const u = -t;
  return [N0 - (N0 - 0.1) * u, N0 - (N0 - 0.32) * u, N0 + (0.95 - N0) * u];
}

/**
 * Face-only silhouette fade: a thin edge (nothing is behind the face), extra thin below the mouth so
 * the chin under the lips stays visible. `dist` = per-vertex distance to the silhouette (cm).
 */
export function faceOnlyFade(dist: Float32Array, positions: ArrayLike<number>, mouthY: number): Float32Array {
  const thin = edgeFade(dist, 0.9), thinner = edgeFade(dist, 0.55);
  const out = new Float32Array(thin.length);
  for (let i = 0; i < thin.length; i++) {
    const x = (mouthY + 0.5 - positions[i * 3 + 1]) / 1.5;
    const t = Math.min(1, Math.max(0, x));
    const low = t * t * (3 - 2 * t); // 1 below the mouth
    out[i] = thin[i] + (thinner[i] - thin[i]) * low;
  }
  return out;
}
