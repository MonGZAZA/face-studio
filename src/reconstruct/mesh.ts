/** Mesh helpers on packed Float32/Float64 xyz arrays (pure). */

/** Area-weighted vertex normals (unit length). Triangles are CCW from the front, so normals point out of the face. */
export function vertexNormals(positions: ArrayLike<number>, triangles: ArrayLike<number>, vertexCount: number): Float64Array {
  const n = new Float64Array(vertexCount * 3);
  for (let t = 0; t < triangles.length; t += 3) {
    const a = triangles[t], b = triangles[t + 1], c = triangles[t + 2];
    const ax = positions[a * 3], ay = positions[a * 3 + 1], az = positions[a * 3 + 2];
    const e1x = positions[b * 3] - ax, e1y = positions[b * 3 + 1] - ay, e1z = positions[b * 3 + 2] - az;
    const e2x = positions[c * 3] - ax, e2y = positions[c * 3 + 1] - ay, e2z = positions[c * 3 + 2] - az;
    // Un-normalised cross product = 2 * area * unit normal, i.e. area weighting for free.
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    for (const v of [a, b, c]) { n[v * 3] += nx; n[v * 3 + 1] += ny; n[v * 3 + 2] += nz; }
  }
  for (let v = 0; v < vertexCount; v++) {
    const l = Math.hypot(n[v * 3], n[v * 3 + 1], n[v * 3 + 2]) || 1;
    n[v * 3] /= l; n[v * 3 + 1] /= l; n[v * 3 + 2] /= l;
  }
  return n;
}

/** Unit face normal of triangle t. */
export function faceNormal(positions: ArrayLike<number>, triangles: ArrayLike<number>, t: number): [number, number, number] {
  const a = triangles[t * 3], b = triangles[t * 3 + 1], c = triangles[t * 3 + 2];
  const ax = positions[a * 3], ay = positions[a * 3 + 1], az = positions[a * 3 + 2];
  const e1x = positions[b * 3] - ax, e1y = positions[b * 3 + 1] - ay, e1z = positions[b * 3 + 2] - az;
  const e2x = positions[c * 3] - ax, e2y = positions[c * 3 + 1] - ay, e2z = positions[c * 3 + 2] - az;
  const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
  const l = Math.hypot(nx, ny, nz) || 1;
  return [nx / l, ny / l, nz / l];
}

/** Vertex adjacency (unique neighbours) as CSR arrays. */
export function vertexAdjacency(triangles: ArrayLike<number>, vertexCount: number): { offsets: Uint32Array; neighbors: Uint32Array } {
  const sets: Set<number>[] = Array.from({ length: vertexCount }, () => new Set<number>());
  for (let t = 0; t < triangles.length; t += 3) {
    const a = triangles[t], b = triangles[t + 1], c = triangles[t + 2];
    sets[a].add(b); sets[a].add(c); sets[b].add(a); sets[b].add(c); sets[c].add(a); sets[c].add(b);
  }
  const offsets = new Uint32Array(vertexCount + 1);
  for (let v = 0; v < vertexCount; v++) offsets[v + 1] = offsets[v] + sets[v].size;
  const neighbors = new Uint32Array(offsets[vertexCount]);
  for (let v = 0; v < vertexCount; v++) {
    let k = offsets[v];
    for (const u of sets[v]) neighbors[k++] = u;
  }
  return { offsets, neighbors };
}
