/**
 * Shading that follows the new shape. A 2D warp moves pixels but keeps the old shadows and
 * highlights (a raised bridge gets no new highlight). We have the person's own 3D face before and
 * after the edit, so: estimate the room light from the live frame (first-order spherical harmonics:
 * ambient + one direction, fitted to skin brightness at the face vertices against the scanned face's
 * normals), then shade each vertex by light(edited normal) / light(original normal). The frame is
 * multiplied by that ratio, so the person's own skin, colour and texture stay; only the light changes
 * where the shape changed. Pure, unit-tested.
 */

/** Unit vertex normals (n*3), oriented to the face front (+z on average). */
export function vertexNormals(positions: ArrayLike<number>, triangles: ArrayLike<number>, count: number): Float32Array {
  const nrm = new Float32Array(count * 3);
  for (let t = 0; t + 2 < triangles.length; t += 3) {
    const a = triangles[t], b = triangles[t + 1], c = triangles[t + 2];
    if (a >= count || b >= count || c >= count) continue;
    const ax = positions[a * 3], ay = positions[a * 3 + 1], az = positions[a * 3 + 2];
    const ux = positions[b * 3] - ax, uy = positions[b * 3 + 1] - ay, uz = positions[b * 3 + 2] - az;
    const vx = positions[c * 3] - ax, vy = positions[c * 3 + 1] - ay, vz = positions[c * 3 + 2] - az;
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; // area-weighted
    for (const k of [a, b, c]) { nrm[k * 3] += nx; nrm[k * 3 + 1] += ny; nrm[k * 3 + 2] += nz; }
  }
  let sz = 0;
  for (let i = 0; i < count; i++) sz += nrm[i * 3 + 2];
  const flip = sz < 0 ? -1 : 1;
  for (let i = 0; i < count; i++) {
    const l = Math.hypot(nrm[i * 3], nrm[i * 3 + 1], nrm[i * 3 + 2]) || 1;
    nrm[i * 3] *= flip / l; nrm[i * 3 + 1] *= flip / l; nrm[i * 3 + 2] *= flip / l;
  }
  return nrm;
}

/** Rotates normals by a row-major 3x3 matrix (model -> camera). */
export function rotateNormals(n: Float32Array, R: ArrayLike<number>, out = new Float32Array(n.length)): Float32Array {
  for (let i = 0; i < n.length; i += 3) {
    const x = n[i], y = n[i + 1], z = n[i + 2];
    out[i] = R[0] * x + R[1] * y + R[2] * z;
    out[i + 1] = R[3] * x + R[4] * y + R[5] * z;
    out[i + 2] = R[6] * x + R[7] * y + R[8] * z;
  }
  return out;
}

/** Light = [ambient, bx, by, bz]: brightness(n) = a + b . n. */
export type Light = [number, number, number, number];

const shadeOf = (L: Light, x: number, y: number, z: number) => L[0] + L[1] * x + L[2] * y + L[3] * z;

/**
 * Robust least-squares light fit: brightness `lum[i]` (0..1) at vertices with camera-frame normals.
 * `weight[i]` 0 excludes a vertex (eyes, brows, lips: not skin). Two reweighting passes drop
 * albedo outliers (moles, makeup, specular spots). A small ridge keeps it near ambient when the
 * data cannot tell (flat lighting).
 */
export function fitLight(normals: Float32Array, lum: ArrayLike<number>, weight: ArrayLike<number>): Light | null {
  const n = lum.length;
  let w = Float64Array.from({ length: n }, (_, i) => weight[i]);
  let L: Light | null = null;
  for (let pass = 0; pass < 3; pass++) {
    const A = new Float64Array(16), b = new Float64Array(4);
    let sw = 0;
    for (let i = 0; i < n; i++) {
      if (!(w[i] > 0)) continue;
      const f = [1, normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]];
      for (let r = 0; r < 4; r++) { b[r] += w[i] * f[r] * lum[i]; for (let c = 0; c < 4; c++) A[r * 4 + c] += w[i] * f[r] * f[c]; }
      sw += w[i];
    }
    if (sw < 20) return null;
    const ridge = 0.01 * sw;
    for (let r = 1; r < 4; r++) A[r * 4 + r] += ridge;
    const s = solve4(A, b);
    if (!s) return null;
    L = [s[0], s[1], s[2], s[3]];
    // Reweight: residuals beyond ~2 sigma count less.
    let se = 0, cnt = 0;
    for (let i = 0; i < n; i++) if (weight[i] > 0) { const e = lum[i] - shadeOf(L, normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]); se += e * e; cnt++; }
    const sigma = Math.sqrt(se / Math.max(1, cnt)) + 1e-4;
    w = Float64Array.from({ length: n }, (_, i) => {
      if (!(weight[i] > 0)) return 0;
      const e = Math.abs(lum[i] - shadeOf(L!, normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2])) / (2 * sigma);
      return weight[i] / (1 + e * e);
    });
  }
  return L;
}

/**
 * Per-vertex brightness ratio light(edited) / light(original), clamped to a believable range and
 * faded to 1 where `fade` is 0 (the face edge) and where the shape did not change.
 */
export function shadingRatio(L: Light, nBase: Float32Array, nEdit: Float32Array, fade: ArrayLike<number>, out = new Float32Array(nBase.length / 3)): Float32Array {
  const floor = Math.max(0.05, L[0] * 0.25);
  for (let i = 0; i < out.length; i++) {
    const s0 = Math.max(floor, shadeOf(L, nBase[i * 3], nBase[i * 3 + 1], nBase[i * 3 + 2]));
    const s1 = Math.max(floor, shadeOf(L, nEdit[i * 3], nEdit[i * 3 + 1], nEdit[i * 3 + 2]));
    const r = Math.min(1.3, Math.max(0.75, s1 / s0));
    out[i] = 1 + (r - 1) * fade[i];
  }
  return out;
}

/** Blends two lights (temporal smoothing so the shading never flickers). */
export function mixLight(prev: Light | null, next: Light, a: number): Light {
  if (!prev) return next;
  return [prev[0] + (next[0] - prev[0]) * a, prev[1] + (next[1] - prev[1]) * a, prev[2] + (next[2] - prev[2]) * a, prev[3] + (next[3] - prev[3]) * a];
}

function solve4(A: Float64Array, b: Float64Array): Float64Array | null {
  const M = new Float64Array(20);
  for (let r = 0; r < 4; r++) { for (let c = 0; c < 4; c++) M[r * 5 + c] = A[r * 4 + c]; M[r * 5 + 4] = b[r]; }
  for (let c = 0; c < 4; c++) {
    let p = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(M[r * 5 + c]) > Math.abs(M[p * 5 + c])) p = r;
    if (Math.abs(M[p * 5 + c]) < 1e-12) return null;
    if (p !== c) for (let k = 0; k < 5; k++) { const t = M[c * 5 + k]; M[c * 5 + k] = M[p * 5 + k]; M[p * 5 + k] = t; }
    for (let r = 0; r < 4; r++) {
      if (r === c) continue;
      const f = M[r * 5 + c] / M[c * 5 + c];
      for (let k = c; k < 5; k++) M[r * 5 + k] -= f * M[c * 5 + k];
    }
  }
  return Float64Array.from({ length: 4 }, (_, r) => M[r * 5 + 4] / M[r * 5 + r]);
}
