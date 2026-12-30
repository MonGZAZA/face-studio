/**
 * Zero-dependency photometric cues for RGB patches already warped onto a
 * shared canonical UV/triangle grid. Buffers use view-major RGB, row-major
 * pixels, linearized/clamped Float32 values in [0, 1].
 */
export interface CanonicalRgbSet {
  width: number;
  height: number;
  viewCount: number;
  rgb: Float32Array;
  valid?: Uint8Array;
}

export interface PhotoConsistencyResult {
  /** Per (view, pixel), in [0, 1]. */
  perViewScore: Float32Array;
  /** Per pixel, average over valid views, in [0, 1]. */
  consensus: Float32Array;
  /** Mean score for each view. */
  viewQuality: Float32Array;
}

export interface Sh9NormalResult {
  normals: Float32Array;
  albedo: Float32Array;
  lighting: Float32Array;
  validPixels: Uint8Array;
}

function checkRgbSet(input: CanonicalRgbSet): number {
  const pixels = input.width * input.height;
  if (!Number.isInteger(input.width) || !Number.isInteger(input.height) || input.width < 3 || input.height < 3) {
    throw new Error('Canonical grid must be at least 3x3');
  }
  if (!Number.isInteger(input.viewCount) || input.viewCount < 2) throw new Error('At least two views are required');
  if (input.rgb.length !== input.viewCount * pixels * 3) throw new Error('RGB buffer shape does not match grid and view count');
  if (input.valid && input.valid.length !== input.viewCount * pixels) throw new Error('Validity buffer shape does not match grid and view count');
  return pixels;
}

function lum(input: CanonicalRgbSet, sample: number): number {
  const i = sample * 3;
  return 0.2126 * input.rgb[i] + 0.7152 * input.rgb[i + 1] + 0.0722 * input.rgb[i + 2];
}

function norm2(x: number, y: number): number {
  const square = x * x + y * y;
  return Number.isFinite(square) ? Math.sqrt(square) : Math.hypot(x, y);
}

function norm3(x: number, y: number, z: number): number {
  const square = x * x + y * y + z * z;
  return Number.isFinite(square) ? Math.sqrt(square) : Math.hypot(x, y, z);
}

function median(values: number[], count: number): number {
  if (count === 0) return 0;
  // In-place insertion sort is faster than allocating/sorting thousands of
  // tiny arrays for a 64x64 patch (the common case is five views).
  for (let i = 1; i < count; i += 1) {
    const value = values[i];
    let j = i - 1;
    while (j >= 0 && values[j] > value) { values[j + 1] = values[j]; j -= 1; }
    values[j + 1] = value;
  }
  const mid = count >> 1;
  return count % 2 ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
}

/** Chromaticity agreement plus robust luminance and local-gradient checks. */
export function scorePhotoConsistency(input: CanonicalRgbSet): PhotoConsistencyResult {
  const pixels = checkRgbSet(input);
  const perViewScore = new Float32Array(input.viewCount * pixels);
  const consensus = new Float32Array(pixels);
  const viewSum = new Float64Array(input.viewCount);
  const viewN = new Uint32Array(input.viewCount);
  const chroma = new Float64Array(input.viewCount * pixels * 2);
  const luma = new Float64Array(input.viewCount * pixels);
  const grad = new Float64Array(input.viewCount * pixels);
  for (let view = 0; view < input.viewCount; view += 1) {
    const offset = view * pixels;
    for (let y = 0; y < input.height; y += 1) {
      for (let x = 0; x < input.width; x += 1) {
        const p = y * input.width + x;
        const sample = offset + p;
        const base = sample * 3;
        const r = input.rgb[base], g = input.rgb[base + 1], b = input.rgb[base + 2];
        const sum = Math.max(r + g + b, 1e-5);
        chroma[sample * 2] = r / sum;
        chroma[sample * 2 + 1] = g / sum;
        luma[sample] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        const left = lum(input, offset + y * input.width + Math.max(0, x - 1));
        const right = lum(input, offset + y * input.width + Math.min(input.width - 1, x + 1));
        const up = lum(input, offset + Math.max(0, y - 1) * input.width + x);
        const down = lum(input, offset + Math.min(input.height - 1, y + 1) * input.width + x);
        grad[sample] = norm2(right - left, down - up);
      }
    }
  }
  const temp: number[] = [];
  for (let p = 0; p < pixels; p += 1) {
    let count = 0;
    let cr = 0, cg = 0;
    temp.length = 0;
    for (let view = 0; view < input.viewCount; view += 1) {
      const sample = view * pixels + p;
      if (input.valid && input.valid[sample] === 0) continue;
      const c = sample * 2;
      cr += chroma[c]; cg += chroma[c + 1];
      temp[count++] = luma[sample];
    }
    if (count < 2) continue;
    cr /= count; cg /= count;
    const lumaMedian = median(temp, count);
    temp.length = 0;
    let gradCount = 0;
    for (let view = 0; view < input.viewCount; view += 1) {
      const sample = view * pixels + p;
      if (input.valid && input.valid[sample] === 0) continue;
      temp[gradCount++] = grad[sample];
    }
    const gradientMedian = median(temp, gradCount);
    let sum = 0;
    for (let view = 0; view < input.viewCount; view += 1) {
      const sample = view * pixels + p;
      if (input.valid && input.valid[sample] === 0) continue;
      const c = sample * 2;
      const chromaError = norm2(chroma[c] - cr, chroma[c + 1] - cg);
      const intensityError = Math.abs(luma[sample] - lumaMedian) / Math.max(lumaMedian, 0.04);
      const gradientError = Math.abs(grad[sample] - gradientMedian) / Math.max(gradientMedian, 0.015);
      const exposurePenalty = luma[sample] < 0.025 || luma[sample] > 0.985 ? 0.35 : 1;
      const score = Math.exp(-4 * chromaError - 0.45 * intensityError - 0.15 * gradientError) * exposurePenalty;
      perViewScore[sample] = score;
      sum += score;
      viewSum[view] += score;
      viewN[view] += 1;
    }
    consensus[p] = sum / count;
  }
  const viewQuality = new Float32Array(input.viewCount);
  for (let view = 0; view < input.viewCount; view += 1) viewQuality[view] = viewN[view] ? viewSum[view] / viewN[view] : 0;
  return { perViewScore, consensus, viewQuality };
}

function sh9(x: number, y: number, z: number, out: number[]): void {
  out[0] = 0.282095;
  out[1] = 0.488603 * y;
  out[2] = 0.488603 * z;
  out[3] = 0.488603 * x;
  out[4] = 1.092548 * x * y;
  out[5] = 1.092548 * y * z;
  out[6] = 0.315392 * (3 * z * z - 1);
  out[7] = 1.092548 * x * z;
  out[8] = 0.546274 * (x * x - y * y);
}

function solveLinear(matrix: Float64Array, rhs: Float64Array, n: number): Float64Array {
  const a = new Float64Array(matrix);
  const b = new Float64Array(rhs);
  for (let col = 0; col < n; col += 1) {
    let pivot = col;
    for (let row = col + 1; row < n; row += 1) if (Math.abs(a[row * n + col]) > Math.abs(a[pivot * n + col])) pivot = row;
    if (Math.abs(a[pivot * n + col]) < 1e-10) a[pivot * n + col] += 1e-6;
    if (pivot !== col) {
      for (let j = col; j < n; j += 1) [a[col * n + j], a[pivot * n + j]] = [a[pivot * n + j], a[col * n + j]];
      [b[col], b[pivot]] = [b[pivot], b[col]];
    }
    const diagonal = a[col * n + col];
    for (let j = col; j < n; j += 1) a[col * n + j] /= diagonal;
    b[col] /= diagonal;
    for (let row = 0; row < n; row += 1) {
      if (row === col) continue;
      const factor = a[row * n + col];
      for (let j = col; j < n; j += 1) a[row * n + j] -= factor * a[col * n + j];
      b[row] -= factor * b[col];
    }
  }
  return b;
}

/** Fit one uncalibrated SH9 lighting vector per view and update proxy normals. */
export function estimateSh9Normals(input: CanonicalRgbSet, initialNormals: Float32Array): Sh9NormalResult {
  const pixels = checkRgbSet(input);
  if (initialNormals.length !== pixels * 3) throw new Error('Initial normal buffer must contain one xyz vector per pixel');
  const lighting = new Float32Array(input.viewCount * 9);
  const basis = new Array<number>(9).fill(0);
  const basisByPixel = new Float64Array(pixels * 9);
  const sharedGrams = Array.from({ length: 4 }, () => new Float64Array(81));
  const allValid = !input.valid || input.valid.every((value) => value !== 0);
  for (let p = 0; p < pixels; p += 1) {
    const i = p * 3;
    const invN = 1 / Math.max(norm3(initialNormals[i], initialNormals[i + 1], initialNormals[i + 2]), 1e-12);
    sh9(initialNormals[i] * invN, initialNormals[i + 1] * invN, initialNormals[i + 2] * invN, basis);
    const offset = p * 9;
    for (let a = 0; a < 9; a += 1) basisByPixel[offset + a] = basis[a];
    const gram = sharedGrams[p % 4]!;
    for (let a = 0; a < 9; a += 1) {
      const ba = basis[a];
      for (let b = 0; b < 9; b += 1) gram[a * 9 + b] += ba * basis[b];
    }
  }
  for (let view = 0; view < input.viewCount; view += 1) {
    const residue = (view * 7) % 4;
    const gram = allValid ? new Float64Array(sharedGrams[residue]!) : new Float64Array(81);
    const rhs = new Float64Array(9);
    const offset = view * pixels;
    // Subsample the lighting fit while preserving a spatially distributed grid.
    for (let p = residue; p < pixels; p += 4) {
      if (input.valid && input.valid[offset + p] === 0) continue;
      const basisOffset = p * 9;
      const intensity = lum(input, offset + p);
      for (let a = 0; a < 9; a += 1) {
        const ba = basisByPixel[basisOffset + a]!;
        rhs[a] += ba * intensity;
        if (!allValid) for (let b = 0; b < 9; b += 1) gram[a * 9 + b] += ba * basisByPixel[basisOffset + b]!;
      }
    }
    for (let j = 0; j < 9; j += 1) gram[j * 9 + j] += 1e-4;
    const fit = solveLinear(gram, rhs, 9);
    lighting.set(fit.map((x) => Math.max(-4, Math.min(4, x))), view * 9);
  }

  const normals = new Float32Array(initialNormals.length);
  const albedo = new Float32Array(pixels);
  const validPixels = new Uint8Array(pixels);
  const center: number[] = new Array(9).fill(0);
  const tangent1: number[] = new Array(9).fill(0), tangent2: number[] = new Array(9).fill(0);
  const shading = new Float64Array(input.viewCount), d1 = new Float64Array(input.viewCount), d2 = new Float64Array(input.viewCount), observed = new Float64Array(input.viewCount);
  const g = new Float64Array(3), h = new Float64Array(9);
  for (let p = 0; p < pixels; p += 1) {
    const ix = p * 3;
    const nx0 = initialNormals[ix], ny0 = initialNormals[ix + 1], nz0 = initialNormals[ix + 2];
    const invN = 1 / Math.max(norm3(nx0, ny0, nz0), 1e-12);
    const nx = nx0 * invN, ny = ny0 * invN, nz = nz0 * invN;
    let e1x: number, e1y: number, e1z: number;
    if (Math.abs(nx) < 0.8) {
      const inv = 1 / Math.max(norm2(nz, ny), 1e-12);
      e1x = 0; e1y = nz * inv; e1z = -ny * inv;
    } else {
      const inv = 1 / Math.max(norm2(nz, nx), 1e-12);
      e1x = -nz * inv; e1y = 0; e1z = nx * inv;
    }
    const e2x = ny * e1z - nz * e1y;
    const e2y = nz * e1x - nx * e1z;
    const e2z = nx * e1y - ny * e1x;
    sh9(nx, ny, nz, center);
    // Exact SH9 directional derivatives replace four finite-difference basis evaluations.
    tangent1[0] = 0; tangent1[1] = 0.488603 * e1y; tangent1[2] = 0.488603 * e1z; tangent1[3] = 0.488603 * e1x;
    tangent1[4] = 1.092548 * (e1x * ny + nx * e1y); tangent1[5] = 1.092548 * (e1y * nz + ny * e1z);
    tangent1[6] = 1.892352 * nz * e1z; tangent1[7] = 1.092548 * (e1x * nz + nx * e1z);
    tangent1[8] = 1.092548 * (nx * e1x - ny * e1y);
    tangent2[0] = 0; tangent2[1] = 0.488603 * e2y; tangent2[2] = 0.488603 * e2z; tangent2[3] = 0.488603 * e2x;
    tangent2[4] = 1.092548 * (e2x * ny + nx * e2y); tangent2[5] = 1.092548 * (e2y * nz + ny * e2z);
    tangent2[6] = 1.892352 * nz * e2z; tangent2[7] = 1.092548 * (e2x * nz + nx * e2z);
    tangent2[8] = 1.092548 * (nx * e2x - ny * e2y);
    let aa = 1e-8, ay = 0, count = 0;
    shading.fill(0); d1.fill(0); d2.fill(0); observed.fill(0);
    for (let view = 0; view < input.viewCount; view += 1) {
      const sample = view * pixels + p;
      if (input.valid && input.valid[sample] === 0) continue;
      const lightOffset = view * 9;
      let s = 0, s1 = 0, s2 = 0;
      for (let q = 0; q < 9; q += 1) {
        const c = lighting[lightOffset + q];
        s += c * center[q];
        s1 += c * tangent1[q];
        s2 += c * tangent2[q];
      }
      s = Math.max(s, 1e-4);
      const y = lum(input, sample);
      shading[view] = s; d1[view] = s1; d2[view] = s2; observed[view] = y;
      aa += s * s; ay += s * y; count += 1;
    }
    if (count < 3) {
      normals[ix] = nx; normals[ix + 1] = ny; normals[ix + 2] = nz;
      continue;
    }
    const alb = Math.max(0, ay / aa);
    g.fill(0); h.fill(0);
    for (let view = 0; view < input.viewCount; view += 1) {
      const sample = view * pixels + p;
      if (input.valid && input.valid[sample] === 0) continue;
      const j0 = shading[view], j1 = alb * d1[view], j2 = alb * d2[view];
      const residual = observed[view] - alb * shading[view];
      const w = 1 / Math.max(0.02, observed[view]);
      const wResidual = w * residual;
      g[0] += wResidual * j0; g[1] += wResidual * j1; g[2] += wResidual * j2;
      h[0] += w * j0 * j0; h[1] += w * j0 * j1; h[2] += w * j0 * j2;
      h[3] += w * j1 * j0; h[4] += w * j1 * j1; h[5] += w * j1 * j2;
      h[6] += w * j2 * j0; h[7] += w * j2 * j1; h[8] += w * j2 * j2;
    }
    h[0] += 1e-3; h[4] += 0.5; h[8] += 0.5;
    const a00 = h[0], a01 = h[1], a02 = h[2], a11 = h[4], a12 = h[5], a22 = h[8];
    const det = a00 * (a11 * a22 - a12 * a12) - a01 * (a01 * a22 - a12 * a02) + a02 * (a01 * a12 - a11 * a02);
    const safeDet = Math.abs(det) < 1e-10 ? (det < 0 ? -1e-10 : 1e-10) : det;
    const delta1 = (g[0] * (a11 * a22 - a12 * a12) - a01 * (g[1] * a22 - a12 * g[2]) + a02 * (g[1] * a12 - a11 * g[2])) / safeDet;
    const delta2 = (a00 * (g[1] * a22 - a12 * g[2]) - g[0] * (a01 * a22 - a12 * a02) + a02 * (a01 * g[2] - g[1] * a02)) / safeDet;
    const dx = Math.max(-0.1, Math.min(0.1, delta1));
    const dy = Math.max(-0.1, Math.min(0.1, delta2));
    const nx1 = nx + dx * e1x + dy * e2x;
    const ny1 = ny + dx * e1y + dy * e2y;
    const nz1 = nz + dx * e1z + dy * e2z;
    const invUpdated = 1 / Math.max(norm3(nx1, ny1, nz1), 1e-12);
    normals[ix] = nx1 * invUpdated; normals[ix + 1] = ny1 * invUpdated; normals[ix + 2] = nz1 * invUpdated;
    albedo[p] = alb;
    validPixels[p] = 1;
  }
  return { normals, albedo, lighting, validPixels };
}
