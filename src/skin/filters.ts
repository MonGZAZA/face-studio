/**
 * Fast float-plane filters used by the skin pipeline. Pure data, no DOM.
 *
 * gaussianBlur uses an exact separable kernel for small sigma (where box approximations are poor)
 * and three successive box blurs (running sums, O(1) per texel regardless of sigma) for larger sigma.
 * Three boxes approximate a Gaussian to within a few percent, which is plenty for band splitting.
 */

/** Rec.601 luma weights. */
export const LUMA_R = 0.299, LUMA_G = 0.587, LUMA_B = 0.114;

export interface Rect { x0: number; y0: number; x1: number; y1: number } // x1/y1 exclusive

/** Float RGB planes of a rectangular region (row-major, `w` x `h`). */
export interface Planes { w: number; h: number; r: Float32Array; g: Float32Array; b: Float32Array }

function clampi(v: number, lo: number, hi: number): number { return v < lo ? lo : v > hi ? hi : v; }

function convolveDirect(src: Float32Array, w: number, h: number, sigma: number, out: Float32Array): void {
  const r = Math.max(1, Math.ceil(sigma * 3));
  const k = new Float32Array(2 * r + 1);
  let sum = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)); sum += k[i + r]; }
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  const tmp = new Float32Array(w * h);
  const k0 = k[r];
  // Horizontal: interior fast path folding the symmetric kernel (half the multiplies), clamped borders.
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const c = row + x;
      let acc = src[c] * k0;
      if (x >= r && x < w - r) {
        for (let i = 1; i <= r; i++) acc += (src[c - i] + src[c + i]) * k[r + i];
      } else {
        for (let i = 1; i <= r; i++) acc += (src[row + clampi(x - i, 0, w - 1)] + src[row + clampi(x + i, 0, w - 1)]) * k[r + i];
      }
      tmp[c] = acc;
    }
  }
  // Vertical, row-major friendly: accumulate whole rows, folding symmetric taps.
  for (let y = 0; y < h; y++) {
    const orow = y * w;
    for (let x = 0; x < w; x++) out[orow + x] = tmp[orow + x] * k0;
    for (let i = 1; i <= r; i++) {
      const up = clampi(y - i, 0, h - 1) * w, dn = clampi(y + i, 0, h - 1) * w;
      const kv = k[r + i];
      for (let x = 0; x < w; x++) out[orow + x] += (tmp[up + x] + tmp[dn + x]) * kv;
    }
  }
}

/** Box sizes (odd) for n successive box blurs approximating a Gaussian of `sigma` (Kutskir / Wells). */
function boxesForGauss(sigma: number, n: number): number[] {
  const wIdeal = Math.sqrt((12 * sigma * sigma) / n + 1);
  let wl = Math.floor(wIdeal);
  if (wl % 2 === 0) wl--;
  const wu = wl + 2;
  const mIdeal = (12 * sigma * sigma - n * wl * wl - 4 * n * wl - 3 * n) / (-4 * wl - 4);
  const m = Math.round(mIdeal);
  const sizes: number[] = [];
  for (let i = 0; i < n; i++) sizes.push(i < m ? wl : wu);
  return sizes;
}

function boxH(src: Float32Array, dst: Float32Array, w: number, h: number, r: number): void {
  const inv = 1 / (2 * r + 1);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let acc = 0;
    for (let i = -r; i <= r; i++) acc += src[row + clampi(i, 0, w - 1)];
    for (let x = 0; x < w; x++) {
      dst[row + x] = acc * inv;
      const add = x + r + 1, sub = x - r;
      acc += src[row + (add < w ? add : w - 1)] - src[row + (sub > 0 ? sub : 0)];
    }
  }
}

function boxV(src: Float32Array, dst: Float32Array, w: number, h: number, r: number, acc: Float64Array): void {
  const inv = 1 / (2 * r + 1);
  acc.fill(0, 0, w);
  for (let i = -r; i <= r; i++) {
    const srow = clampi(i, 0, h - 1) * w;
    for (let x = 0; x < w; x++) acc[x] += src[srow + x];
  }
  for (let y = 0; y < h; y++) {
    const orow = y * w;
    const addRow = Math.min(y + r + 1, h - 1) * w;
    const subRow = Math.max(y - r, 0) * w;
    for (let x = 0; x < w; x++) {
      dst[orow + x] = acc[x] * inv;
      acc[x] += src[addRow + x] - src[subRow + x];
    }
  }
}

/** Gaussian blur of a float plane, edge-clamped. Writes into `out` (allocated if absent; may alias src) and returns it. */
export function gaussianBlur(src: Float32Array, w: number, h: number, sigma: number, out?: Float32Array): Float32Array {
  const dst = out ?? new Float32Array(w * h);
  if (sigma <= 0.05) { if (dst !== src) dst.set(src.subarray(0, w * h)); return dst; }
  if (sigma < 2.2) { convolveDirect(src, w, h, sigma, dst); return dst; }
  return boxGaussian(src, w, h, sigma, dst);
}

/**
 * Three-box approximation of a Gaussian for any sigma >= ~0.8: constant cost per texel. Use where a
 * slightly non-Gaussian profile does not matter (guards, chroma pre-smoothing).
 */
export function fastBlur(src: Float32Array, w: number, h: number, sigma: number, out?: Float32Array): Float32Array {
  const dst = out ?? new Float32Array(w * h);
  if (sigma < 0.8) return gaussianBlur(src, w, h, sigma, dst);
  return boxGaussian(src, w, h, sigma, dst);
}

function boxGaussian(src: Float32Array, w: number, h: number, sigma: number, dst: Float32Array): Float32Array {
  const sizes = boxesForGauss(sigma, 3);
  const a = new Float32Array(w * h);
  const b = new Float32Array(w * h);
  const acc = new Float64Array(w);
  let cur: Float32Array = src;
  for (let p = 0; p < 3; p++) {
    const r = (sizes[p] - 1) >> 1;
    boxH(cur, a, w, h, r);
    boxV(a, p === 2 ? dst : b, w, h, r, acc);
    cur = b;
  }
  return dst;
}

/**
 * Normalised (masked) convolution: G(src * weight) / G(weight). Values outside the weight
 * support do not bleed in, so e.g. lips and brows never tint the local skin average.
 * `weightBlur` may be passed when the same weight/sigma is reused across channels.
 * Where the blurred weight is ~0 the output falls back to the source value.
 */
export function normalizedBlur(
  src: Float32Array, weight: Float32Array, w: number, h: number, sigma: number,
  weightBlur?: Float32Array, out?: Float32Array,
): Float32Array {
  const n = w * h;
  const num = new Float32Array(n);
  for (let i = 0; i < n; i++) num[i] = src[i] * weight[i];
  gaussianBlur(num, w, h, sigma, num);
  const den = weightBlur ?? gaussianBlur(weight, w, h, sigma);
  const dst = out ?? new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const d = den[i];
    dst[i] = d > 1e-3 ? num[i] / d : src[i];
  }
  return dst;
}

/**
 * Normalised convolution of several channels sharing one weight. For sigma >= 2.4 px the work is
 * done at half resolution (2x2 box downsample, blur at sigma/2, bilinear upsample): the result is a
 * very smooth field, so the error is far below one grey level while the cost drops ~4x.
 * Where the blurred weight is ~0 the output falls back to the source value.
 */
export function maskedBlurMulti(srcs: Float32Array[], weight: Float32Array, w: number, h: number, sigma: number): Float32Array[] {
  if (sigma < 2.4 || w < 8 || h < 8) {
    const den = gaussianBlur(weight, w, h, sigma);
    return srcs.map((s) => normalizedBlur(s, weight, w, h, sigma, den));
  }
  const hw = (w + 1) >> 1, hh = (h + 1) >> 1, hn = hw * hh;
  const wd = new Float32Array(hn);
  const nds = srcs.map(() => new Float32Array(hn));
  const means = srcs.map(() => new Float32Array(hn));
  for (let y = 0; y < h; y++) {
    const hy = (y >> 1) * hw;
    for (let x = 0; x < w; x++) {
      const i = y * w + x, j = hy + (x >> 1), wi = weight[i];
      wd[j] += wi;
      for (let c = 0; c < srcs.length; c++) { nds[c][j] += srcs[c][i] * wi; means[c][j] += srcs[c][i]; }
    }
  }
  // Normalise sums to averages (edge cells may hold fewer than 4 texels).
  for (let y = 0; y < hh; y++) {
    const cy = Math.min(2, h - 2 * y);
    for (let x = 0; x < hw; x++) {
      const inv = 1 / (cy * Math.min(2, w - 2 * x)), j = y * hw + x;
      wd[j] *= inv;
      for (let c = 0; c < srcs.length; c++) { nds[c][j] *= inv; means[c][j] *= inv; }
    }
  }
  // The 2x2 box downsample and bilinear upsample each add ~0.25 px^2 of variance: compensate.
  const hs = Math.sqrt(Math.max(sigma * sigma - 0.5, 0.25)) / 2;
  const den = gaussianBlur(wd, hw, hh, hs);
  const denFull = upsample2(den, hw, hh, w, h);
  return srcs.map((src, c) => {
    const num = gaussianBlur(nds[c], hw, hh, hs, nds[c]);
    for (let j = 0; j < hn; j++) num[j] = den[j] > 1e-3 ? num[j] / den[j] : means[c][j];
    const up = upsample2(num, hw, hh, w, h);
    for (let i = 0; i < w * h; i++) if (denFull[i] <= 1e-3) up[i] = src[i];
    return up;
  });
}

/** Bilinear upsample of a half-resolution plane (cell j covers full texels 2j, 2j+1). */
function upsample2(src: Float32Array, hw: number, hh: number, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  const xi0 = new Int32Array(w), xi1 = new Int32Array(w), xf = new Float32Array(w);
  for (let x = 0; x < w; x++) {
    const fx = Math.min(hw - 1, Math.max(0, (x - 0.5) / 2));
    xi0[x] = Math.floor(fx); xi1[x] = Math.min(hw - 1, xi0[x] + 1); xf[x] = fx - xi0[x];
  }
  for (let y = 0; y < h; y++) {
    const fy = Math.min(hh - 1, Math.max(0, (y - 0.5) / 2));
    const y0 = Math.floor(fy), y1 = Math.min(hh - 1, y0 + 1), ty = fy - y0;
    const r0 = y0 * hw, r1 = y1 * hw, o = y * w;
    for (let x = 0; x < w; x++) {
      const a = src[r0 + xi0[x]] + (src[r0 + xi1[x]] - src[r0 + xi0[x]]) * xf[x];
      const b = src[r1 + xi0[x]] + (src[r1 + xi1[x]] - src[r1 + xi0[x]]) * xf[x];
      out[o + x] = a + (b - a) * ty;
    }
  }
  return out;
}

/** Quickselect k-th smallest of `a` (mutates `a`). */
function selectK(a: Float32Array, k: number): number {
  let lo = 0, hi = a.length - 1;
  while (hi > lo) {
    const pivot = a[(lo + hi) >> 1];
    let i = lo, j = hi;
    while (i <= j) {
      while (a[i] < pivot) i++;
      while (a[j] > pivot) j--;
      if (i <= j) { const t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
    }
    if (k <= j) hi = j; else if (k >= i) lo = i; else return a[k];
  }
  return a[k];
}

/** Median of the first `n` values of `values` (copied; input untouched). */
export function median(values: ArrayLike<number>, n = values.length): number {
  if (n <= 0) return 0;
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = values[i];
  return selectK(a, n >> 1);
}

/** Robust location/scale: median and 1.4826 * MAD (= sigma for Gaussian data), with a floor. */
export function robustStats(values: ArrayLike<number>, n = values.length, floor = 1e-3): { med: number; sigma: number } {
  if (n <= 0) return { med: 0, sigma: floor };
  const med = median(values, n);
  const dev = new Float32Array(n);
  for (let i = 0; i < n; i++) dev[i] = Math.abs(values[i] - med);
  const mad = selectK(dev, n >> 1);
  return { med, sigma: Math.max(floor, 1.4826 * mad) };
}

export function smoothstep(e0: number, e1: number, x: number): number {
  const t = x <= e0 ? 0 : x >= e1 ? 1 : (x - e0) / (e1 - e0);
  return t * t * (3 - 2 * t);
}

/** Extract float RGB planes for `rect` of an RGBA buffer. */
export function extractPlanes(data: Uint8ClampedArray, width: number, rect: Rect): Planes {
  const w = rect.x1 - rect.x0, h = rect.y1 - rect.y0;
  const r = new Float32Array(w * h), g = new Float32Array(w * h), b = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    let o = ((y + rect.y0) * width + rect.x0) * 4;
    let i = y * w;
    for (let x = 0; x < w; x++, o += 4, i++) { r[i] = data[o]; g[i] = data[o + 1]; b[i] = data[o + 2]; }
  }
  return { w, h, r, g, b };
}

export function clonePlanes(p: Planes): Planes {
  return { w: p.w, h: p.h, r: new Float32Array(p.r), g: new Float32Array(p.g), b: new Float32Array(p.b) };
}

export function lumaPlane(p: Planes): Float32Array {
  const n = p.w * p.h, y = new Float32Array(n);
  for (let i = 0; i < n; i++) y[i] = LUMA_R * p.r[i] + LUMA_G * p.g[i] + LUMA_B * p.b[i];
  return y;
}

/** Redness index r - (g + b) / 2: rises on inflamed skin, roughly independent of brightness. */
export function rednessPlane(p: Planes): Float32Array {
  const n = p.w * p.h, a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = p.r[i] - 0.5 * (p.g[i] + p.b[i]);
  return a;
}

/** Copy the `rect` region out of a full-size plane. */
export function cropPlane(full: ArrayLike<number>, width: number, rect: Rect): Float32Array {
  const w = rect.x1 - rect.x0, h = rect.y1 - rect.y0;
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const src = (y + rect.y0) * width + rect.x0;
    const dst = y * w;
    for (let x = 0; x < w; x++) out[dst + x] = full[src + x];
  }
  return out;
}

/** Bounding box of texels where plane > threshold, expanded by `margin` and clamped. Null if empty. */
export function boundsOf(plane: ArrayLike<number>, width: number, height: number, threshold: number, margin = 0): Rect | null {
  let x0 = width, y0 = height, x1 = -1, y1 = -1;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      if (plane[row + x] > threshold) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  if (x1 < 0) return null;
  return {
    x0: Math.max(0, x0 - margin), y0: Math.max(0, y0 - margin),
    x1: Math.min(width, x1 + 1 + margin), y1: Math.min(height, y1 + 1 + margin),
  };
}
