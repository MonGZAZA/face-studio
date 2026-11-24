/**
 * Partial "delighting" of the baked texture.
 *
 * A phone scan bakes the room's lighting into the skin: one cheek in shadow, a bright forehead
 * hotspot. When the user turns the 3D face, that frozen lighting fights the viewer's own lights.
 * We estimate the low-frequency shading over the skin only (eyes, brows, lips and nostrils are
 * masked out, so dark features don't count as "shadow"), then divide part of it out:
 *
 *   gain = clamp((target / shading) ^ strength)      applied to R, G and B alike
 *
 * Luma-only and partial (strength ~0.5) on purpose: colour variation (warm cheeks) and all
 * fine detail (pores, freckles) are untouched, and real facial form shading is only softened.
 * The blur runs on a small downsampled grid, so it costs a few ms at 1024^2.
 */
import { blurChannel, cloneImage, type RGBAImage } from '../core/image';
import { buildSkinMask } from '../skin/mask';

export interface DelightOptions {
  /** 0 = off, 1 = fully flatten the low-frequency shading. Default 0.5. */
  strength?: number;
  /** Shading scale as a fraction of the inter-ocular distance. Default 0.14. */
  scale?: number;
  /** Max brightening / darkening factor. Default 1.4 / 0.75. */
  maxGain?: number;
  minGain?: number;
}

const DOWN = 8;

export function delightTexture(
  texture: RGBAImage, uvs: Float32Array, coverage: Uint8Array | null, opts: DelightOptions = {},
): { texture: RGBAImage; meanGainDeviation: number } {
  const strength = opts.strength ?? 0.5;
  const maxGain = opts.maxGain ?? 1.4, minGain = opts.minGain ?? 0.75;
  const { width: w, height: h, data } = texture;
  if (strength <= 0) return { texture: cloneImage(texture), meanGainDeviation: 0 };

  const mask = buildSkinMask({ uvs, coverage, width: w, height: h });
  const wt = mask.weight;

  // Downsampled weighted luma + weight sums (box filter).
  const gw = Math.ceil(w / DOWN), gh = Math.ceil(h / DOWN);
  const num = new Float32Array(gw * gh), den = new Float32Array(gw * gh);
  let sumL = 0, sumW = 0;
  for (let y = 0; y < h; y++) {
    const gy = (y / DOWN) | 0;
    for (let x = 0; x < w; x++) {
      const i = y * w + x, m = wt[i];
      if (m <= 0) continue;
      const L = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
      const g = gy * gw + ((x / DOWN) | 0);
      num[g] += L * m; den[g] += m;
      sumL += L * m; sumW += m;
    }
  }
  if (sumW < 1) return { texture: cloneImage(texture), meanGainDeviation: 0 };
  const target = sumL / sumW;

  const sigma = Math.max(1, (mask.iod * (opts.scale ?? 0.14)) / DOWN);
  const bn = blurChannel(num, gw, gh, sigma), bd = blurChannel(den, gw, gh, sigma);
  // Gain on the coarse grid; where there is no skin nearby, leave the texel alone (gain 1).
  const gain = new Float32Array(gw * gh);
  for (let g = 0; g < gain.length; g++) {
    const d = bd[g];
    if (d < 1e-3) { gain[g] = 1; continue; }
    const shading = bn[g] / d;
    // Fade the correction out where skin support is thin (silhouette, uncovered areas).
    const support = Math.min(1, d / (DOWN * DOWN * 0.15));
    const raw = Math.pow(target / Math.max(1, shading), strength);
    gain[g] = 1 + (Math.min(maxGain, Math.max(minGain, raw)) - 1) * support;
  }

  // Bilinear upsample and apply.
  const out = cloneImage(texture);
  const o = out.data;
  let dev = 0, cnt = 0;
  for (let y = 0; y < h; y++) {
    const fy = Math.min(gh - 1, Math.max(0, (y + 0.5) / DOWN - 0.5));
    const y0 = fy | 0, y1 = Math.min(gh - 1, y0 + 1), ty = fy - y0;
    for (let x = 0; x < w; x++) {
      const fx = Math.min(gw - 1, Math.max(0, (x + 0.5) / DOWN - 0.5));
      const x0 = fx | 0, x1 = Math.min(gw - 1, x0 + 1), tx = fx - x0;
      const a = gain[y0 * gw + x0] * (1 - tx) + gain[y0 * gw + x1] * tx;
      const b = gain[y1 * gw + x0] * (1 - tx) + gain[y1 * gw + x1] * tx;
      const k = a * (1 - ty) + b * ty;
      if (k === 1) continue;
      const i = (y * w + x) * 4;
      o[i] = data[i] * k; o[i + 1] = data[i + 1] * k; o[i + 2] = data[i + 2] * k;
      if (wt[y * w + x] > 0.5) { dev += Math.abs(k - 1); cnt++; }
    }
  }
  return { texture: out, meanGainDeviation: cnt ? dev / cnt : 0 };
}
