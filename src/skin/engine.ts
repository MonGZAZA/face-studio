/**
 * Skin retouch engine: everything that does not depend on slider values is precomputed once in
 * createSkinEngine(); render(params) is then a single linear pass over the skin texels:
 *
 *   out = I + c * Dblem + s * Dsmooth + t * Dtone        (c, s, t = slider strengths 0..1)
 *
 *   Dblem   = P - I, where P is the texture with every detected blemish healed (see inpaint.ts).
 *   Dsmooth = -0.6 * mask * guard * Mid(P): frequency separation of P into low (masked Gaussian,
 *             sigma ~6 px) / mid (blotches, bumps) / high (pores, sigma < ~1 px). Only the MID band is
 *             attenuated (up to 60%); the pore band is untouched, so skin never turns plastic.
 *             guard = gradient guard (keeps nose / jaw / alar edges) x range guard (bilateral-like:
 *             large-amplitude mid structure such as nostril shadows is left alone).
 *   Dtone   = mask * correction of the local chroma deviation of P from a smooth skin-tone field
 *             (masked Gaussian, sigma ~22 px). Positive redness is reduced most, but the correction
 *             is soft-capped (tanh, 10 levels), and broad warmth (cheeks) lives in the field itself, so
 *             natural colour variation survives.
 *
 * The smoothing / tone layers are computed from P (not I) so that at partial blemish strength a spot
 * is never "double-removed" (which would leave a light halo). Layers are stored as Int16 (1/16 level)
 * in a compact list of skin texels, so render touches ~0.6 M texels with 9 multiply-adds each.
 * Manual heals are cached patches composited after the main pass.
 */
import type { Blemish, FaceModel, HealSpot, SkinEngine, SkinParams } from '../core/types';
import { createEyelidCrease } from './eyelid';
import { createSkinEffects } from './effects';
import type { RGBAImage } from '../core/image';
import {
  clonePlanes, cropPlane, extractPlanes, fastBlur, gaussianBlur, lumaPlane, maskedBlurMulti, rednessPlane,
  robustStats, smoothstep, LUMA_B, LUMA_G, LUMA_R, type Planes, type Rect,
} from './filters';
import { buildSkinMask, type SkinMask, type SkinMaskOptions } from './mask';
import { detectBlemishesInPlanes, type BlemishDetectOptions, type DetectedBlemish } from './blemish';
import { applyPatch, inpaintSpot, type SpotPatch } from './inpaint';
import { texelToUv, uvRadiusToTexels } from './uv';

const FIX = 16; // fixed-point scale of the Int16 delta layers
const SMOOTH_MAX = 0.6;
const TONE_CAP = 10;

export interface SkinStats {
  blemishCount: number;
  acneCount: number;
  /** RMS of the mid-frequency luma band over skin (levels): blotchiness / bumpiness. */
  roughness: number;
  /** RMS of the redness deviation from the smooth tone field over skin (levels). */
  unevenness: number;
  /** Mean smoothing guard over skin (how much of the skin the smoother may act on). */
  guardMean: number;
  /** Texels with weight >= 0.5. */
  skinArea: number;
}

export interface SkinQuality {
  /** 0..100, higher = clearer, smoother, more even skin. Heuristic, for a UI badge. */
  score: number;
  /** Detected blemishes still visible with these params. */
  visibleBlemishes: number;
  roughness: number;
  unevenness: number;
}

export interface SkinEngineOptions {
  mask?: SkinMaskOptions;
  detect?: BlemishDetectOptions;
}

export interface SkinEngineExt extends SkinEngine {
  blemishes: DetectedBlemish[];
  mask: SkinMask;
  stats: SkinStats;
  /** Precompute stage timings (ms). */
  timings: Record<string, number>;
  /** Blemishes in UV space (v = 0 at chin, radius in UV units) for drawing markers on the 3D face. */
  blemishesUv: { u: number; v: number; radius: number; score: number; kind: 'acne' | 'spot' }[];
  /** Skin quality estimate for given params (defaults: untouched). */
  quality(params?: Partial<SkinParams>): SkinQuality;
  /**
   * Same as render() but writes into a caller-owned image of the texture's size (no 4 MB allocation
   * per frame, so no GC hitches while dragging). `out` must not alias model.texture.
   */
  renderInto(params: SkinParams, out: RGBAImage): RGBAImage;
}

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
const clamp01 = (v: number) => (v > 0 ? (v < 1 ? v : 1) : 0);

/** Blemish core / feather radii used for automatic clearing. */
export function blemishRadii(radius: number, textureScale = 1): { core: number; feather: number } {
  return { core: 1.25 * radius + 1 * textureScale, feather: Math.max(2 * textureScale, 0.6 * radius) };
}

/** Heal brush radius (texels) -> core / feather. The brush circle is (almost) fully replaced. */
export function healRadii(radiusPx: number): { core: number; feather: number } {
  return { core: Math.max(1, 0.85 * radiusPx), feather: Math.max(2, 0.45 * radiusPx) };
}

export function createSkinEngineImpl(model: FaceModel, options: SkinEngineOptions = {}): SkinEngineExt {
  const timings: Record<string, number> = {};
  let t = now();
  const lap = (name: string) => { const n = now(); timings[name] = n - t; t = n; };

  const tex = model.texture;
  const W = tex.width, H = tex.height;
  const ts = W / 1024;
  const mask = buildSkinMask({ uvs: model.uvs, coverage: model.coverage, width: W, height: H }, options.mask);
  lap('mask');

  const margin = Math.ceil(8 * ts);
  const rect: Rect = {
    x0: Math.max(0, mask.bbox.x0 - margin), y0: Math.max(0, mask.bbox.y0 - margin),
    x1: Math.min(W, mask.bbox.x1 + margin), y1: Math.min(H, mask.bbox.y1 + margin),
  };
  const cw = Math.max(0, rect.x1 - rect.x0), ch = Math.max(0, rect.y1 - rect.y0);
  const cn = cw * ch;
  const empty = cn === 0;

  const I: Planes = empty ? { w: 0, h: 0, r: new Float32Array(0), g: new Float32Array(0), b: new Float32Array(0) } : extractPlanes(tex.data, W, rect);
  const wgt = cropPlane(mask.weight, W, rect);
  const geo = cropPlane(mask.geometry, W, rect);
  const hardW = new Float32Array(cn);
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) hardW[y * cw + x] = mask.hard[(y + rect.y0) * W + x + rect.x0];
  // Gate for writing patches: full inside the skin, fading out with the feathered geometry.
  const gate = new Float32Array(cn);
  for (let i = 0; i < cn; i++) gate[i] = Math.min(1, 2 * geo[i]);

  // Skin sample (every 2nd texel) for robust statistics.
  const sample: number[] = [];
  for (let y = 0; y < ch; y += 2) for (let x = 0; x < cw; x += 2) if (wgt[y * cw + x] >= 0.5) sample.push(y * cw + x);
  const sampleBuf = new Float32Array(Math.max(1, sample.length));
  const statsOf = (arr: Float32Array, transform?: (v: number) => number) => {
    for (let k = 0; k < sample.length; k++) sampleBuf[k] = transform ? transform(arr[sample[k]]) : arr[sample[k]];
    return robustStats(sampleBuf, sample.length, 1e-3);
  };
  const rmsOf = (arr: Float32Array) => {
    let s = 0;
    for (let k = 0; k < sample.length; k++) s += arr[sample[k]] ** 2;
    return sample.length ? Math.sqrt(s / sample.length) : 0;
  };

  // ---- 1. Blemish detection --------------------------------------------------------------
  const found = empty ? [] : detectBlemishesInPlanes(lumaPlane(I), rednessPlane(I), wgt, cw, ch, { textureScale: ts, ...options.detect });
  lap('detect');

  // ---- 2. Cleared image P ----------------------------------------------------------------
  const P = clonePlanes(I);
  const avoid = new Uint8Array(cn);
  for (const b of found) {
    const { core, feather } = blemishRadii(b.radius, ts);
    const rr = core + feather;
    for (let y = Math.max(0, Math.floor(b.y - rr)); y <= Math.min(ch - 1, Math.ceil(b.y + rr)); y++) {
      for (let x = Math.max(0, Math.floor(b.x - rr)); x <= Math.min(cw - 1, Math.ceil(b.x + rr)); x++) {
        if ((x - b.x) ** 2 + (y - b.y) ** 2 <= rr * rr) avoid[y * cw + x] = 1;
      }
    }
  }
  for (const b of found) {
    const { core, feather } = blemishRadii(b.radius, ts);
    const patch = inpaintSpot({ src: P, valid: wgt, avoid }, b.x, b.y, core, feather);
    if (patch) applyPatch(P, patch, gate);
  }
  lap('inpaint');

  // ---- 3. Smoothing layer (frequency separation of P) ----------------------------------------
  const sigmaHi = 1.0 * ts;
  const sigmaLo = Math.max(3 * ts, 0.014 * mask.iod);
  const lows = maskedBlurMulti([P.r, P.g, P.b], hardW, cw, ch, sigmaLo);
  const mid: Float32Array[] = [P.r, P.g, P.b].map((c, k) => {
    const hi = gaussianBlur(c, cw, ch, sigmaHi);
    const lo = lows[k];
    for (let i = 0; i < cn; i++) hi[i] -= lo[i];
    return hi;
  });
  const midY = new Float32Array(cn);
  for (let i = 0; i < cn; i++) midY[i] = LUMA_R * mid[0][i] + LUMA_G * mid[1][i] + LUMA_B * mid[2][i];
  const YP = lumaPlane(P);
  const Ys = fastBlur(YP, cw, ch, 2.5 * ts);
  const grad = new Float32Array(cn);
  for (let y = 1; y < ch - 1; y++) {
    for (let x = 1; x < cw - 1; x++) {
      const i = y * cw + x;
      grad[i] = 0.5 * Math.hypot(Ys[i + 1] - Ys[i - 1], Ys[i + cw] - Ys[i - cw]);
    }
  }
  const gradMed = sample.length ? statsOf(grad).med : 1;
  const tau = Math.max(0.3, 4 * gradMed);
  const kappa = Math.max(1, 6 * (sample.length ? statsOf(midY).sigma : 1));
  const guard = new Float32Array(cn);
  for (let i = 0; i < cn; i++) {
    const g = grad[i] / tau, m = midY[i] / kappa;
    guard[i] = 1 / ((1 + g * g) * (1 + m * m));
  }
  lap('smooth');

  // ---- 4. Tone layer ---------------------------------------------------------------------
  const sigmaT = Math.max(8 * ts, 0.05 * mask.iod);
  const cr = new Float32Array(cn), cb = new Float32Array(cn);
  for (let i = 0; i < cn; i++) { cr[i] = P.r[i] - YP[i]; cb[i] = P.b[i] - YP[i]; }
  const sC = 1.5 * ts;
  const crM = fastBlur(cr, cw, ch, sC), cbM = fastBlur(cb, cw, ch, sC), yM = fastBlur(YP, cw, ch, sC);
  const [crF, cbF, yF] = maskedBlurMulti([cr, cb, YP], hardW, cw, ch, sigmaT);
  const devCr = new Float32Array(cn);
  for (let i = 0; i < cn; i++) devCr[i] = crM[i] - crF[i];
  lap('tone');

  // ---- 5. Pack into compact Int16 layers --------------------------------------------------
  const idxList: number[] = [];
  const indexMap = new Int32Array(cn).fill(-1);
  for (let i = 0; i < cn; i++) {
    const hasBlem = Math.abs(P.r[i] - I.r[i]) + Math.abs(P.g[i] - I.g[i]) + Math.abs(P.b[i] - I.b[i]) > 0.1;
    if (wgt[i] > 1 / 512 || hasBlem) { indexMap[i] = idxList.length; idxList.push(i); }
  }
  const count = idxList.length;
  const fullIdx = new Int32Array(count);
  const layers = new Int16Array(count * 9);
  const q = (v: number) => { const r = Math.round(v * FIX); return r > 32767 ? 32767 : r < -32768 ? -32768 : r; };
  for (let j = 0; j < count; j++) {
    const i = idxList[j];
    const x = i % cw, y = (i / cw) | 0;
    fullIdx[j] = (y + rect.y0) * W + x + rect.x0;
    const m = wgt[i];
    const o = j * 9;
    // Smoothing delta.
    const ks = -SMOOTH_MAX * m * guard[i];
    layers[o] = q(ks * mid[0][i]); layers[o + 1] = q(ks * mid[1][i]); layers[o + 2] = q(ks * mid[2][i]);
    // Tone delta.
    const dcrRaw = devCr[i], dcbRaw = cbM[i] - cbF[i];
    const dcr = -(dcrRaw > 0 ? 0.85 : 0.45) * TONE_CAP * Math.tanh(dcrRaw / TONE_CAP);
    const dcb = -(dcbRaw < 0 ? 0.85 : 0.45) * TONE_CAP * Math.tanh(dcbRaw / TONE_CAP);
    const devY = yM[i] - yF[i];
    // Lift red blotches that are also darker than their surroundings (they read as "dirty" skin).
    const dY = devY < 0 ? -0.4 * smoothstep(1, 8, dcrRaw) * 8 * Math.tanh(devY / 8) : 0;
    layers[o + 3] = q(m * (dY + dcr));
    layers[o + 4] = q(m * (dY - (LUMA_R * dcr + LUMA_B * dcb) / LUMA_G));
    layers[o + 5] = q(m * (dY + dcb));
    // Blemish delta.
    layers[o + 6] = q(P.r[i] - I.r[i]); layers[o + 7] = q(P.g[i] - I.g[i]); layers[o + 8] = q(P.b[i] - I.b[i]);
  }
  lap('pack');

  // ---- Stats -----------------------------------------------------------------------------
  let guardSum = 0;
  for (const i of sample) guardSum += guard[i];
  const stats: SkinStats = {
    blemishCount: found.length,
    acneCount: found.filter((b) => b.kind === 'acne').length,
    roughness: rmsOf(midY),
    unevenness: rmsOf(devCr),
    guardMean: sample.length ? guardSum / sample.length : 0,
    skinArea: sample.length * 4,
  };

  // Blemishes back to full-texture coordinates.
  const blemishes: DetectedBlemish[] = found.map((b) => ({ ...b, x: b.x + rect.x0, y: b.y + rect.y0 }));
  const blemishesUv = blemishes.map((b) => {
    const uv = texelToUv(b.x, b.y, W, H);
    return { u: uv.u, v: uv.v, radius: b.radius / W, score: b.score, kind: b.kind };
  });

  // ---- Heals -----------------------------------------------------------------------------
  const healCache = new Map<string, SpotPatch | null>();
  const healPatch = (h: HealSpot): SpotPatch | null => {
    const key = `${h.u.toFixed(5)},${h.v.toFixed(5)},${h.radius.toFixed(5)}`;
    let p = healCache.get(key);
    if (p === undefined) {
      const rPx = uvRadiusToTexels(h.radius, W);
      const cx = h.u * W - 0.5 - rect.x0, cy = (1 - h.v) * H - 0.5 - rect.y0;
      const { core, feather } = healRadii(rPx);
      p = cx < -core || cy < -core || cx > cw + core || cy > ch + core ? null
        : inpaintSpot({ src: P, valid: geo, avoid: null }, cx, cy, core, feather);
      if (healCache.size > 128) healCache.clear();
      healCache.set(key, p);
    }
    return p;
  };

  const src = tex.data;
  const eyelid = createEyelidCrease(model.uvs, W, H);
  const effects = createSkinEffects(model.texture, model.uvs, model.coverage ?? null);

  function render(params: SkinParams): RGBAImage {
    return renderInto(params, { width: W, height: H, data: new Uint8ClampedArray(src.length) });
  }

  function renderInto(params: SkinParams, target: RGBAImage): RGBAImage {
    if (target.width !== W || target.height !== H || target.data.length !== src.length) {
      throw new Error(`renderInto: expected a ${W}x${H} image`);
    }
    if (target.data === src) throw new Error('renderInto: target must not alias the source texture');
    const out = target.data;
    out.set(src);
    const c = clamp01(params.clearBlemishes ?? 0), s = clamp01(params.smooth ?? 0), tt = clamp01(params.evenTone ?? 0);
    if (c > 0 || s > 0 || tt > 0) {
      const ks = s / FIX, kt = tt / FIX, kc = c / FIX;
      for (let j = 0, o = 0; j < count; j++, o += 9) {
        const p = fullIdx[j] << 2;
        out[p] = src[p] + ks * layers[o] + kt * layers[o + 3] + kc * layers[o + 6];
        out[p + 1] = src[p + 1] + ks * layers[o + 1] + kt * layers[o + 4] + kc * layers[o + 7];
        out[p + 2] = src[p + 2] + ks * layers[o + 2] + kt * layers[o + 5] + kc * layers[o + 8];
      }
    }
    const heals = params.heals ?? [];
    if (heals.length) {
      const ks = s / FIX, kt = tt / FIX;
      for (const h of heals) {
        const patch = healPatch(h);
        if (!patch) continue;
        for (let y = 0; y < patch.h; y++) {
          for (let x = 0; x < patch.w; x++) {
            const po = y * patch.w + x;
            if (!patch.active[po]) continue;
            const ci = (y + patch.y0) * cw + x + patch.x0;
            const g = gate[ci];
            if (g <= 0) continue;
            const j = indexMap[ci];
            const lo = j >= 0 ? j * 9 : -1;
            const p = (((y + patch.y0 + rect.y0) * W) + x + patch.x0 + rect.x0) << 2;
            for (let k = 0; k < 3; k++) {
              // Healed value + the same smoothing / tone the surroundings receive.
              const v = patch.value[po * 3 + k] + (lo >= 0 ? ks * layers[lo + k] + kt * layers[lo + 3 + k] : 0);
              out[p + k] = out[p + k] + (v - out[p + k]) * g;
            }
          }
        }
      }
    }
    if ((params.wrinkles ?? 0) > 0 || (params.pigment ?? 0) > 0 || (params.dimples ?? 0) > 0) {
      effects.apply(target, { wrinkles: params.wrinkles, pigment: params.pigment, dimples: params.dimples });
    }
    // Double-eyelid crease last, so it sits on top of any smoothing.
    if ((params.eyelidCrease ?? 0) > 0) eyelid.apply(target, params.eyelidCrease ?? 0);
    return target;
  }

  function quality(params: Partial<SkinParams> = {}): SkinQuality {
    const c = clamp01(params.clearBlemishes ?? 0), s = clamp01(params.smooth ?? 0), tt = clamp01(params.evenTone ?? 0);
    const visibleBlemishes = countVisibleBlemishes(blemishes, { clearBlemishes: c, heals: params.heals ?? [] }, W);
    const roughness = stats.roughness * (1 - SMOOTH_MAX * s * stats.guardMean);
    const unevenness = stats.unevenness * (1 - 0.7 * tt);
    return { score: skinScore(visibleBlemishes, roughness, unevenness), visibleBlemishes, roughness, unevenness };
  }

  timings.total = Object.values(timings).reduce((a, b) => a + b, 0);
  return { blemishes, blemishesUv, mask, stats, timings, render, renderInto, quality };
}

/**
 * Number of detected blemishes still visible: a blemish counts as cleared when the clear strength
 * brings its residual significance below ~2 z (score * (1 - c)) or a heal circle covers its centre.
 */
export function countVisibleBlemishes(
  blemishes: Blemish[], params: { clearBlemishes?: number; heals?: HealSpot[] }, textureWidth: number,
): number {
  const c = clamp01(params.clearBlemishes ?? 0);
  const heals = params.heals ?? [];
  let n = 0;
  for (const b of blemishes) {
    if (b.score * (1 - c) < 2) continue;
    let healed = false;
    for (const h of heals) {
      const hx = h.u * textureWidth - 0.5, hy = (1 - h.v) * textureWidth - 0.5;
      if (Math.hypot(hx - b.x, hy - b.y) <= h.radius * textureWidth + 0.5 * b.radius) { healed = true; break; }
    }
    if (!healed) n++;
  }
  return n;
}

/**
 * Heuristic 0..100 skin score for a UI badge. Each term saturates (1 - e^-x) so a single issue
 * cannot dominate: blemishes up to -45, mid-band roughness up to -30, redness unevenness up to -25.
 * Not clinically calibrated.
 */
export function skinScore(visibleBlemishes: number, roughness: number, unevenness: number): number {
  const p = 45 * (1 - Math.exp(-visibleBlemishes / 8))
    + 30 * (1 - Math.exp(-roughness / 6))
    + 25 * (1 - Math.exp(-unevenness / 5));
  return Math.round(Math.max(0, Math.min(100, 100 - p)));
}
