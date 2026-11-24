/**
 * Extra texture-space treatments, applied after the main retouch pass:
 *
 *  - Wrinkle smoothing ("botox look"): forehead lines, frown lines between the brows (glabella) and
 *    crow's feet. Only the band of fine DARK lines (between ~1 and ~4 px at 1024^2) is lifted, so
 *    pores (finer) and facial form (coarser) are kept.
 *  - Dark-spot fading (melasma, freckles, sun spots): areas darker than the surrounding skin at a
 *    medium scale, inside the skin mask, are lifted toward the local skin tone. Redness is left to
 *    "Even tone"; strongly red areas are skipped.
 *  - Dimples (ลักยิ้ม): a soft oval shadow with a faint highlight above it on each cheek, beside and
 *    slightly below the mouth corners, where dimples naturally sit.
 *
 * Everything parameter-independent is precomputed once; each render is a single pass over a short
 * texel list. Pure (RGBA buffers + UVs), so it runs in Node tests and the skin worker.
 */
import type { RGBAImage } from '../core/image';
import { LM } from '../core/landmarks';
import { fastBlur, gaussianBlur } from './filters';
import { buildSkinMask } from './mask';
import { uvToTexel } from './uv';

export interface SkinEffects {
  /** Applies the effects in place (`out` already holds the retouched texture). Strengths 0..1. */
  apply(out: RGBAImage, p: { wrinkles?: number; pigment?: number; dimples?: number }): void;
  /** Number of texels each effect can touch (for tests / diagnostics). */
  stats: { wrinkleTexels: number; pigmentTexels: number };
}

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);
const smooth = (x: number) => { const c = clamp01(x); return c * c * (3 - 2 * c); };

export function createSkinEffects(texture: RGBAImage, uvs: Float32Array, coverage: Uint8Array | null): SkinEffects {
  const { width: W, height: H, data: src } = texture;
  const P = (i: number) => uvToTexel(uvs[i * 2], uvs[i * 2 + 1], W, H);
  const mask = buildSkinMask({ uvs, coverage, width: W, height: H });
  const scale = W / 1024;

  // Luma of the ORIGINAL texture.
  const L = new Float32Array(W * H);
  for (let i = 0, p = 0; i < L.length; i++, p += 4) L[i] = 0.299 * src[p] + 0.587 * src[p + 1] + 0.114 * src[p + 2];

  // ---- Wrinkle regions -------------------------------------------------------------------------
  const eyeOutL = P(LM.eyeOuterLeft), eyeOutR = P(LM.eyeOuterRight);
  const eyeInL = P(LM.eyeInnerLeft);
  const eyeW = Math.hypot(eyeOutL.x - eyeInL.x, eyeOutL.y - eyeInL.y);
  const browPts = [...LM.browLeft, ...LM.browRight].map(P);
  const browTop = Math.min(...browPts.map((p) => p.y));
  const browXmin = Math.min(...browPts.map((p) => p.x)), browXmax = Math.max(...browPts.map((p) => p.x));
  const top = P(LM.foreheadTop);
  const glab = P(LM.glabella);
  const regionWeight = (x: number, y: number): number => {
    // Forehead band: between the brows' top edge and the top of the face, across the brow span.
    const fy = smooth((browTop - y) / (0.08 * eyeW)) * smooth((y - top.y) / (0.25 * eyeW));
    const fx = smooth((x - browXmin) / (0.3 * eyeW)) * smooth((browXmax - x) / (0.3 * eyeW));
    const forehead = fy * fx;
    // Frown lines between the brows.
    const g = Math.hypot((x - glab.x) / (0.38 * eyeW), (y - glab.y - 0.1 * eyeW) / (0.5 * eyeW));
    const glabella = 1 - smooth(g);
    // Crow's feet: fan just outside each outer eye corner.
    const crow = (c: { x: number; y: number }, dir: number) => {
      const cx = c.x + dir * 0.32 * eyeW;
      const d = Math.hypot((x - cx) / (0.32 * eyeW), (y - c.y) / (0.38 * eyeW));
      return 1 - smooth(d);
    };
    return Math.max(forehead, glabella, crow(eyeOutL, 1), crow(eyeOutR, -1));
  };

  // Fine-line band on luma: (blur sigma1) - (blur sigma2); wrinkles are its negative lobes.
  const b1 = gaussianBlur(L, W, H, 0.9 * scale);
  const b2 = fastBlur(L, W, H, 6 * scale);
  const wIdx: number[] = [], wCorr: number[] = [];
  const pad = Math.ceil(0.5 * eyeW);
  const x0 = Math.max(0, Math.floor(Math.min(browXmin, eyeOutR.x) - pad)), x1 = Math.min(W - 1, Math.ceil(Math.max(browXmax, eyeOutL.x) + pad));
  const y0 = Math.max(0, Math.floor(top.y - pad)), y1 = Math.min(H - 1, Math.ceil(Math.max(eyeOutL.y, eyeOutR.y) + pad));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const i = y * W + x;
      const r = regionWeight(x, y) * Math.min(1, mask.geometry[i] * 1.5);
      if (r < 0.02) continue;
      const band = b1[i] - b2[i];
      if (band >= -0.5) continue; // only darker-than-surroundings lines
      // Lift by the line depth (with some gain, since the band underestimates a thin line) but never
      // above the surrounding skin level.
      const depth = Math.min(-band * 2, b2[i] - L[i]);
      if (depth <= 0) continue;
      wIdx.push(i);
      wCorr.push(depth * r);
    }
  }

  // ---- Dark spots / melasma ----------------------------------------------------------------------
  // Local skin reference at a medium-large scale (mask-normalised), spot level at a small scale.
  const mw = mask.weight;
  const num = new Float32Array(W * H), den = new Float32Array(W * H);
  for (let i = 0; i < num.length; i++) { num[i] = L[i] * mw[i]; den[i] = mw[i]; }
  const sig = 14 * scale;
  const bn = fastBlur(num, W, H, sig), bd = fastBlur(den, W, H, sig);
  const spot = fastBlur(L, W, H, 1.2 * scale);
  const pIdx: number[] = [], pCorr: number[] = [];
  const bb = mask.bbox;
  for (let y = bb.y0; y < bb.y1; y++) {
    for (let x = bb.x0; x < bb.x1; x++) {
      const i = y * W + x;
      const m = mw[i];
      if (m < 0.05 || bd[i] < 1e-3) continue;
      const ref = bn[i] / bd[i];
      const deficit = ref - spot[i] - 2; // ignore tiny variations
      if (deficit <= 0) continue;
      const p = i * 4;
      // Skip red areas (handled by Even tone / blemish removal): brown pigment is not much redder than skin.
      const red = src[p] - 0.5 * (src[p + 1] + src[p + 2]);
      const redW = 1 - smooth((red - 45) / 30);
      const w = Math.min(deficit, 40) * m * redW;
      if (w < 0.3) continue;
      pIdx.push(i);
      pCorr.push(w);
    }
  }

  // ---- Dimples -------------------------------------------------------------------------------
  const cornerL = P(LM.mouthCornerLeft), cornerR = P(LM.mouthCornerRight);
  const mouthW = Math.hypot(cornerL.x - cornerR.x, cornerL.y - cornerR.y);
  const dimpleAt = (c: { x: number; y: number }, dir: number) => ({ x: c.x + dir * 0.2 * mouthW, y: c.y + 0.06 * mouthW });
  const dimples = [dimpleAt(cornerL, 1), dimpleAt(cornerR, -1)];

  const wI = Int32Array.from(wIdx), wC = Float32Array.from(wCorr);
  const pI = Int32Array.from(pIdx), pC = Float32Array.from(pCorr);

  function lift(out: Uint8ClampedArray, i: number, delta: number): void {
    const l = L[i] + 1;
    const k = 1 + delta / l;
    const p = i * 4;
    out[p] = out[p] * k; out[p + 1] = out[p + 1] * k; out[p + 2] = out[p + 2] * k;
  }

  function apply(img: RGBAImage, p: { wrinkles?: number; pigment?: number; dimples?: number }): void {
    const out = img.data;
    const ws = clamp01(p.wrinkles ?? 0), ps = clamp01(p.pigment ?? 0), ds = clamp01(p.dimples ?? 0);
    // Keep ~10% of each line even at full strength: a frozen, line-free forehead looks fake.
    if (ws > 0) for (let j = 0; j < wI.length; j++) lift(out, wI[j], 0.9 * ws * wC[j]);
    if (ps > 0) for (let j = 0; j < pI.length; j++) lift(out, pI[j], 0.95 * ps * pC[j]);
    if (ds > 0) {
      const rx = 0.05 * mouthW, ry = 0.075 * mouthW;
      for (const d of dimples) {
        const bx0 = Math.max(0, Math.floor(d.x - 3 * rx)), bx1 = Math.min(W - 1, Math.ceil(d.x + 3 * rx));
        const by0 = Math.max(0, Math.floor(d.y - 3 * ry)), by1 = Math.min(H - 1, Math.ceil(d.y + 3 * ry));
        for (let y = by0; y <= by1; y++) {
          for (let x = bx0; x <= bx1; x++) {
            const u = (x - d.x) / rx, v = (y - d.y) / ry;
            const shadow = Math.exp(-(u * u + v * v) * 1.2);
            // Faint highlight on the upper rim: light catching the edge of the dip.
            const vh = (y - (d.y - 0.9 * ry)) / (0.5 * ry);
            const high = Math.exp(-(u * u * 0.8 + vh * vh));
            const f = 1 - ds * 0.2 * shadow + ds * 0.05 * high;
            const q = (y * W + x) * 4;
            out[q] = out[q] * f; out[q + 1] = out[q + 1] * f; out[q + 2] = out[q + 2] * f;
          }
        }
      }
    }
  }

  return { apply, stats: { wrinkleTexels: wI.length, pigmentTexels: pI.length } };
}
