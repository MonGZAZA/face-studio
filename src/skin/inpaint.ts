/**
 * Spot replacement ("healing") used for automatic blemish clearing and the manual healing brush.
 *
 * A spot is replaced by two components, split at a band scale sd (~0.3 * core radius):
 *  - LOW frequencies: interpolated from a sampling annulus just outside the spot. The annulus is
 *    split into angular sectors (robust: outliers such as a neighbouring spot or a hair are rejected
 *    by a MAD test first), a least-squares plane is fitted to the sector means (captures shading
 *    gradients across the spot), and the sector residuals are Shepard-interpolated inwards so the
 *    fill meets the surrounding skin continuously on every side.
 *  - HIGH frequencies (pores, fine texture): copied from a nearby donor disk of clean skin (inside
 *    the mask, not on another blemish, similar texture energy and brightness), gain-matched to the
 *    annulus energy. Without this the fill would be a smooth blob, the classic "plastic" look.
 * Across the feather ring the original and donor textures are mixed with a variance-preserving
 * weight (w*a + (1-w)*b) / sqrt(w^2 + (1-w)^2), so texture contrast does not dip in the blend zone.
 */
import { gaussianBlur, LUMA_B, LUMA_G, LUMA_R, robustStats, type Planes } from './filters';

export interface SpotPatch {
  /** Patch rectangle in the planes' coordinates. */
  x0: number; y0: number; w: number; h: number;
  /** Replacement RGB, interleaved (3 floats per texel). Only meaningful where active = 1. */
  value: Float32Array;
  active: Uint8Array;
}

export interface InpaintContext {
  /** Image being repaired. */
  src: Planes;
  /** 0..1 skin weight; donors must lie on skin and annulus samples on (some) skin. */
  valid: Float32Array;
  /** Optional 1 = never take texture from here (other blemishes). */
  avoid?: Uint8Array | null;
}

interface Win { x0: number; y0: number; w: number; h: number; r: Float32Array; g: Float32Array; b: Float32Array }

function extractWindow(p: Planes, x0: number, y0: number, x1: number, y1: number): Win {
  const w = x1 - x0, h = y1 - y0, n = w * h;
  const r = new Float32Array(n), g = new Float32Array(n), b = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const s = (y + y0) * p.w + x0, d = y * w;
    r.set(p.r.subarray(s, s + w), d); g.set(p.g.subarray(s, s + w), d); b.set(p.b.subarray(s, s + w), d);
  }
  return { x0, y0, w, h, r, g, b };
}

/** Low-pass and band (= src - low) of a window, per channel. */
function split(win: Win, sigma: number) {
  const lr = gaussianBlur(win.r, win.w, win.h, sigma);
  const lg = gaussianBlur(win.g, win.w, win.h, sigma);
  const lb = gaussianBlur(win.b, win.w, win.h, sigma);
  const n = win.w * win.h;
  const br = new Float32Array(n), bg = new Float32Array(n), bb = new Float32Array(n);
  for (let i = 0; i < n; i++) { br[i] = win.r[i] - lr[i]; bg[i] = win.g[i] - lg[i]; bb[i] = win.b[i] - lb[i]; }
  return { lr, lg, lb, br, bg, bb };
}

/** Solve the 3x3 weighted least-squares plane v = a + b*x + c*y. Returns null when degenerate. */
function fitPlane(xs: number[], ys: number[], vs: number[], ws: number[]): [number, number, number] | null {
  let s = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, sv = 0, sxv = 0, syv = 0;
  for (let i = 0; i < xs.length; i++) {
    const w = ws[i], x = xs[i], y = ys[i], v = vs[i];
    s += w; sx += w * x; sy += w * y; sxx += w * x * x; syy += w * y * y; sxy += w * x * y;
    sv += w * v; sxv += w * x * v; syv += w * y * v;
  }
  const det = s * (sxx * syy - sxy * sxy) - sx * (sx * syy - sxy * sy) + sy * (sx * sxy - sxx * sy);
  const scale = s * sxx * syy;
  if (!(Math.abs(det) > 1e-6 * Math.max(1e-9, Math.abs(scale)))) return null;
  const a = (sv * (sxx * syy - sxy * sxy) - sx * (sxv * syy - sxy * syv) + sy * (sxv * sxy - sxx * syv)) / det;
  const b = (s * (sxv * syy - syv * sxy) - sv * (sx * syy - sxy * sy) + sy * (sx * syv - sxv * sy)) / det;
  const c = (s * (sxx * syv - sxy * sxv) - sx * (sx * syv - sxv * sy) + sv * (sx * sxy - sxx * sy)) / det;
  return [a, b, c];
}

/**
 * Compute a replacement patch for a round spot centred at (cx, cy).
 * @param coreRadius fully replaced radius (texels)
 * @param feather    width of the soft blend ring outside the core (texels)
 * Returns null when there is not enough surrounding skin to sample.
 */
export function inpaintSpot(ctx: InpaintContext, cx: number, cy: number, coreRadius: number, feather: number): SpotPatch | null {
  const { src, valid, avoid } = ctx;
  const W = src.w, H = src.h;
  const rc = Math.max(1, coreRadius), fe = Math.max(1, feather);
  const outer = rc + fe;
  const ring = Math.max(3, 0.6 * rc);
  const sIn = rc + 0.5 * fe, sOut = sIn + ring;
  const sd = Math.min(3, Math.max(1, 0.3 * rc));
  const pad = Math.ceil(3 * sd) + 1;
  const R = Math.ceil(sOut) + pad;
  const icx = Math.round(cx), icy = Math.round(cy);
  const wx0 = Math.max(0, icx - R), wy0 = Math.max(0, icy - R);
  const wx1 = Math.min(W, icx + R + 1), wy1 = Math.min(H, icy + R + 1);
  if (wx1 - wx0 < 3 || wy1 - wy0 < 3) return null;
  const win = extractWindow(src, wx0, wy0, wx1, wy1);
  const ww = win.w, wh = win.h;
  const S = split(win, sd);
  const lcx = cx - wx0, lcy = cy - wy0; // spot centre in window coords

  // ---- Annulus samples ------------------------------------------------------------------
  const aIdx: number[] = [];
  for (let y = 0; y < wh; y++) {
    for (let x = 0; x < ww; x++) {
      const d = Math.hypot(x - lcx, y - lcy);
      if (d < sIn || d > sOut) continue;
      if (valid[(y + wy0) * W + x + wx0] < 0.3) continue;
      aIdx.push(y * ww + x);
    }
  }
  if (aIdx.length < 8) return null;
  const lumLow = new Float32Array(aIdx.length);
  for (let k = 0; k < aIdx.length; k++) { const i = aIdx[k]; lumLow[k] = LUMA_R * S.lr[i] + LUMA_G * S.lg[i] + LUMA_B * S.lb[i]; }
  const ls = robustStats(lumLow, aIdx.length, 0.5);
  const tol = 3 * ls.sigma + 2;

  const NS = Math.max(8, Math.min(32, Math.round((2 * Math.PI * sIn) / 3)));
  const cnt = new Float64Array(NS), sx = new Float64Array(NS), sy = new Float64Array(NS);
  const sr = new Float64Array(NS), sg = new Float64Array(NS), sb = new Float64Array(NS);
  let eAnn = 0, nIn = 0;
  for (let k = 0; k < aIdx.length; k++) {
    if (Math.abs(lumLow[k] - ls.med) > tol) continue;
    const i = aIdx[k], x = i % ww, y = (i / ww) | 0;
    const dx = x - lcx, dy = y - lcy;
    let s = Math.floor(((Math.atan2(dy, dx) + Math.PI) / (2 * Math.PI)) * NS);
    if (s >= NS) s = NS - 1;
    cnt[s]++; sx[s] += dx; sy[s] += dy; sr[s] += S.lr[i]; sg[s] += S.lg[i]; sb[s] += S.lb[i];
    const by = LUMA_R * S.br[i] + LUMA_G * S.bg[i] + LUMA_B * S.bb[i];
    eAnn += by * by; nIn++;
  }
  if (nIn < 6) return null;
  eAnn /= nIn;
  const px: number[] = [], py: number[] = [], pw: number[] = [], vr: number[] = [], vg: number[] = [], vb: number[] = [];
  for (let s = 0; s < NS; s++) {
    if (cnt[s] === 0) continue;
    px.push(sx[s] / cnt[s]); py.push(sy[s] / cnt[s]); pw.push(cnt[s]);
    vr.push(sr[s] / cnt[s]); vg.push(sg[s] / cnt[s]); vb.push(sb[s] / cnt[s]);
  }
  const M = px.length;
  const meanOf = (v: number[]) => { let a = 0, t = 0; for (let i = 0; i < M; i++) { a += v[i] * pw[i]; t += pw[i]; } return a / t; };
  const planeR = (M >= 4 && fitPlane(px, py, vr, pw)) || [meanOf(vr), 0, 0];
  const planeG = (M >= 4 && fitPlane(px, py, vg, pw)) || [meanOf(vg), 0, 0];
  const planeB = (M >= 4 && fitPlane(px, py, vb, pw)) || [meanOf(vb), 0, 0];
  const resR = new Float64Array(M), resG = new Float64Array(M), resB = new Float64Array(M);
  for (let s = 0; s < M; s++) {
    resR[s] = vr[s] - (planeR[0] + planeR[1] * px[s] + planeR[2] * py[s]);
    resG[s] = vg[s] - (planeG[0] + planeG[1] * px[s] + planeG[2] * py[s]);
    resB[s] = vb[s] - (planeB[0] + planeB[1] * px[s] + planeB[2] * py[s]);
  }
  const baseY = LUMA_R * planeR[0] + LUMA_G * planeG[0] + LUMA_B * planeB[0];

  // ---- Donor search --------------------------------------------------------------------
  const pick = (validMin: number, useAvoid: boolean) => {
    let best: { ox: number; oy: number; br: Float32Array; bg: Float32Array; bb: Float32Array; e: number } | null = null;
    let bestCost = Infinity;
    const step = Math.max(1, Math.floor(outer / 4));
    for (let ringI = 0; ringI < 2; ringI++) {
      const dist = ringI === 0 ? 2 * outer + 1 : 3 * outer + 2;
      for (let a = 0; a < 12; a++) {
        const ang = ((a + ringI * 0.5) * Math.PI) / 6;
        const ox = Math.round(Math.cos(ang) * dist), oy = Math.round(Math.sin(ang) * dist);
        if (wx0 + ox < 0 || wy0 + oy < 0 || wx1 + ox > W || wy1 + oy > H) continue;
        let ok = true;
        for (let dy = -outer; dy <= outer && ok; dy += step) {
          for (let dx = -outer; dx <= outer; dx += step) {
            if (dx * dx + dy * dy > outer * outer) continue;
            const X = Math.round(cx + ox + dx), Y = Math.round(cy + oy + dy);
            if (X < 0 || Y < 0 || X >= W || Y >= H) { ok = false; break; }
            const i = Y * W + X;
            if (valid[i] < validMin || (useAvoid && avoid && avoid[i])) { ok = false; break; }
          }
        }
        if (!ok) continue;
        const dw = extractWindow(src, wx0 + ox, wy0 + oy, wx1 + ox, wy1 + oy);
        const D = split(dw, sd);
        let e = 0, m = 0, cnt2 = 0;
        for (let y = 0; y < wh; y++) {
          for (let x = 0; x < ww; x++) {
            if (Math.hypot(x - lcx, y - lcy) > outer) continue;
            const i = y * ww + x;
            const by = LUMA_R * D.br[i] + LUMA_G * D.bg[i] + LUMA_B * D.bb[i];
            e += by * by; m += LUMA_R * D.lr[i] + LUMA_G * D.lg[i] + LUMA_B * D.lb[i]; cnt2++;
          }
        }
        if (cnt2 === 0) continue;
        e /= cnt2; m /= cnt2;
        const cost = Math.abs(Math.log((e + 0.05) / (eAnn + 0.05)))
          + (0.6 * Math.abs(m - baseY)) / Math.max(8, 0.1 * baseY)
          + 0.05 * (dist / outer);
        if (cost < bestCost) { bestCost = cost; best = { ox, oy, br: D.br, bg: D.bg, bb: D.bb, e }; }
      }
    }
    return best;
  };
  const donor = pick(0.6, true) ?? pick(0.6, false) ?? pick(0.2, false);
  const gain = donor ? Math.min(1.4, Math.max(0.6, Math.sqrt((eAnn + 0.05) / (donor.e + 0.05)))) : 0;

  // ---- Compose -------------------------------------------------------------------------
  const px0 = Math.max(0, Math.floor(cx - outer) - wx0), py0 = Math.max(0, Math.floor(cy - outer) - wy0);
  const px1 = Math.min(ww, Math.ceil(cx + outer) + 1 - wx0), py1 = Math.min(wh, Math.ceil(cy + outer) + 1 - wy0);
  const pw2 = Math.max(0, px1 - px0), ph2 = Math.max(0, py1 - py0);
  const value = new Float32Array(pw2 * ph2 * 3);
  const active = new Uint8Array(pw2 * ph2);
  for (let y = py0; y < py1; y++) {
    for (let x = px0; x < px1; x++) {
      const dx = x - lcx, dy = y - lcy;
      const d = Math.hypot(dx, dy);
      if (d >= outer) continue;
      const wgt = d <= rc ? 1 : 0.5 + 0.5 * Math.cos((Math.PI * (d - rc)) / fe);
      // Shepard interpolation of annulus residuals (power 2).
      let ws = 0, ar = 0, ag = 0, ab = 0;
      for (let s = 0; s < M; s++) {
        const ddx = dx - px[s], ddy = dy - py[s];
        const k = pw[s] / (ddx * ddx + ddy * ddy + 0.25);
        ws += k; ar += k * resR[s]; ag += k * resG[s]; ab += k * resB[s];
      }
      const baseR = planeR[0] + planeR[1] * dx + planeR[2] * dy + ar / ws;
      const baseG = planeG[0] + planeG[1] * dx + planeG[2] * dy + ag / ws;
      const baseB = planeB[0] + planeB[1] * dx + planeB[2] * dy + ab / ws;
      const i = y * ww + x;
      const norm = 1 / Math.sqrt(wgt * wgt + (1 - wgt) * (1 - wgt));
      const dR = donor ? donor.br[i] * gain : 0, dG = donor ? donor.bg[i] * gain : 0, dB = donor ? donor.bb[i] * gain : 0;
      const o = (y - py0) * pw2 + (x - px0);
      value[o * 3] = wgt * baseR + (1 - wgt) * S.lr[i] + (wgt * dR + (1 - wgt) * S.br[i]) * norm;
      value[o * 3 + 1] = wgt * baseG + (1 - wgt) * S.lg[i] + (wgt * dG + (1 - wgt) * S.bg[i]) * norm;
      value[o * 3 + 2] = wgt * baseB + (1 - wgt) * S.lb[i] + (wgt * dB + (1 - wgt) * S.bb[i]) * norm;
      active[o] = 1;
    }
  }
  return { x0: wx0 + px0, y0: wy0 + py0, w: pw2, h: ph2, value, active };
}

/** Write a patch into planes, optionally gated per texel by a 0..1 weight map (same size as planes). */
export function applyPatch(planes: Planes, patch: SpotPatch, gate?: Float32Array | null): void {
  const W = planes.w;
  for (let y = 0; y < patch.h; y++) {
    for (let x = 0; x < patch.w; x++) {
      const o = y * patch.w + x;
      if (!patch.active[o]) continue;
      const i = (y + patch.y0) * W + x + patch.x0;
      const g = gate ? Math.min(1, gate[i]) : 1;
      if (g <= 0) continue;
      planes.r[i] += (patch.value[o * 3] - planes.r[i]) * g;
      planes.g[i] += (patch.value[o * 3 + 1] - planes.g[i]) * g;
      planes.b[i] += (patch.value[o * 3 + 2] - planes.b[i]) * g;
    }
  }
}
