import { describe, expect, it } from 'vitest';
import { CANONICAL_UVS } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { buildSkinMask } from './mask';
import { texelRadiusToUv, texelToUv, uvRadiusToTexels, uvToTexel } from './uv';
import { gaussianBlur, robustStats } from './filters';
import { convexHull, fillPolygon } from './geometry';

const S = 512; // masks are resolution independent; 512 keeps these tests fast

function lmTexel(i: number, size = S) {
  return uvToTexel(CANONICAL_UVS[i * 2], CANONICAL_UVS[i * 2 + 1], size, size);
}
function mid(a: number, b: number) {
  const p = lmTexel(a), q = lmTexel(b);
  return { x: (p.x + q.x) / 2, y: (p.y + q.y) / 2 };
}
function centroid(idx: readonly number[]) {
  let x = 0, y = 0;
  for (const i of idx) { const p = lmTexel(i); x += p.x; y += p.y; }
  return { x: x / idx.length, y: y / idx.length };
}
const at = (plane: ArrayLike<number>, p: { x: number; y: number }, size = S) => plane[Math.round(p.y) * size + Math.round(p.x)];

describe('uv helpers', () => {
  it('maps texel centres to UVs with row 0 = v 1 and round-trips', () => {
    const t = uvToTexel(0.5 / 1024, 1 - 0.5 / 1024, 1024);
    expect(t.x).toBeCloseTo(0, 6);
    expect(t.y).toBeCloseTo(0, 6);
    for (const [u, v] of [[0.1, 0.9], [0.5, 0.5], [0.77, 0.03]]) {
      const p = uvToTexel(u, v, 1024);
      const back = texelToUv(p.x, p.y, 1024);
      expect(back.u).toBeCloseTo(u, 9);
      expect(back.v).toBeCloseTo(v, 9);
    }
    // Chin (small v) lands near the bottom rows.
    expect(lmTexel(LM.chin, 1024).y).toBeGreaterThan(lmTexel(LM.foreheadTop, 1024).y);
    expect(texelRadiusToUv(uvRadiusToTexels(0.01, 1024), 1024)).toBeCloseTo(0.01, 12);
  });
});

describe('buildSkinMask', () => {
  const mask = buildSkinMask({ uvs: CANONICAL_UVS, coverage: null, width: S, height: S });

  it('covers skin and excludes eyes, brows, lips, nostrils and the background', () => {
    expect(at(mask.weight, lmTexel(LM.cheekLeft))).toBeGreaterThan(0.99);
    expect(at(mask.weight, lmTexel(LM.cheekRight))).toBeGreaterThan(0.99);
    expect(at(mask.weight, lmTexel(LM.forehead))).toBeGreaterThan(0.99);
    expect(at(mask.weight, lmTexel(LM.chinFront[1]))).toBeGreaterThan(0.99);

    expect(at(mask.weight, mid(LM.eyeOuterLeft, LM.eyeInnerLeft))).toBe(0);
    expect(at(mask.weight, mid(LM.eyeOuterRight, LM.eyeInnerRight))).toBe(0);
    expect(at(mask.weight, centroid(LM.browLeft))).toBe(0);
    expect(at(mask.weight, centroid(LM.browRight))).toBe(0);
    expect(at(mask.weight, mid(LM.upperLipTop, LM.lowerLipBottom))).toBe(0);
    expect(at(mask.weight, lmTexel(LM.mouthCornerLeft))).toBe(0);
    expect(at(mask.weight, lmTexel(LM.nostrilLeft))).toBe(0);
    expect(at(mask.weight, lmTexel(LM.nostrilRight))).toBe(0);
    expect(at(mask.weight, { x: 3, y: 3 })).toBe(0);
    expect(at(mask.weight, { x: S - 4, y: S / 2 })).toBe(0);
  });

  it('is feathered (soft edges) and its bbox contains all support', () => {
    let soft = 0, full = 0;
    for (let i = 0; i < mask.weight.length; i++) {
      const w = mask.weight[i];
      if (w > 0.05 && w < 0.95) soft++;
      if (w >= 0.95) full++;
      if (w > 0) {
        const x = i % S, y = (i / S) | 0;
        expect(x >= mask.bbox.x0 && x < mask.bbox.x1 && y >= mask.bbox.y0 && y < mask.bbox.y1).toBe(true);
      }
    }
    expect(full).toBeGreaterThan(0.2 * S * S);
    expect(soft).toBeGreaterThan(0.01 * full);
    expect(soft).toBeLessThan(0.3 * full);
    expect(mask.iod).toBeGreaterThan(0.25 * S);
    expect(mask.iod).toBeLessThan(0.6 * S);
  });

  it('weights by coverage so unobserved (inpainted) texels are left alone', () => {
    const cov = new Uint8Array(S * S).fill(255);
    const c = lmTexel(LM.cheekLeft);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) if (Math.hypot(x - c.x, y - c.y) < 25) cov[y * S + x] = 0;
    const m2 = buildSkinMask({ uvs: CANONICAL_UVS, coverage: cov, width: S, height: S });
    expect(at(m2.weight, c)).toBe(0);
    expect(at(m2.geometry, c)).toBeGreaterThan(0.99); // geometry ignores coverage (used by the heal brush)
    expect(at(m2.weight, lmTexel(LM.cheekRight))).toBeGreaterThan(0.99);
  });

  it('scales with texture resolution', () => {
    const big = buildSkinMask({ uvs: CANONICAL_UVS, coverage: null, width: 2 * S, height: 2 * S });
    expect(big.iod / mask.iod).toBeCloseTo(2, 1);
    let a = 0, b = 0;
    for (const w of mask.weight) a += w;
    for (const w of big.weight) b += w;
    expect(b / a).toBeGreaterThan(3.8);
    expect(b / a).toBeLessThan(4.2);
  });
});

describe('geometry + filters', () => {
  it('fillPolygon dilation grows a thin shape uniformly; convexHull drops interior points', () => {
    const t = new Uint8Array(40 * 40);
    fillPolygon(t, 40, 40, [10, 20, 30, 20], 1, 3); // segment as capsule
    expect(t[20 * 40 + 20]).toBe(1);
    expect(t[23 * 40 + 20]).toBe(1);
    expect(t[24 * 40 + 20]).toBe(0);
    expect(t[20 * 40 + 6]).toBe(0);
    const hull = convexHull([0, 0, 10, 0, 10, 10, 0, 10, 5, 5, 3, 7]);
    expect(hull.length).toBe(8);
  });

  it('gaussianBlur preserves the mean and matches the target variance (box path)', () => {
    const w = 101, h = 101, img = new Float32Array(w * h);
    img[50 * w + 50] = 1000;
    for (const sigma of [1.2, 4]) {
      const b = gaussianBlur(img, w, h, sigma);
      let s = 0, v = 0;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { s += b[y * w + x]; v += b[y * w + x] * ((x - 50) ** 2); }
      expect(s).toBeCloseTo(1000, 0);
      expect(Math.sqrt(v / s) / sigma).toBeGreaterThan(0.93);
      expect(Math.sqrt(v / s) / sigma).toBeLessThan(1.07);
    }
  });

  it('robustStats ignores outliers', () => {
    const vals = Array.from({ length: 1000 }, (_, i) => Math.sin(i * 12.9898) * 2);
    for (let i = 0; i < 50; i++) vals[i] = 500;
    const s = robustStats(vals);
    expect(Math.abs(s.med)).toBeLessThan(0.3);
    expect(s.sigma).toBeLessThan(3);
  });
});
