import { describe, expect, it } from 'vitest';
import { cloneImage, createImage, type RGBAImage } from '../core/image';
import { CANONICAL_UVS } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { createSkinEffects } from './effects';
import { uvToTexel } from './uv';

const N = 512;
const at = (i: number) => uvToTexel(CANONICAL_UVS[i * 2], CANONICAL_UVS[i * 2 + 1], N);
const g = (img: RGBAImage, x: number, y: number) => img.data[(Math.round(y) * N + Math.round(x)) * 4 + 1];

/** Even skin with fine pore noise (seeded). */
function skin(): RGBAImage {
  const img = createImage(N, N, [0, 0, 0, 255]);
  let s = 7;
  for (let i = 0; i < N * N; i++) {
    s = (s * 1103515245 + 12345) >>> 0;
    const n = ((s >>> 9) % 9) - 4;
    img.data[i * 4] = 205 + n; img.data[i * 4 + 1] = 165 + n; img.data[i * 4 + 2] = 145 + n;
  }
  return img;
}

function darkenLine(img: RGBAImage, y: number, x0: number, x1: number, amt: number): void {
  for (let x = x0; x <= x1; x++) for (const dy of [-1, 0, 1]) {
    const k = dy === 0 ? 1 : 0.5, p = ((y + dy) * N + x) * 4;
    for (let c = 0; c < 3; c++) img.data[p + c] -= amt * k;
  }
}

describe('skin effects', () => {
  it('wrinkle smoothing lifts forehead lines but not a line on the cheek', () => {
    const img = skin();
    const fh = at(LM.forehead), cheek = at(LM.cheekLeft);
    darkenLine(img, Math.round(fh.y), Math.round(fh.x - 25), Math.round(fh.x + 25), 30);
    darkenLine(img, Math.round(cheek.y), Math.round(cheek.x - 10), Math.round(cheek.x + 10), 30);
    const fx = createSkinEffects(img, CANONICAL_UVS, null);
    const out = cloneImage(img);
    fx.apply(out, { wrinkles: 1 });
    const before = g(img, fh.x, fh.y), after = g(out, fh.x, fh.y);
    expect(after - before).toBeGreaterThan(15);              // the line is mostly gone
    expect(g(out, cheek.x, cheek.y)).toBe(g(img, cheek.x, cheek.y)); // outside the wrinkle zones: untouched
  });

  it('dark-spot fading lifts a brown patch toward the surrounding skin', () => {
    const img = skin();
    const c = at(LM.cheekLeft);
    for (let y = -5; y <= 5; y++) for (let x = -5; x <= 5; x++) {
      if (x * x + y * y > 25) continue;
      const p = ((Math.round(c.y) + y) * N + Math.round(c.x) + x) * 4;
      img.data[p] -= 35; img.data[p + 1] -= 35; img.data[p + 2] -= 30;
    }
    const fx = createSkinEffects(img, CANONICAL_UVS, null);
    const out = cloneImage(img);
    fx.apply(out, { pigment: 1 });
    const gap0 = 165 - g(img, c.x, c.y), gap1 = 165 - g(out, c.x, c.y);
    expect(gap1).toBeLessThan(gap0 * 0.5);
  });

  it('dimples darken a small spot beside each mouth corner only', () => {
    const img = skin();
    const fx = createSkinEffects(img, CANONICAL_UVS, null);
    const out = cloneImage(img);
    fx.apply(out, { dimples: 1 });
    const l = at(LM.mouthCornerLeft), r = at(LM.mouthCornerRight);
    const w = Math.hypot(l.x - r.x, l.y - r.y);
    const dl = { x: l.x + 0.2 * w, y: l.y + 0.06 * w }, dr = { x: r.x - 0.2 * w, y: r.y + 0.06 * w };
    expect(g(out, dl.x, dl.y)).toBeLessThan(g(img, dl.x, dl.y) - 15);
    expect(g(out, dr.x, dr.y)).toBeLessThan(g(img, dr.x, dr.y) - 15);
    const nose = at(LM.noseTip);
    expect(g(out, nose.x, nose.y)).toBe(g(img, nose.x, nose.y));
  });

  it('all strengths 0 change nothing', () => {
    const img = skin();
    const out = cloneImage(img);
    createSkinEffects(img, CANONICAL_UVS, null).apply(out, { wrinkles: 0, pigment: 0, dimples: 0 });
    expect(out.data).toEqual(img.data);
  });
});
