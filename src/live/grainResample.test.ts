/**
 * Grain-preserving resampling (the mirror's fragment shader, note 82): a bilinear read between texels blends up to four camera pixels,
 * which removes the sensor grain and the finest skin texture in every moved region (waxy skin next to untouched skin). The shader boosts
 * the fine detail by g = k y / (1 - 0.64 y), y = 1 / sqrt(sum of squared bilinear weights) - 1. This is a CPU twin of that code on a noisy image.
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { LIVE_TUNING } from './LiveMirror';

const N = 160;
function noiseImage(sigma: number, seed = 3): Float64Array {
  let s = seed;
  const u = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return (s + 0.5) / 4294967296; };
  const img = new Float64Array(N * N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) img[y * N + x] = 120 + 30 * Math.sin(x / 17) * Math.cos(y / 23) + Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u()) * sigma;
  return img;
}
const bilinear = (img: Float64Array, x: number, y: number) => {
  const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
  const at = (a: number, b: number) => img[Math.min(N - 1, Math.max(0, b)) * N + Math.min(N - 1, Math.max(0, a))];
  return (1 - fx) * (1 - fy) * at(x0, y0) + fx * (1 - fy) * at(x0 + 1, y0) + (1 - fx) * fy * at(x0, y0 + 1) + fx * fy * at(x0 + 1, y0 + 1);
};
/** One output pixel as the shader computes it, reading the source at (x, y) in texel units (texel centres at integers). */
function shade(img: Float64Array, x: number, y: number, k: number): number {
  const c = bilinear(img, x, y);
  const fx = x - Math.floor(x), fy = y - Math.floor(y);
  const qx = (1 - fx) ** 2 + fx ** 2, qy = (1 - fy) ** 2 + fy ** 2;
  const yy = 1 / Math.sqrt(Math.max(qx * qy, 0.25)) - 1;
  const g = (k * yy) / (1 - 0.64 * yy);
  if (g <= 0.01) return c;
  const blur = 0.25 * (bilinear(img, x + 1, y) + bilinear(img, x - 1, y) + bilinear(img, x, y + 1) + bilinear(img, x, y - 1));
  return c + (c - blur) * g;
}
const hf = (img: Float64Array) => {
  let e = 0, n = 0;
  for (let y = 4; y < N - 4; y++) for (let x = 4; x < N - 4; x++) { const i = y * N + x; const h = img[i] - 0.25 * (img[i - 1] + img[i + 1] + img[i - N] + img[i + N]); e += h * h; n++; }
  return e / n;
};
function resample(img: Float64Array, dx: number, dy: number, k: number): Float64Array {
  const out = new Float64Array(N * N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) out[y * N + x] = shade(img, x + dx, y + dy, k);
  return out;
}

describe('grain-preserving resampling (CPU twin of the mirror shader)', () => {
  it('the shader carries the formula and the tuned strength', () => {
    const src = readFileSync(join(__dirname, 'LiveMirror.tsx'), 'utf8');
    expect(src).toContain('inversesqrt(max(q.x * q.y, 0.25)) - 1.0');
    expect(src).toContain('uSharpen * y / (1.0 - 0.64 * y)');
    expect(LIVE_TUNING.sharpen).toBe(1);
    // Frequency separation in the Smooth retouch: the finest layer is laid back on top of the smoothed skin.
    expect(src).toContain('fine * (uSmooth * vSkin * uGrainKeep)');
    expect(LIVE_TUNING.grainKeep).toBe(0.4);
  });
  it('a read on texel centres (the untouched frame) is left exactly as it is', () => {
    const img = noiseImage(4);
    const out = resample(img, 0, 0, LIVE_TUNING.sharpen);
    for (let i = 0; i < out.length; i += 97) expect(out[i]).toBeCloseTo(img[i], 9);
  });
  it('moved reads keep the camera grain: plain bilinear loses half or more of it', () => {
    for (const sigma of [2, 4, 8]) {
      const img = noiseImage(sigma), ref = hf(img);
      for (const [dx, dy] of [[0.25, 0], [0.5, 0], [0.5, 0.5], [0.3, 0.7]]) {
        const plain = hf(resample(img, dx, dy, 0)) / ref, kept = hf(resample(img, dx, dy, LIVE_TUNING.sharpen)) / ref;
        if (dx === 0.5 && dy === 0.5) expect(plain, `sigma ${sigma}`).toBeLessThan(0.3);
        expect(plain).toBeLessThan(0.75);
        expect(kept, `sigma ${sigma} offset ${dx},${dy}`).toBeGreaterThan(0.8);
        expect(kept, `sigma ${sigma} offset ${dx},${dy}`).toBeLessThan(1.35);
      }
    }
  });
});
