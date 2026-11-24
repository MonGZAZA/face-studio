import { describe, expect, it } from 'vitest';
import { createImage } from '../core/image';
import { CANONICAL_UVS } from '../data/canonicalFace';
import { createEyelidCrease } from './eyelid';
import { uvToTexel } from './uv';

const N = 512;
const lum = (img: ReturnType<typeof createImage>, x: number, y: number) => img.data[(Math.round(y) * N + Math.round(x)) * 4 + 1];

describe('double-eyelid crease', () => {
  it('draws a darker line above the upper lid, more at higher strength, nothing far away', () => {
    const crease = createEyelidCrease(CANONICAL_UVS, N, N);
    const base = () => createImage(N, N, [200, 160, 140, 255]);
    const lo = base(), hi = base();
    crease.apply(lo, 0.3);
    crease.apply(hi, 1);
    // Column through the middle of the left upper lid (landmark 386), scanning upward from the lash line.
    const lid = uvToTexel(CANONICAL_UVS[386 * 2], CANONICAL_UVS[386 * 2 + 1], N);
    let minLo = 255, minHi = 255, yHi = 0;
    for (let dy = 1; dy < 30; dy++) {
      const a = lum(lo, lid.x, lid.y - dy), b = lum(hi, lid.x, lid.y - dy);
      minLo = Math.min(minLo, a);
      if (b < minHi) { minHi = b; yHi = dy; }
    }
    expect(minHi).toBeLessThan(160 * 0.85);   // a clearly visible crease line
    expect(minHi).toBeLessThan(minLo);        // stronger at higher strength
    expect(yHi).toBeGreaterThan(2);           // above the lash line, not on it
    // Far from the eyes (chin, forehead) nothing changes.
    for (const i of [152, 10, 1]) {
      const p = uvToTexel(CANONICAL_UVS[i * 2], CANONICAL_UVS[i * 2 + 1], N);
      expect(lum(hi, p.x, p.y)).toBe(160);
    }
  });

  it('is a no-op at strength 0', () => {
    const img = createImage(N, N, [200, 160, 140, 255]);
    const before = new Uint8ClampedArray(img.data);
    createEyelidCrease(CANONICAL_UVS, N, N).apply(img, 0);
    expect(img.data).toEqual(before);
  });
});
