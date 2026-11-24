import { describe, expect, it } from 'vitest';
import { createImage } from '../core/image';
import { CANONICAL_UVS } from '../data/canonicalFace';
import { buildSkinMask } from '../skin/mask';
import { delightTexture } from './delight';

const N = 512;

/** Flat skin albedo with fine noise, lit by a strong left-to-right gradient. */
function litTexture(): { img: ReturnType<typeof createImage>; fine: Float32Array } {
  const img = createImage(N, N, [0, 0, 0, 255]);
  const fine = new Float32Array(N * N);
  let s = 12345;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    s = (s * 1103515245 + 12345) >>> 0;
    const n = ((s >>> 8) % 1000) / 1000 - 0.5;
    const shade = 0.6 + 0.8 * (x / N); // 0.6 .. 1.4
    const i = y * N + x;
    fine[i] = n;
    img.data[i * 4] = (190 + n * 12) * shade * 0.8;
    img.data[i * 4 + 1] = (150 + n * 12) * shade * 0.8;
    img.data[i * 4 + 2] = (125 + n * 12) * shade * 0.8;
  }
  return { img, fine };
}

function sideMeans(img: ReturnType<typeof createImage>, weight: Float32Array): [number, number] {
  let l = 0, ln = 0, r = 0, rn = 0;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const i = y * N + x;
    if (weight[i] < 0.9) continue;
    const L = img.data[i * 4 + 1];
    if (x < N * 0.4) { l += L; ln++; } else if (x > N * 0.6) { r += L; rn++; }
  }
  return [l / ln, r / rn];
}

describe('delightTexture', () => {
  it('flattens a strong lighting gradient across the skin', () => {
    const { img } = litTexture();
    const mask = buildSkinMask({ uvs: CANONICAL_UVS, width: N, height: N });
    const [l0, r0] = sideMeans(img, mask.weight);
    const out = delightTexture(img, CANONICAL_UVS, null, { strength: 0.6 }).texture;
    const [l1, r1] = sideMeans(out, mask.weight);
    expect(r0 / l0).toBeGreaterThan(1.5);
    expect(r1 / l1).toBeLessThan(1 + (r0 / l0 - 1) * 0.65);
  });

  it('keeps fine detail and colour ratios', () => {
    const { img } = litTexture();
    const out = delightTexture(img, CANONICAL_UVS, null, { strength: 0.6 }).texture;
    // R/G ratio of skin unchanged (luma-only gain).
    const i = (N / 2 * N + N / 2) * 4;
    expect(out.data[i] / out.data[i + 1]).toBeCloseTo(img.data[i] / img.data[i + 1], 1);
    // Local contrast between neighbours survives.
    const j = i + 4;
    const before = Math.abs(img.data[i + 1] - img.data[j + 1]);
    const after = Math.abs(out.data[i + 1] - out.data[j + 1]);
    expect(after).toBeGreaterThan(before * 0.6);
  });

  it('is a no-op at strength 0', () => {
    const { img } = litTexture();
    const out = delightTexture(img, CANONICAL_UVS, null, { strength: 0 }).texture;
    expect(out.data).toEqual(img.data);
  });
});
