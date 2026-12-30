import { describe, expect, it } from 'vitest';
import { estimateSh9Normals, scorePhotoConsistency, type CanonicalRgbSet } from '../rgbNormalCues';

function synthetic(width = 64, height = 64): CanonicalRgbSet {
  const viewCount = 5;
  const pixels = width * height;
  const rgb = new Float32Array(viewCount * pixels * 3);
  const valid = new Uint8Array(viewCount * pixels).fill(1);
  for (let view = 0; view < viewCount; view += 1) {
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const p = y * width + x;
        const n = Math.hypot((x / width - 0.5) * 0.3, (y / height - 0.5) * 0.25, 1);
        const nx = (x / width - 0.5) * 0.3 / n;
        const ny = (y / height - 0.5) * 0.25 / n;
        const nz = 1 / n;
        const lx = [0.3, -0.2, 0.1, -0.35, 0.2][view];
        const ly = [-0.1, 0.25, -0.3, 0.1, 0.2][view];
        const shade = Math.max(0.15, 0.52 + lx * nx + ly * ny + 0.22 * nz);
        const i = (view * pixels + p) * 3;
        rgb[i] = shade * 0.98; rgb[i + 1] = shade; rgb[i + 2] = shade * 0.95;
      }
    }
  }
  return { width, height, viewCount, rgb, valid };
}

describe('RGB photometric cues', () => {
  it('scores cross-view chromaticity and flags a local colour outlier', () => {
    const input = synthetic(8, 8);
    const p = 3 * input.width + 4;
    const i = (4 * input.width * input.height + p) * 3;
    input.rgb[i] = 1; input.rgb[i + 1] = 0.02; input.rgb[i + 2] = 0.02;
    const result = scorePhotoConsistency(input);
    expect(result.perViewScore[4 * input.width * input.height + p]).toBeLessThan(result.consensus[p]);
    expect(result.viewQuality[4]).toBeLessThan(result.viewQuality[0]);
  });

  it('estimates finite SH9 lighting and keeps normals unit length', () => {
    const input = synthetic();
    const pixels = input.width * input.height;
    const initial = new Float32Array(pixels * 3);
    for (let p = 0; p < pixels; p += 1) { initial[p * 3] = 0; initial[p * 3 + 1] = 0; initial[p * 3 + 2] = 1; }
    const result = estimateSh9Normals(input, initial);
    expect(result.lighting.length).toBe(input.viewCount * 9);
    expect(result.validPixels.reduce((sum, value) => sum + value, 0)).toBe(pixels);
    expect(Array.from(result.normals).every(Number.isFinite)).toBe(true);
    for (let p = 0; p < pixels; p += 97) expect(Math.hypot(...result.normals.slice(p * 3, p * 3 + 3))).toBeCloseTo(1, 4);
  });

  it('runs the full 64x64 five-view pass below 5 ms per set after warmup', () => {
    const input = synthetic();
    const pixels = input.width * input.height;
    const initial = new Float32Array(pixels * 3);
    for (let p = 0; p < pixels; p += 1) initial[p * 3 + 2] = 1;
    for (let i = 0; i < 30; i += 1) { scorePhotoConsistency(input); estimateSh9Normals(input, initial); }
    const iterations = 50;
    const start = performance.now();
    for (let i = 0; i < iterations; i += 1) { scorePhotoConsistency(input); estimateSh9Normals(input, initial); }
    expect((performance.now() - start) / iterations).toBeLessThan(5);
  });
});
