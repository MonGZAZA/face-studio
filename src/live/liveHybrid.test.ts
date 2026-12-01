import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { computeLiveWarp } from './liveWarp';
import { depthToNdc, FAR_Z, fillGain, scanLumaPerVertex, stretchFill } from './liveHybrid';

describe('hybrid 3D: depth', () => {
  it('nearer surface gets a smaller NDC z, the background and band sit behind everything', () => {
    const z = depthToNdc([0, 3, -3, 0], 4, 6);
    expect(z[1]).toBeLessThan(z[0]);          // depth +3 cm (nearer) -> in front
    expect(z[2]).toBeGreaterThan(z[0]);
    expect(z[4]).toBeCloseTo(FAR_Z, 5); expect(z[5]).toBeCloseTo(FAR_Z, 5);
    for (let i = 0; i < 4; i++) expect(z[i]).toBeLessThan(FAR_Z);
  });

  it('is clamped, and computeLiveWarp reports the edited surface depth (a raised nose is nearer)', () => {
    expect(depthToNdc([0, 1000, -1000], 3, 3).every((v) => Math.abs(v) <= 0.85 + 1e-6)).toBe(true);
    const W = 1280, H = 720, S = 24;
    const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
    const edited = new Float32Array(base); edited[4 * 3 + 2] += 1; // nose tip +1 cm toward the camera
    const lm = new Float32Array(478 * 3);
    for (let i = 0; i < 468; i++) { lm[i * 3] = (W / 2 + S * base[i * 3]) / W; lm[i * 3 + 1] = (H / 2 - S * base[i * 3 + 1]) / H; lm[i * 3 + 2] = (-S * base[i * 3 + 2]) / W; }
    const a = computeLiveWarp(base, base, lm, W, H, CANONICAL_TRIANGLES);
    const b = computeLiveWarp(base, edited, lm, W, H, CANONICAL_TRIANGLES);
    expect(b.depth[4]).toBeLessThan(a.depth[4] - 0.03);
    expect(b.depth.length).toBe(b.vertexCount);
    expect(b.depth[b.vertexCount - 1]).toBeCloseTo(FAR_Z, 5);
  });
});

describe('hybrid 3D: stretch fill', () => {
  // One front-facing triangle (area 100 px^2 in the camera) drawn at different sizes.
  const tri = (scale: number) => ({
    srcX: [0, 20, 0], srcY: [0, 0, 10], dstX: [0, 20 * scale, 0], dstY: [0, 0, 10 * scale],
    faceTris: [0, 1, 2], vertexCount: 3,
  });
  it('does nothing for an unchanged or slightly changed triangle', () => {
    expect([...stretchFill(tri(1))]).toEqual([0, 0, 0]);
    expect(Math.max(...stretchFill(tri(1.1)))).toBe(0);
  });
  it('blends in the scan where a triangle is stretched to several times its camera area', () => {
    expect(Math.max(...stretchFill(tri(1.8)))).toBeGreaterThan(0.5); // 3.2x the area
    expect(Math.min(...stretchFill(tri(3)))).toBe(1);                // 9x
  });
  it('fills a triangle that was edge-on in the camera and the edit turns toward it', () => {
    const f = stretchFill({ srcX: [0, 20, 0], srcY: [0, 0, 0.01], dstX: [0, 20, 0], dstY: [0, 0, 10], faceTris: [0, 1, 2], vertexCount: 3 });
    expect(Math.min(...f)).toBe(1);
  });
  it('ignores shrinking triangles and ones too small to see', () => {
    expect(Math.max(...stretchFill(tri(0.5)))).toBe(0);
    const tiny = { srcX: [0, 1, 0], srcY: [0, 0, 1], dstX: [0, 2, 0], dstY: [0, 0, 2], faceTris: [0, 1, 2], vertexCount: 3 };
    expect(Math.max(...stretchFill(tiny))).toBe(0);
  });
});

describe('hybrid 3D: matching the scan to the live brightness', () => {
  it('reads the scan luminance at each vertex UV (v is flipped, like the renderer)', () => {
    const w = 4, h = 4, data = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const v = y < 2 ? 200 : 40; data.set([v, v, v, 255], (y * w + x) * 4); }
    // uv (0.5, 0.9) -> row (1-0.9)*3 = 0.3 -> top half (bright); uv (0.5, 0.1) -> bottom half (dark)
    const l = scanLumaPerVertex({ width: w, height: h, data }, [0.5, 0.9, 0.5, 0.1], 2, 0);
    expect(l[0]).toBeCloseTo(200 / 255, 2); expect(l[1]).toBeCloseTo(40 / 255, 2);
  });
  it('gain = live / scan where the fill is used, 1 elsewhere, and clamped', () => {
    const g = fillGain([0.8, 0, 1], [10, 20, 30], [10, 20, 30], [0.5, 0.5, 0.05], () => 0.25, 3);
    expect(g[0]).toBeCloseTo(0.5, 2);   // live darker than the scan: darken the scan fill
    expect(g[1]).toBe(1);               // not used
    expect(g[2]).toBeCloseTo(1.8, 5);             // clamped
  });
});
