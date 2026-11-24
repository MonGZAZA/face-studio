import { describe, expect, it } from 'vitest';
import { CANONICAL_TRIANGLES, CANONICAL_UVS } from '../data/canonicalFace';
import { bakeTexture, type BakeView } from './bake';
import { pushPullFill } from './inpaint';
import { mulberry32 } from './math';
import { getTexelRaster } from './raster';
import { makeTrueFace, renderImage, renderLandmarks, uvPattern } from './testing/synth';

const S = 256;
const W = 480, H = 640;

function makeBakeViews(gains: [number, number, number][], poses: [number, number][]): BakeView[] {
  const face = makeTrueFace();
  const rand = mulberry32(42);
  return poses.map(([yaw, pitch], k) => {
    const v = renderLandmarks(face, yaw, pitch, { width: W, height: H, pxPerCm: 26, noiseXYpx: 0, noiseZpx: 0, rand, hallucinate: false });
    return { image: renderImage(face, v.sim, W, H, uvPattern, gains[k]), landmarks: v.landmarks, sim: v.sim };
  });
}

/** Mean absolute colour error vs the ground-truth pattern over texels selected by `pick`. */
function patternError(tex: { data: Uint8ClampedArray }, pick: (x: number, y: number, i: number) => boolean): { err: number; n: number } {
  let s = 0, n = 0;
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const i = y * S + x;
      if (!pick(x, y, i)) continue;
      const c = uvPattern((x + 0.5) / S, 1 - (y + 0.5) / S);
      s += Math.abs(tex.data[i * 4] - c[0]) + Math.abs(tex.data[i * 4 + 1] - c[1]) + Math.abs(tex.data[i * 4 + 2] - c[2]);
      n += 3;
    }
  }
  return { err: n ? s / n : 0, n };
}

describe('pushPullFill', () => {
  it('keeps known pixels and fills holes smoothly without black', () => {
    const n = 64 * 64;
    const r = new Float32Array(n), g = new Float32Array(n), b = new Float32Array(n), w = new Float32Array(n);
    const rand = mulberry32(1);
    for (let i = 0; i < n; i++) {
      if (rand() < 0.15) { r[i] = 200; g[i] = 150; b[i] = 100; w[i] = 1; }
    }
    pushPullFill([r, g, b], w, 64, 64);
    for (let i = 0; i < n; i++) {
      expect(Math.abs(r[i] - 200)).toBeLessThan(1e-3);
      expect(Math.abs(b[i] - 100)).toBeLessThan(1e-3);
    }
  });
});

describe('texel raster', () => {
  it('covers the face UV area and pads beyond edges', () => {
    const raster = getTexelRaster(CANONICAL_UVS, CANONICAL_TRIANGLES, S);
    let inside = 0, padding = 0;
    for (const k of raster.kind) { if (k === 1) inside++; else if (k === 2) padding++; }
    expect(inside / (S * S)).toBeGreaterThan(0.4);
    expect(padding).toBeGreaterThan(0);
    // Every entry's barycentrics sum to 1.
    for (let e = 0; e < raster.texels.length; e += 97) {
      expect(raster.bary[e * 3] + raster.bary[e * 3 + 1] + raster.bary[e * 3 + 2]).toBeCloseTo(1, 5);
    }
  });
});

describe('bakeTexture', () => {
  const poses: [number, number][] = [[0, 0], [-35, 0], [35, 0], [0, 15]];
  const gains: [number, number, number][] = [[1, 1, 1], [1.25, 1.2, 1.15], [0.8, 0.85, 0.9], [1.1, 1.0, 0.95]];
  const face = makeTrueFace();

  it('reconstructs the true UV texture from registered views with different exposures', async () => {
    const views = makeBakeViews(gains, poses);
    const progress: number[] = [];
    const res = await bakeTexture(face, CANONICAL_UVS, CANONICAL_TRIANGLES, views, { size: S, onProgress: (f) => progress.push(f) });
    const raster = getTexelRaster(CANONICAL_UVS, CANONICAL_TRIANGLES, S);

    expect(res.viewsUsed).toBe(4);
    expect(progress[progress.length - 1]).toBe(1);
    expect(res.texture.width).toBe(S);

    const centre = patternError(res.texture, (_x, _y, i) => raster.kind[i] === 1 && res.coverage[i] > 100);
    expect(centre.n).toBeGreaterThan(3 * 5000);
    expect(centre.err).toBeLessThan(4);

    // Exposure matching: the far sides are seen mainly by the brighter / darker yawed views.
    const side = (x: number, _y: number, i: number): boolean => raster.kind[i] === 1 && res.coverage[i] > 20 && (x < S * 0.2 || x > S * 0.8);
    const matched = patternError(res.texture, side);
    const raw = await bakeTexture(face, CANONICAL_UVS, CANONICAL_TRIANGLES, views, { size: S, matchExposure: false });
    const unmatched = patternError(raw.texture, side);
    expect(matched.n).toBeGreaterThan(300);
    expect(matched.err).toBeLessThan(8);
    expect(unmatched.err).toBeGreaterThan(matched.err * 1.5);
    expect(res.gains[1][0]).toBeCloseTo(1 / 1.25, 1);
    expect(res.gains[2][0]).toBeCloseTo(1 / 0.8, 1);
  });

  it('leaves no holes: every texel is filled with plausible colour', async () => {
    const views = makeBakeViews(gains, poses);
    const res = await bakeTexture(face, CANONICAL_UVS, CANONICAL_TRIANGLES, views, { size: S, yieldBetweenViews: false });
    let minLuma = 255, zeroCoverage = 0;
    for (let i = 0; i < S * S; i++) {
      const d = res.texture.data;
      expect(d[i * 4 + 3]).toBe(255);
      minLuma = Math.min(minLuma, 0.3 * d[i * 4] + 0.59 * d[i * 4 + 1] + 0.11 * d[i * 4 + 2]);
      if (res.coverage[i] === 0) zeroCoverage++;
    }
    expect(minLuma).toBeGreaterThan(40); // background is 40, the pattern is >= ~60: no holes, no background bleed
    expect(zeroCoverage).toBeGreaterThan(0); // corners of the UV square are never observed
    expect(res.coverage[Math.round((1 - 0.45) * S) * S + Math.round(0.5 * S)]).toBeGreaterThan(100); // nose
  });

  it('bakes 1024 x 1024 from several views in reasonable time', async () => {
    const views = makeBakeViews(gains, poses);
    const t0 = performance.now();
    const res = await bakeTexture(face, CANONICAL_UVS, CANONICAL_TRIANGLES, views, { size: 1024 });
    const ms = performance.now() - t0;
    expect(res.texture.data.length).toBe(1024 * 1024 * 4);
    expect(ms).toBeLessThan(15000);
    console.info(`[bake] 4 views @1024 in ${ms.toFixed(0)} ms (includes one-time raster build)`);
  }, 30000);
});
