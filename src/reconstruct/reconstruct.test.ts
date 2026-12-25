import { describe, expect, it } from 'vitest';
import type { CapturedView, ScanResult } from '../core/types';
import { TEXTURE_SIZE } from '../core/types';
import { LM } from '../core/landmarks';
import { CANONICAL_TRIANGLES, CANONICAL_UVS, VERTEX_COUNT } from '../data/canonicalFace';
import { hornSimilarity } from './align';
import { mulberry32 } from './math';
import { getTexelRaster } from './raster';
import { reconstruct, selectBakeViews } from './reconstruct';
import { createSampleFace, paintSampleTexture, sampleBlemishLocations } from './sampleFace';
import { alignedError, makeTrueFace, renderImage, renderLandmarks, uvPattern } from './testing/synth';

const W = 480, H = 640, S = 256;
const IDENTITY = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

function syntheticScan(poses: [number, number][], frontalIndex: number): ScanResult {
  const face = makeTrueFace();
  const rand = mulberry32(2024);
  const views: CapturedView[] = poses.map(([yaw, pitch], k) => {
    const v = renderLandmarks(face, yaw, pitch, { width: W, height: H, pxPerCm: 26, noiseXYpx: 0.4, noiseZpx: 6, rand });
    return {
      id: `v${k}`, image: renderImage(face, v.sim, W, H, uvPattern), landmarks: v.landmarks, transform: IDENTITY,
      yawDeg: yaw, pitchDeg: pitch, rollDeg: 0, sharpness: 100 + 10 * k, brightness: 128, timestamp: k * 100,
    };
  });
  return { views, frontalIndex, source: 'scan' };
}

describe('reconstruct', () => {
  it('turns a synthetic scan into a metric, textured FaceModel', async () => {
    const poses: [number, number][] = [[-35, 0], [-20, 0], [0, 0], [20, 0], [35, 0], [0, 14], [0, -10]];
    const scan = syntheticScan(poses, 2);
    // A corrupted view (missing landmarks) must be ignored, not crash the pipeline.
    scan.views.push({ ...scan.views[0], id: 'broken', landmarks: new Float32Array(10) });
    const stages: string[] = [];
    const fractions: number[] = [];
    const model = await reconstruct(scan, (stage, f) => { stages.push(stage); fractions.push(f); }, { textureSize: S });

    expect(model.source).toBe('scan');
    expect(model.positions.length).toBe(VERTEX_COUNT * 3);
    expect(model.texture.width).toBe(S);
    expect(model.coverage.length).toBe(S * S);
    expect(model.frontal?.image).toBe(scan.views[2].image);
    expect(model.stats.viewsUsed).toBe(poses.length);
    expect(model.stats.yawRangeDeg[0]).toBeLessThan(-30);
    expect(model.stats.yawRangeDeg[1]).toBeGreaterThan(30);
    expect(model.stats.meanResidualCm).toBeGreaterThan(0);
    expect(model.stats.meanResidualCm).toBeLessThan(0.2);

    // Progress: all four stages in order, monotone, ending at 1.
    expect([...new Set(stages)]).toEqual(['Aligning views', 'Building 3D shape', 'Painting skin texture', 'Finishing']);
    for (let i = 1; i < fractions.length; i++) expect(fractions[i]).toBeGreaterThanOrEqual(fractions[i - 1]);
    expect(fractions[fractions.length - 1]).toBe(1);

    // Shape matches the synthetic truth after similarity alignment.
    const truth = makeTrueFace();
    const err = alignedError(model.positions, truth, (a, b) => hornSimilarity(a, b, new Float64Array(VERTEX_COUNT).fill(1)));
    expect(err).toBeLessThan(0.07);
    expect(Math.abs(model.positions[LM.noseBridgeTop * 3])).toBeLessThan(1e-4);

    // Texture matches the ground-truth UV pattern where well observed.
    const raster = getTexelRaster(CANONICAL_UVS, CANONICAL_TRIANGLES, S);
    let sum = 0, n = 0;
    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const i = y * S + x;
        if (raster.kind[i] !== 1 || model.coverage[i] < 100) continue;
        const c = uvPattern((x + 0.5) / S, 1 - (y + 0.5) / S);
        for (let ch = 0; ch < 3; ch++) sum += Math.abs(model.texture.data[i * 4 + ch] - c[ch]);
        n += 3;
      }
    }
    expect(n).toBeGreaterThan(3 * 5000);
    expect(sum / n).toBeLessThan(6);
  });

  it('works from a single photo', async () => {
    const scan = { ...syntheticScan([[0, 0]], 0), source: 'photo' as const };
    const model = await reconstruct(scan, undefined, { textureSize: S });
    expect(model.source).toBe('photo');
    expect(model.stats.viewsUsed).toBe(1);
    for (const v of model.positions) expect(Number.isFinite(v)).toBe(true);
  });

  it('keeps the graph refiner opt-in and returns a finite refined mesh', async () => {
    const scan = syntheticScan([[-35, 0], [-15, 0], [0, 0], [15, 0], [35, 0]], 2);
    const raw = await reconstruct(scan, undefined, { textureSize: 64, delight: false, sharpen: false });
    const refined = await reconstruct(scan, undefined, {
      textureSize: 64, delight: false, sharpen: false, counterfactualGraphRefiner: true,
    });
    let displacement = 0;
    for (let i = 0; i < raw.positions.length; i++) {
      expect(Number.isFinite(refined.positions[i])).toBe(true);
      displacement += Math.abs(refined.positions[i] - raw.positions[i]);
    }
    expect(displacement).toBeGreaterThan(0);
    expect(refined.texture.data.length).toBe(raw.texture.data.length);
  });

  it('rejects scans without usable views', async () => {
    await expect(reconstruct({ views: [], frontalIndex: 0, source: 'scan' })).rejects.toThrow();
  });

  it('selects a pose-diverse subset of views for baking, reference first', () => {
    const poses = Array.from({ length: 30 }, (_, i) => ({ yawDeg: -40 + (80 * i) / 29, pitchDeg: 0 }));
    const q = poses.map(() => 1);
    const sel = selectBakeViews(poses, q, 15, 6);
    expect(sel[0]).toBe(15);
    expect(new Set(sel).size).toBe(6);
    const yaws = sel.map((i) => poses[i].yawDeg);
    expect(Math.min(...yaws)).toBeLessThan(-30);
    expect(Math.max(...yaws)).toBeGreaterThan(30);
  });
});

describe('createSampleFace', () => {
  it('is a deterministic, clean demo model with independent copies', () => {
    const a = createSampleFace(), b = createSampleFace();
    expect(a.source).toBe('sample');
    expect(a.frontal).toBeUndefined();
    expect(a.texture.width).toBe(TEXTURE_SIZE);
    expect(a.positions).toEqual(b.positions);
    expect(a.texture.data).toEqual(b.texture.data);
    a.texture.data[0] = 1;
    expect(b.texture.data[0]).not.toBe(1);
    // Symmetric shape centred on the nose bridge.
    expect(Math.abs(a.positions[LM.noseBridgeTop * 3])).toBeLessThan(1e-5);
    expect(a.positions[LM.eyeOuterLeft * 3]).toBeCloseTo(-a.positions[LM.eyeOuterRight * 3], 4);
  });

  it('paints believable skin, lips and visible blemishes', () => {
    const size = 512;
    const { texture, coverage } = paintSampleTexture(size);
    const px = (u: number, v: number): number[] => {
      const x = Math.floor(u * size), y = Math.floor((1 - v) * size), i = (y * size + x) * 4;
      return [texture.data[i], texture.data[i + 1], texture.data[i + 2]];
    };
    const uv = (lm: number): [number, number] => [CANONICAL_UVS[lm * 2], CANONICAL_UVS[lm * 2 + 1]];
    // Forehead skin: warm medium tone (R > G > B, mid luminance).
    const skin = px(...uv(LM.forehead));
    expect(skin[0]).toBeGreaterThan(skin[1]);
    expect(skin[1]).toBeGreaterThan(skin[2]);
    expect(skin[0]).toBeGreaterThan(160);
    expect(skin[0]).toBeLessThan(235);
    // Lips (between upper lip top and inner upper lip) are redder than skin.
    const [ua, va] = uv(LM.upperLipTop), [ub, vb] = uv(LM.upperLipInner);
    const lip = px((ua + ub) / 2, (va + vb) / 2);
    expect(lip[0] / lip[1]).toBeGreaterThan(skin[0] / skin[1] + 0.2);
    // Every painted blemish is redder than the skin ring around it.
    const spots = sampleBlemishLocations(size);
    expect(spots.length).toBeGreaterThanOrEqual(8);
    for (const s of spots) {
      const at = (x: number, y: number): number => {
        const i = (Math.round(y) * size + Math.round(x)) * 4;
        return texture.data[i] / Math.max(1, texture.data[i + 1]);
      };
      const ring = (at(s.x + 3 * s.radius, s.y) + at(s.x - 3 * s.radius, s.y) + at(s.x, s.y + 3 * s.radius) + at(s.x, s.y - 3 * s.radius)) / 4;
      expect(at(s.x, s.y)).toBeGreaterThan(ring + 0.04);
    }
    // Coverage marks the mesh area as fully known.
    let covered = 0;
    for (const c of coverage) if (c === 255) covered++;
    expect(covered / coverage.length).toBeGreaterThan(0.4);
  });
});
