/**
 * End-to-end integration checks for the parts of the app that run without a browser:
 *
 *   A. sample path:  createSampleFace -> createEditEngine -> apply (presets, random sliders, free mode)
 *                    -> createSkinEngine -> render (auto skin, heal taps) -> skin runner fallback
 *   B. scan path:    synthetic multi-view ScanResult -> reconstruct (progress) -> createEditEngine
 *                    -> createSkinEngine -> createPhotoRenderer -> render (identity, edited, retouched)
 *
 * These mirror exactly what App.tsx and StudioScreen.tsx do, minus WebGL/canvas/MediaPipe.
 */
import { describe, expect, it } from 'vitest';
import type { CapturedView, EditParams, FaceModel, ScanResult, SkinParams } from './core/types';
import { TEXTURE_SIZE } from './core/types';
import { createImage, type RGBAImage } from './core/image';
import { LM } from './core/landmarks';
import { VERTEX_COUNT } from './data/canonicalFace';
import { createSampleFace } from './reconstruct';
import { reconstruct } from './reconstruct/reconstruct';
import { createEditEngine, NATURAL_FLOOR } from './edit';
import { createSkinEngine } from './skin';
import { createPhotoRenderer } from './photo';
import { createSkinRunner } from './studio/skinRunner';
import { mulberry32 } from './reconstruct/math';
import { makeTrueFace, renderImage, renderLandmarks } from './reconstruct/testing/synth';

const NEUTRAL_SKIN: SkinParams = { clearBlemishes: 0, smooth: 0, evenTone: 0, heals: [] };
const AUTO_SKIN: SkinParams = { clearBlemishes: 0.9, smooth: 0.35, evenTone: 0.3, heals: [] };
const IDENTITY = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

function allFinite(a: ArrayLike<number>): boolean {
  for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i])) return false;
  return true;
}

function maxDisplacementCm(a: Float32Array, b: Float32Array): number {
  let m = 0;
  for (let i = 0; i < a.length; i += 3) m = Math.max(m, Math.hypot(a[i] - b[i], a[i + 1] - b[i + 1], a[i + 2] - b[i + 2]));
  return m;
}

function countDiffPixels(a: RGBAImage, b: RGBAImage, tol = 2): number {
  let n = 0;
  for (let i = 0; i < a.data.length; i += 4) {
    if (Math.abs(a.data[i] - b.data[i]) > tol || Math.abs(a.data[i + 1] - b.data[i + 1]) > tol || Math.abs(a.data[i + 2] - b.data[i + 2]) > tol) n++;
  }
  return n;
}

function randomParams(ids: string[], rand: () => number, density = 0.4): EditParams {
  const p: EditParams = {};
  for (const id of ids) if (rand() < density) p[id] = rand() * 2 - 1;
  return p;
}

/** Checks every invariant the studio UI relies on for one apply() result. */
function expectSaneApply(model: FaceModel, ids: string[], params: EditParams, r: ReturnType<ReturnType<typeof createEditEngine>['apply']>, natural: boolean): void {
  expect(r.positions.length).toBe(VERTEX_COUNT * 3);
  expect(r.positions).not.toBe(model.positions);
  expect(allFinite(r.positions)).toBe(true);
  expect(r.naturalness).toBeGreaterThanOrEqual(0);
  expect(r.naturalness).toBeLessThanOrEqual(100);
  if (natural) expect(r.naturalness).toBeGreaterThanOrEqual(NATURAL_FLOOR - 0.5);
  for (const id of ids) {
    const e = r.effective[id];
    expect(Number.isFinite(e)).toBe(true);
    expect(Math.abs(e)).toBeLessThanOrEqual(1 + 1e-9);
    const req = params[id] ?? 0;
    // Constraints may only hold a control back, never push it further or flip it.
    expect(Math.abs(e)).toBeLessThanOrEqual(Math.abs(req) + 1e-6);
    if (Math.abs(e) > 1e-6) expect(Math.sign(e)).toBe(Math.sign(req));
  }
  // Even an all-out edit stays within plausible procedure ranges (well under 1.5 cm anywhere).
  expect(maxDisplacementCm(r.positions, model.positions)).toBeLessThan(1.5);
}

/** A skin-coloured UV texture with a few red "acne" dots, so the scan path exercises real skin work. */
function skinTexture(u: number, v: number): [number, number, number] {
  const base: [number, number, number] = [
    205 + 10 * Math.sin(9 * u) * Math.cos(7 * v),
    160 + 8 * Math.sin(11 * v),
    138 + 6 * Math.cos(13 * u),
  ];
  const spots: [number, number][] = [[0.3, 0.45], [0.7, 0.42], [0.42, 0.7], [0.6, 0.25]];
  for (const [su, sv] of spots) {
    const d2 = ((u - su) ** 2 + (v - sv) ** 2) / (0.008 ** 2);
    const w = Math.exp(-d2);
    base[0] += 15 * w; base[1] -= 45 * w; base[2] -= 35 * w;
  }
  return base;
}

function syntheticScan(): ScanResult {
  const W = 480, H = 640;
  const face = makeTrueFace();
  const rand = mulberry32(77);
  const poses: [number, number][] = [[0, 0], [-30, 0], [-15, 0], [15, 0], [30, 0], [0, 12], [0, -10]];
  const views: CapturedView[] = poses.map(([yaw, pitch], k) => {
    const v = renderLandmarks(face, yaw, pitch, { width: W, height: H, pxPerCm: 26, noiseXYpx: 0.4, noiseZpx: 6, rand });
    return {
      id: `v${k}`, image: renderImage(face, v.sim, W, H, skinTexture), landmarks: v.landmarks, transform: IDENTITY,
      yawDeg: yaw, pitchDeg: pitch, rollDeg: 0, sharpness: 120 - k, brightness: 140, timestamp: k * 100,
    };
  });
  return { views, frontalIndex: 0, source: 'scan' };
}

describe('integration: sample face path', () => {
  const model = createSampleFace();
  const engine = createEditEngine(model);
  const ids = engine.controls.map((c) => c.id);

  it('exposes a consistent edit catalogue for the studio UI', () => {
    expect(engine.controls.length).toBeGreaterThanOrEqual(20);
    expect(engine.presets.length).toBeGreaterThan(0);
    const fromFeatures = engine.features.flatMap((f) => f.controlIds);
    expect(new Set(fromFeatures)).toEqual(new Set(ids));
    expect(engine.features.some((f) => f.id === 'skin')).toBe(false);
    for (let i = 0; i < VERTEX_COUNT; i++) expect(engine.features.map((f) => f.id)).toContain(engine.featureOfVertex(i));
  });

  it('applies presets, random sliders and free mode without breaking the face', () => {
    const base = engine.apply({});
    expect(base.naturalness).toBe(100);
    expect(maxDisplacementCm(base.positions, model.positions)).toBe(0);

    for (const p of engine.presets) {
      const r = engine.apply(p.params);
      expectSaneApply(model, ids, p.params, r, true);
      expect(r.naturalness).toBeGreaterThan(75);
      // A symmetry-only look has nothing to correct on the (perfectly symmetric) sample face.
      const symmetryOnly = Object.keys(p.params).every((k) => k === 'face.symmetry');
      if (!symmetryOnly) expect(maxDisplacementCm(r.positions, model.positions)).toBeGreaterThan(0.01);
    }

    const rand = mulberry32(9);
    for (let k = 0; k < 40; k++) {
      const params = randomParams(ids, rand, k < 20 ? 0.3 : 1);
      expectSaneApply(model, ids, params, engine.apply(params), true);
      expectSaneApply(model, ids, params, engine.apply(params, { natural: false }), false);
    }

    const all: EditParams = Object.fromEntries(ids.map((id) => [id, 1]));
    const natural = engine.apply(all);
    const free = engine.apply(all, { natural: false });
    expect(natural.naturalness).toBeGreaterThan(free.naturalness);
    expect(natural.notes.length).toBeGreaterThan(0);
  });

  it('retouches the sample skin and leaves the source texture alone', () => {
    const before = new Uint8ClampedArray(model.texture.data);
    const skin = createSkinEngine(model);
    expect(skin.blemishes.length).toBeGreaterThanOrEqual(8);

    const neutral = skin.render(NEUTRAL_SKIN);
    expect(neutral.width).toBe(TEXTURE_SIZE);
    expect(countDiffPixels(neutral, model.texture, 0)).toBe(0);

    const auto = skin.render(AUTO_SKIN);
    expect(auto).not.toBe(model.texture);
    const changed = countDiffPixels(auto, model.texture);
    expect(changed).toBeGreaterThan(1000);
    expect(changed).toBeLessThan(TEXTURE_SIZE * TEXTURE_SIZE * 0.6);

    // A heal tap on the first detected spot (texel -> UV, v=0 at the chin) changes pixels around it.
    const b = skin.blemishes[0];
    const heal = { u: (b.x + 0.5) / TEXTURE_SIZE, v: 1 - (b.y + 0.5) / TEXTURE_SIZE, radius: 0.014 };
    const healed = skin.render({ ...NEUTRAL_SKIN, heals: [heal] });
    expect(countDiffPixels(healed, model.texture)).toBeGreaterThan(10);

    expect(skin.quality(AUTO_SKIN).score).toBeGreaterThan(skin.quality(NEUTRAL_SKIN).score);
    expect(model.texture.data).toEqual(before);
  });

  it('survives the structured clone used to hand the model to the skin worker', () => {
    const clone = structuredClone(model);
    expect(clone.positions).toEqual(model.positions);
    expect(clone.texture.data.length).toBe(model.texture.data.length);
  });

  it('runs the studio skin runner on the main-thread fallback (no Worker in Node)', async () => {
    const results: RGBAImage[] = [];
    const runner = createSkinRunner(model, (img) => results.push(img));
    const blemishes = await runner.ready;
    expect(blemishes.length).toBeGreaterThan(0);
    runner.request(AUTO_SKIN);
    await new Promise((r) => setTimeout(r, 300));
    runner.request(NEUTRAL_SKIN);
    runner.dispose();
    expect(results.length).toBeGreaterThanOrEqual(2);
    expect(countDiffPixels(results[0], model.texture)).toBeGreaterThan(1000);
    expect(results[results.length - 1]).toBe(model.texture);
  });

  it('has no photo view (no frontal photo)', () => {
    expect(createPhotoRenderer(model)).toBeNull();
  });
});

describe('integration: scan -> reconstruct -> studio path', () => {
  it('builds a model from a synthetic scan and renders edited photos', async () => {
    const scan = syntheticScan();
    const stages: string[] = [];
    let lastFraction = 0;
    const model = await reconstruct(scan, (stage, f) => {
      if (stages[stages.length - 1] !== stage) stages.push(stage);
      expect(f).toBeGreaterThanOrEqual(lastFraction);
      lastFraction = f;
    });
    expect(stages.length).toBeGreaterThanOrEqual(3);
    expect(lastFraction).toBe(1);

    expect(model.source).toBe('scan');
    expect(model.positions.length).toBe(VERTEX_COUNT * 3);
    expect(allFinite(model.positions)).toBe(true);
    expect(model.texture.width).toBe(TEXTURE_SIZE);
    expect(model.stats.viewsUsed).toBeGreaterThanOrEqual(5);
    expect(model.frontal).toBeDefined();
    // Metric face: roughly 12-16 cm from forehead to chin.
    const faceLen = model.positions[LM.foreheadTop * 3 + 1] - model.positions[LM.chin * 3 + 1];
    expect(faceLen).toBeGreaterThan(10);
    expect(faceLen).toBeLessThan(20);

    // Shape edits.
    const engine = createEditEngine(model);
    const ids = engine.controls.map((c) => c.id);
    const preset = engine.presets[0];
    const edited = engine.apply(preset.params);
    expectSaneApply(model, ids, preset.params, edited, true);
    const rand = mulberry32(3);
    for (let k = 0; k < 15; k++) {
      const params = randomParams(ids, rand, 0.5);
      expectSaneApply(model, ids, params, engine.apply(params), true);
    }

    // Skin retouch on the baked texture.
    const skin = createSkinEngine(model);
    const retouched = skin.render(AUTO_SKIN);
    expect(retouched.width).toBe(model.texture.width);
    expect(allFinite(retouched.data)).toBe(true);

    // Photo view: identity reproduces the photo; an edit changes only part of it.
    const photo = createPhotoRenderer(model);
    expect(photo).not.toBeNull();
    const pr = photo!;
    const frontal = model.frontal!.image;
    expect(pr.width).toBe(frontal.width);
    expect(pr.height).toBe(frontal.height);

    const out = createImage(pr.width, pr.height);
    pr.render(model.positions, model.texture, out);
    expect(countDiffPixels(out, frontal, 1)).toBe(0);

    const slim = engine.apply({ 'face.vline': 1, 'nose.width': -1, 'jaw.width': -1 });
    pr.render(slim.positions, retouched, out);
    const changed = countDiffPixels(out, frontal);
    expect(changed).toBeGreaterThan(200);
    expect(changed).toBeLessThan(pr.width * pr.height * 0.5);
    // Corners are background and must never move.
    for (const [x, y] of [[0, 0], [pr.width - 1, 0], [0, pr.height - 1], [pr.width - 1, pr.height - 1]]) {
      const i = (y * pr.width + x) * 4;
      expect([out.data[i], out.data[i + 1], out.data[i + 2]]).toEqual([frontal.data[i], frontal.data[i + 1], frontal.data[i + 2]]);
    }
  }, 60_000);

  it('builds a model from a single photo and opens the photo view', async () => {
    const full = syntheticScan();
    const scan: ScanResult = { views: [full.views[0]], frontalIndex: 0, source: 'photo' };
    const model = await reconstruct(scan, undefined, { textureSize: 512 });
    expect(model.source).toBe('photo');
    const engine = createEditEngine(model);
    const r = engine.apply(engine.presets[0].params);
    expect(allFinite(r.positions)).toBe(true);
    const pr = createPhotoRenderer(model);
    expect(pr).not.toBeNull();
    const out = createImage(pr!.width, pr!.height);
    pr!.render(r.positions, model.texture, out);
    expect(countDiffPixels(out, model.frontal!.image)).toBeGreaterThan(0);
  }, 30_000);
});
