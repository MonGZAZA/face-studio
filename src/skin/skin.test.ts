/**
 * End-to-end tests of the skin pipeline on a synthetic 1024^2 canonical-UV skin texture
 * (seeded shading + blotches + pores + noise) with 20 injected inflamed spots (r 2.5..14 px),
 * a stray hair, a fine wrinkle, a mole, and red spots inside an eye and on the lips.
 */
import { beforeAll, describe, expect, it } from 'vitest';
import type { SkinParams } from '../core/types';
import { createSkinEngine, countVisibleBlemishes, skinScore, texelToUv, type SkinEngineExt } from './index';
import { buildSkinMask } from './mask';
import { detectBlemishes } from './blemish';
import { buildScenario, type Scenario } from './testing/scenario';
import {
  addMole, addRedSpot, bandPass, highPass, lumaRed, makeModel, makeSkin, ringMean, ringRms, toImage, type Spot,
} from './testing/synth';
import { gaussianBlur } from './filters';
import { createSampleFace, sampleBlemishLocations } from '../reconstruct/sampleFace';
import { CANONICAL_UVS } from '../data/canonicalFace';

const S = 1024;
const NONE: SkinParams = { clearBlemishes: 0, smooth: 0, evenTone: 0, heals: [] };
const T = 120_000;

let sc: Scenario;
let eng: SkinEngineExt;
let Y0: Float32Array;
let A0: Float32Array;
let engineMs = 0;

const matches = (b: { x: number; y: number }, s: Spot) => Math.hypot(b.x - s.x, b.y - s.y) < Math.max(4, 0.7 * s.r);

function distToSegment(px: number, py: number, l: { x0: number; y0: number; x1: number; y1: number }): number {
  const dx = l.x1 - l.x0, dy = l.y1 - l.y0;
  const t = Math.max(0, Math.min(1, ((px - l.x0) * dx + (py - l.y0) * dy) / (dx * dx + dy * dy)));
  return Math.hypot(l.x0 + t * dx - px, l.y0 + t * dy - py);
}

/** Interior skin texels (weight 1), sub-sampled, away from injected spots / mole / lines. */
function cleanSkinIndices(): number[] {
  const idx: number[] = [];
  for (let y = 0; y < S; y += 2) {
    for (let x = 0; x < S; x += 2) {
      const i = y * S + x;
      if (eng.mask.weight[i] < 0.999) continue;
      if (sc.spots.some((s) => Math.hypot(s.x - x, s.y - y) < 4 * s.r + 10)) continue;
      if (Math.hypot(sc.mole.x - x, sc.mole.y - y) < 20) continue;
      if (sc.lines.some((l) => distToSegment(x, y, l) < 8)) continue;
      idx.push(i);
    }
  }
  return idx;
}
function sameBytes(a: Uint8ClampedArray, b: Uint8ClampedArray): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}
const rmsAt = (p: Float32Array, idx: number[]) => Math.sqrt(idx.reduce((a, i) => a + p[i] * p[i], 0) / idx.length);

beforeAll(() => {
  sc = buildScenario(S, 11);
  const t0 = performance.now();
  eng = createSkinEngine(makeModel(sc.image));
  engineMs = performance.now() - t0;
  ({ Y: Y0, A: A0 } = lumaRed(sc.image));
  console.log(`[skin] createSkinEngine ${engineMs.toFixed(0)} ms`, JSON.stringify(Object.fromEntries(
    Object.entries(eng.timings).map(([k, v]) => [k, Math.round(v)]))));
}, T);

describe('blemish detection', () => {
  it('finds >= 80% of injected spots with few false positives, sorted by score', () => {
    const found = sc.spots.filter((s) => eng.blemishes.some((b) => matches(b, s)));
    const fps = eng.blemishes.filter((b) => !sc.spots.some((s) => matches(b, s)));
    console.log(`[skin] recall ${found.length}/${sc.spots.length}, false positives ${fps.length}`);
    expect(found.length / sc.spots.length).toBeGreaterThanOrEqual(0.8);
    expect(fps.length).toBeLessThanOrEqual(2);
    for (let i = 1; i < eng.blemishes.length; i++) expect(eng.blemishes[i - 1].score).toBeGreaterThanOrEqual(eng.blemishes[i].score);
    // Injected spots are red: all found ones are classed as acne.
    for (const b of eng.blemishes) if (sc.spots.some((s) => matches(b, s))) expect(b.kind).toBe('acne');
  });

  it('estimates spot radius within a reasonable factor', () => {
    for (const s of sc.spots) {
      const b = eng.blemishes.find((q) => matches(q, s));
      if (!b) continue;
      expect(b.radius / s.r).toBeGreaterThan(0.6);
      expect(b.radius / s.r).toBeLessThan(2);
    }
  });

  it('ignores the hair / wrinkle lines (isotropy test) and pixels outside the mask', () => {
    for (const b of eng.blemishes) {
      for (const l of sc.lines) expect(distToSegment(b.x, b.y, l)).toBeGreaterThan(4);
      for (const o of sc.outside) expect(Math.hypot(b.x - o.x, b.y - o.y)).toBeGreaterThan(8);
      expect(eng.mask.weight[Math.round(b.y) * S + Math.round(b.x)]).toBeGreaterThanOrEqual(0.5);
    }
    // Control: without the isotropy test and with permissive thresholds the lines DO respond,
    // so it is the shape test (not luck) that rejects them.
    const loose = detectBlemishes(sc.image, eng.mask.weight, { isotropyMin: 0, darkThreshold: 5, threshold: 4 });
    const onLines = loose.filter((b) => sc.lines.some((l) => distToSegment(b.x, b.y, l) < 4));
    expect(onLines.length).toBeGreaterThan(3);
  });

  it('leaves moles / beauty marks alone by default (opt-in flag flags them)', () => {
    expect(eng.blemishes.some((b) => Math.hypot(b.x - sc.mole.x, b.y - sc.mole.y) < 5)).toBe(false);
    const withMoles = detectBlemishes(sc.image, eng.mask.weight, { includeMoles: true });
    expect(withMoles.some((b) => Math.hypot(b.x - sc.mole.x, b.y - sc.mole.y) < 5)).toBe(true);
  });

  it('flags (almost) nothing on clean skin and nothing in unobserved texels', () => {
    expect(detectBlemishes(sc.clean, eng.mask.weight).length).toBeLessThanOrEqual(1);
    // Zero coverage over half of the spots: those must not be detected.
    const cov = new Uint8Array(S * S).fill(255);
    const hidden = sc.spots.filter((_, i) => i % 2 === 0);
    for (const s of hidden) {
      for (let y = Math.floor(s.y - 30); y <= s.y + 30; y++) for (let x = Math.floor(s.x - 30); x <= s.x + 30; x++) cov[y * S + x] = 0;
    }
    const m = buildSkinMask({ uvs: CANONICAL_UVS, coverage: cov, width: S, height: S });
    const det = detectBlemishes(sc.image, m.weight);
    for (const s of hidden) expect(det.some((b) => matches(b, s))).toBe(false);
    const visible = sc.spots.filter((_, i) => i % 2 === 1);
    expect(visible.filter((s) => det.some((b) => matches(b, s))).length).toBeGreaterThanOrEqual(0.8 * visible.length);
  }, T);
});

describe('render', () => {
  it('returns a new image, never mutates the input, and is a no-op at neutral params', () => {
    const before = new Uint8ClampedArray(sc.image.data);
    const out = eng.render(NONE);
    expect(out.data).not.toBe(sc.image.data);
    expect(out.width).toBe(S);
    expect(out.height).toBe(S);
    expect(sameBytes(out.data, before)).toBe(true);
    eng.render({ clearBlemishes: 1, smooth: 1, evenTone: 1, heals: [{ u: 0.3, v: 0.5, radius: 0.01 }] });
    expect(sameBytes(sc.image.data, before)).toBe(true);
  });

  it('never touches texels outside the skin mask (eyes, lips, background)', () => {
    const out = eng.render({ clearBlemishes: 1, smooth: 1, evenTone: 1, heals: [] });
    let changedOutside = 0;
    for (let i = 0; i < S * S; i++) {
      if (eng.mask.geometry[i] > 0) continue;
      const p = i * 4;
      if (out.data[p] !== sc.image.data[p] || out.data[p + 1] !== sc.image.data[p + 1] || out.data[p + 2] !== sc.image.data[p + 2]) changedOutside++;
    }
    expect(changedOutside).toBe(0);
    // The red spots placed in the eye and on the lips survive.
    const A1 = lumaRed(out).A;
    for (const o of sc.outside) expect(ringMean(A1, S, o.x, o.y, 0, 2)).toBeCloseTo(ringMean(A0, S, o.x, o.y, 0, 2), 5);
  });

  it('clearBlemishes removes > 70% of spot contrast but keeps pore texture (not a smooth blob)', () => {
    const out = eng.render({ ...NONE, clearBlemishes: 1 });
    const { Y: Y1, A: A1 } = lumaRed(out);
    const h1 = highPass(Y1, S, 1.2);
    const ratios: number[] = [];
    for (const s of sc.spots) {
      if (!eng.blemishes.some((b) => matches(b, s))) continue;
      const contrast = (A: Float32Array) => ringMean(A, S, s.x, s.y, 0, s.r / 2) - ringMean(A, S, s.x, s.y, 2.2 * s.r + 2, 3.2 * s.r + 4);
      const c0 = contrast(A0), c1 = contrast(A1);
      expect(Math.abs(c1)).toBeLessThan(0.3 * c0);
      // Fine-texture energy inside the healed disk vs. the surrounding skin.
      const inside = ringRms(h1, S, s.x, s.y, 0, 1.2 * s.r);
      const around = ringRms(h1, S, s.x, s.y, 2.5 * s.r + 4, 4 * s.r + 8);
      ratios.push(inside / around);
      expect(inside / around).toBeGreaterThan(0.4);
      expect(inside / around).toBeLessThan(2);
    }
    const mean = ratios.reduce((a, b) => a + b, 0) / ratios.length;
    console.log(`[skin] healed/surrounding high-frequency RMS: mean ${mean.toFixed(2)}, range ${Math.min(...ratios).toFixed(2)}..${Math.max(...ratios).toFixed(2)}`);
    expect(mean).toBeGreaterThan(0.75);
    expect(mean).toBeLessThan(1.3);
  });

  it('clearBlemishes strength is proportional', () => {
    const A5 = lumaRed(eng.render({ ...NONE, clearBlemishes: 0.5 })).A;
    let r = 0, n = 0;
    for (const s of sc.spots) {
      if (!eng.blemishes.some((b) => matches(b, s))) continue;
      const c = (A: Float32Array) => ringMean(A, S, s.x, s.y, 0, s.r / 2) - ringMean(A, S, s.x, s.y, 2.2 * s.r + 2, 3.2 * s.r + 4);
      r += c(A5) / c(A0); n++;
    }
    expect(r / n).toBeGreaterThan(0.35);
    expect(r / n).toBeLessThan(0.65);
  });

  it('smooth attenuates mid frequencies but keeps most of the pore (high) band', () => {
    const idx = cleanSkinIndices();
    const mid0 = rmsAt(bandPass(Y0, S, 1.5, 6), idx), hi0 = rmsAt(highPass(Y0, S, 0.8), idx);
    const res: string[] = [];
    let prevMid = mid0;
    for (const s of [0.5, 1]) {
      const Ys = lumaRed(eng.render({ ...NONE, smooth: s })).Y;
      const midR = rmsAt(bandPass(Ys, S, 1.5, 6), idx) / mid0;
      const hiR = rmsAt(highPass(Ys, S, 0.8), idx) / hi0;
      res.push(`s=${s}: mid x${midR.toFixed(2)} high x${hiR.toFixed(2)}`);
      expect(midR * mid0).toBeLessThan(prevMid);
      prevMid = midR * mid0;
      expect(hiR).toBeGreaterThanOrEqual(0.85);
      if (s === 1) expect(midR).toBeLessThan(0.75);
    }
    console.log(`[skin] smoothing band RMS ${res.join(', ')}`);
  });

  it('evenTone reduces local redness deviations without shifting the overall skin colour', () => {
    const idx = cleanSkinIndices();
    const A1 = lumaRed(eng.render({ ...NONE, evenTone: 1 })).A;
    const dev = (A: Float32Array) => { const L = gaussianBlur(A, S, S, 22); const o = new Float32Array(A.length); for (let i = 0; i < A.length; i++) o[i] = A[i] - L[i]; return o; };
    const d0 = rmsAt(dev(A0), idx), d1 = rmsAt(dev(A1), idx);
    const mean = (A: Float32Array) => idx.reduce((a, i) => a + A[i], 0) / idx.length;
    console.log(`[skin] evenTone redness deviation RMS ${d0.toFixed(2)} -> ${d1.toFixed(2)}`);
    expect(d1).toBeLessThan(0.8 * d0);
    expect(d1).toBeGreaterThan(0.2 * d0); // capped: some natural variation remains
    expect(Math.abs(mean(A1) - mean(A0))).toBeLessThan(1.5);
  });

  it('heal brush removes a mole the auto-detector keeps', () => {
    const uv = texelToUv(sc.mole.x, sc.mole.y, S);
    const out = eng.render({ ...NONE, heals: [{ u: uv.u, v: uv.v, radius: (3 * sc.mole.r) / S }] });
    const Y1 = lumaRed(out).Y;
    const c = (Y: Float32Array) => ringMean(Y, S, sc.mole.x, sc.mole.y, 2.2 * sc.mole.r + 6, 3.2 * sc.mole.r + 10) - ringMean(Y, S, sc.mole.x, sc.mole.y, 0, sc.mole.r / 2);
    expect(c(Y0)).toBeGreaterThan(20);
    expect(Math.abs(c(Y1))).toBeLessThan(0.2 * c(Y0));
    // A tap off the face is harmless.
    expect(() => eng.render({ ...NONE, heals: [{ u: 0.01, v: 0.01, radius: 0.02 }] })).not.toThrow();
  });

  it('renders within the live-slider budget (< 60 ms at 1024^2)', () => {
    const p: SkinParams = {
      clearBlemishes: 0.8, smooth: 0.7, evenTone: 0.6,
      heals: [{ u: 0.3, v: 0.4, radius: 0.01 }, { u: 0.7, v: 0.45, radius: 0.012 }, { u: 0.5, v: 0.8, radius: 0.008 }],
    };
    eng.render(p); // warm-up (JIT + lazily built heal patches)
    const ts: number[] = [];
    for (let i = 0; i < 15; i++) {
      const a = performance.now();
      eng.render({ ...p, smooth: 0.3 + 0.04 * i });
      ts.push(performance.now() - a);
    }
    ts.sort((a, b) => a - b);
    const med = ts[ts.length >> 1];
    // Buffer-reusing variant (what a live preview loop should use).
    const buf = { width: S, height: S, data: new Uint8ClampedArray(S * S * 4) };
    const ti: number[] = [];
    for (let i = 0; i < 15; i++) {
      const a = performance.now();
      eng.renderInto({ ...p, smooth: 0.3 + 0.04 * i }, buf);
      ti.push(performance.now() - a);
    }
    ti.sort((a, b) => a - b);
    console.log(`[skin] render ms: median ${med.toFixed(1)}, min ${ts[0].toFixed(1)}, max ${ts[ts.length - 1].toFixed(1)}; renderInto median ${ti[ti.length >> 1].toFixed(1)}, max ${ti[ti.length - 1].toFixed(1)} (precompute ${engineMs.toFixed(0)} ms)`);
    expect(med).toBeLessThan(60);
    expect(ti[ti.length >> 1]).toBeLessThan(60);
  });

  it('renderInto matches render and rejects bad targets', () => {
    const p: SkinParams = { clearBlemishes: 0.6, smooth: 0.4, evenTone: 0.3, heals: [{ u: 0.35, v: 0.45, radius: 0.01 }] };
    const buf = { width: S, height: S, data: new Uint8ClampedArray(S * S * 4).fill(7) };
    expect(eng.renderInto(p, buf)).toBe(buf);
    expect(sameBytes(buf.data, eng.render(p).data)).toBe(true);
    expect(() => eng.renderInto(p, { width: 8, height: 8, data: new Uint8ClampedArray(256) })).toThrow();
    expect(() => eng.renderInto(p, sc.image)).toThrow();
  });
});

describe('quality badge', () => {
  it('counts visible blemishes and scores improvement monotonically', () => {
    const q0 = eng.quality();
    const q1 = eng.quality({ clearBlemishes: 1 });
    const q2 = eng.quality({ clearBlemishes: 1, smooth: 1, evenTone: 1 });
    expect(q0.visibleBlemishes).toBe(eng.blemishes.length);
    expect(q1.visibleBlemishes).toBe(0);
    expect(q1.score).toBeGreaterThan(q0.score);
    expect(q2.score).toBeGreaterThanOrEqual(q1.score);
    expect(q2.score).toBeLessThanOrEqual(100);
    expect(eng.stats.blemishCount).toBe(eng.blemishes.length);
    expect(eng.blemishesUv.length).toBe(eng.blemishes.length);
    for (const b of eng.blemishesUv) { expect(b.u).toBeGreaterThan(0); expect(b.u).toBeLessThan(1); expect(b.v).toBeGreaterThan(0); expect(b.v).toBeLessThan(1); }
  });

  it('a heal tap over a blemish counts it as cleared', () => {
    const b = eng.blemishes[0];
    const uv = texelToUv(b.x, b.y, S);
    const n = countVisibleBlemishes(eng.blemishes, { heals: [{ u: uv.u, v: uv.v, radius: b.radius / S }] }, S);
    expect(n).toBe(eng.blemishes.length - 1);
    expect(skinScore(0, 0, 0)).toBe(100);
    expect(skinScore(5, 2, 2)).toBeGreaterThan(skinScore(20, 2, 2));
  });
});

describe('robustness', () => {
  it('works on the painted sample face (inflamed spots + flat post-acne marks, features ignored)', () => {
    const e = createSkinEngine(createSampleFace());
    const locs = sampleBlemishLocations(); // inflamed papules / pustules only
    const near = (b: { x: number; y: number }, l: { x: number; y: number; radius: number }) => Math.hypot(b.x - l.x, b.y - l.y) < Math.max(5, l.radius);
    const found = locs.filter((l) => e.blemishes.some((b) => near(b, l)));
    const others = e.blemishes.filter((b) => !locs.some((l) => near(b, l)));
    console.log(`[skin] sample face: ${found.length}/${locs.length} inflamed found (all acne: ${e.blemishes.filter((b) => locs.some((l) => near(b, l))).every((b) => b.kind === 'acne')}), ${others.length} other detections (${others.map((b) => b.kind).join(',')})`);
    expect(found.length).toBeGreaterThanOrEqual(locs.length - 1);
    // The texture also has 3 flat brownish post-inflammatory marks: they may be flagged as dark
    // 'spot's (desired), but nothing else (eyes, brows, lips, nostrils, shading) may be.
    expect(others.length).toBeLessThanOrEqual(4);
    for (const b of others) expect(b.kind).toBe('spot');
    expect(e.quality({ clearBlemishes: 1, smooth: 0.5, evenTone: 0.5 }).score).toBeGreaterThan(e.quality().score);
  }, T);

  it('handles a small texture and an empty mask (no coverage) gracefully', () => {
    const f = makeSkin(256, 5);
    addRedSpot(f, { x: 90, y: 150, r: 3 });
    addMole(f, { x: 160, y: 150, r: 1.5 });
    const small = createSkinEngine(makeModel(toImage(f)));
    const out = small.render({ clearBlemishes: 1, smooth: 1, evenTone: 1, heals: [{ u: 0.5, v: 0.5, radius: 0.02 }] });
    expect(out.width).toBe(256);
    const empty = createSkinEngine(makeModel(toImage(f), new Uint8Array(256 * 256)));
    expect(empty.blemishes.length).toBe(0);
    const o2 = empty.render({ clearBlemishes: 1, smooth: 1, evenTone: 1, heals: [] });
    expect(sameBytes(o2.data, toImage(f).data)).toBe(true);
  }, T);
});
