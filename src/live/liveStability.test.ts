/**
 * Live mirror temporal stability, end to end (smoothing -> pose fit -> warp): the edit must not shimmer
 * on a still face (tracking noise) and must keep up with a moving one. These are the two things that make a
 * live filter look fake. Noise is MediaPipe-like: about 1 px of independent jitter per landmark at 720p.
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { createEditEngine } from '../edit';
import { PRESETS } from '../edit/controls';
import { LIVE_EURO, LIVE_SIM, OneEuroVector, SimilaritySmoother, liveBetaPerPoint } from './oneEuro';
import { computeLiveWarp } from './liveWarp';

const W = 1280, H = 720, S = 24, FPS = 30;
const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
const engine = createEditEngine({
  positions: new Float32Array(CANONICAL_POSITIONS), uvs: new Float32Array(936), triangles: CANONICAL_TRIANGLES,
  texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) }, coverage: new Uint8Array(1), source: 'sample',
  stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 },
} as never);
const edited = engine.apply(PRESETS.find((p) => p.id === 'thai-trend')!.params).positions;

function rng(seed: number) { let s = seed; return () => { s = (s * 16807) % 2147483647; return s / 2147483647; }; }
function gauss(r: () => number) { return Math.sqrt(-2 * Math.log(Math.max(1e-9, r()))) * Math.cos(2 * Math.PI * r()); }

/** Landmarks of the face at pixel offset (ox, oy), plus noise of sigma px on every point. */
function frame(ox: number, oy: number, sigma: number, r: () => number): Float32Array {
  const lm = new Float32Array(478 * 3);
  for (let i = 0; i < 468; i++) {
    lm[i * 3] = (W / 2 + ox + S * base[i * 3] + sigma * gauss(r)) / W;
    lm[i * 3 + 1] = (H / 2 + oy - S * base[i * 3 + 1] + sigma * gauss(r)) / H;
    lm[i * 3 + 2] = (-S * base[i * 3 + 2]) / W;
  }
  return lm;
}

const std = (a: number[]) => { const m = a.reduce((x, y) => x + y, 0) / a.length; return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length); };

describe('live mirror stability', () => {
  const tip = LM.noseTip, chin = LM.chin;

  it('the edit does not shimmer on a still face (about 1 px of tracking noise)', () => {
    // A smoothed signal has few independent samples, so one short run is mostly luck: average 5 seeds x 360 frames
    // over both axes of the nose tip, chin and a cheek.
    const points = [tip, chin, LM.cheekLeft];
    const run = (filtered: boolean) => {
      const stds: number[] = [];
      for (const seed of [3, 7, 11, 19, 23]) {
        const r = rng(seed), euro = new SimilaritySmoother(LM.rigid, LIVE_SIM, liveBetaPerPoint(base));
        const series = points.flatMap(() => [[] as number[], [] as number[]]);
        for (let k = 0; k < 390; k++) {
          const raw = frame(0, 0, 1.0, r);
          const lm = filtered ? euro.filter(raw, (k * 1000) / FPS, [W, H, W]) : raw;
          if (k < 30) continue; // let the filter settle
          const w = computeLiveWarp(base, edited, lm, W, H, CANONICAL_TRIANGLES);
          points.forEach((p, j) => { series[j * 2].push(w.dstX[p]); series[j * 2 + 1].push(w.dstY[p]); });
        }
        stds.push(...series.map(std));
      }
      return { mean: stds.reduce((a, b) => a + b, 0) / stds.length, worst: Math.max(...stds) };
    };
    const raw = run(false), smooth = run(true);
    expect(raw.mean).toBeGreaterThan(0.8);          // the simulated noise is ~1 px
    expect(smooth.mean).toBeLessThan(0.75);         // filtered: a third below the 1 px noise (measured 0.66; the real tracker is far steadier, notes 21 and 32)
    expect(smooth.worst).toBeLessThan(1.0);
    expect(smooth.mean).toBeLessThan(raw.mean * 0.75);
  });

  it('follows a moving face with little lag (a 400 px/s sweep)', () => {
    const r = rng(11), euro = new SimilaritySmoother(LM.rigid, LIVE_SIM, liveBetaPerPoint(base));
    let worst = 0, lagFrames = 0;
    for (let k = 0; k < 60; k++) {
      const ox = 400 * (k / FPS) * 0.5; // 200 px/s ... plus the noise
      const lm = euro.filter(frame(ox, 0, 1.0, r), (k * 1000) / FPS, [W, H, W]);
      const w = computeLiveWarp(base, edited, lm, W, H, CANONICAL_TRIANGLES);
      // Truth: the nose tip of the same warp with exact, noise-free landmarks at the true position.
      const truth = computeLiveWarp(base, edited, frame(ox, 0, 0, rng(1)), W, H, CANONICAL_TRIANGLES);
      if (k > 20) worst = Math.max(worst, Math.abs(w.dstX[tip] - truth.dstX[tip]));
      if (k === 59) lagFrames = Math.abs(w.dstX[tip] - truth.dstX[tip]) / (200 / FPS);
    }
    expect(worst).toBeLessThan(4.5);     // never more than a few px behind at 200 px/s (measured ~3 incl. noise)
    expect(lagFrames).toBeLessThan(0.8); // under one frame of lag at the end of the sweep
  });
});

describe('live mirror: lips and jaw while talking', () => {
  const below = new Set<number>(); for (let i = 0; i < 468; i++) if (base[i * 3 + 1] < base[LM.mouthCornerLeft * 3 + 1] - 0.2) below.add(i);
  const talking = (k: number, sigma: number, r: () => number) => {
    const open = 2 * 0.5 * (1 - Math.cos(2 * Math.PI * 3 * k / FPS)); // a 2 cm jaw at 3 Hz
    const lm = frame(0, 0, sigma, r);
    for (const i of below) lm[i * 3 + 1] += (S * open * (0.4 + 0.6 * Math.min(1, (base[LM.mouthCornerLeft * 3 + 1] - base[i * 3 + 1]) / 3))) / H;
    return lm;
  };
  const lag = (euro: OneEuroVector) => {
    const r = rng(5); let se = 0, n = 0;
    for (let k = 0; k < 150; k++) {
      const lm = euro.filter(talking(k, 1.0, r), (k * 1000) / FPS, [W, H, W]);
      if (k < 30) continue;
      const truth = talking(k, 0, rng(1));
      for (const p of [LM.lowerLipBottom, LM.chin]) { const d = (lm[p * 3 + 1] - truth[p * 3 + 1]) * H; se += d * d; n++; }
    }
    return Math.sqrt(se / n);
  };
  it('the lips and chin keep up with fast talking (single beta: 7.4 px behind, per-point: about 3 px)', () => {
    const single = lag(new OneEuroVector(LIVE_EURO.minCutoff, LIVE_EURO.beta));
    const perPoint = lag(new OneEuroVector(LIVE_EURO.minCutoff, LIVE_EURO.beta, 1.0, liveBetaPerPoint(base, 0.05, 0.2)));
    expect(perPoint).toBeLessThan(4.2);
    expect(perPoint).toBeLessThan(single * 0.7);
  });
});
describe('two-layer face smoothing (head motion kept apart from the face moving on its own)', () => {
  const tip = LM.noseTip, chin = LM.chin;
  const sc: [number, number, number] = [W, H, W];
  const two = () => new SimilaritySmoother(LM.rigid, LIVE_SIM, liveBetaPerPoint(base));
  const perPoint = () => new OneEuroVector(LIVE_EURO.minCutoff, LIVE_EURO.beta, 1.0, liveBetaPerPoint(base, 0.05, 0.2)); // the previous design (note 14)
  const raw = (): Filter => ({ filter: (v) => v });
  type Filter = { filter(raw: Float32Array, t: number, s: [number, number, number]): Float32Array };

  it('a still face is steadier than the raw landmarks (1 px noise plus a shared wobble)', () => {
    const steadiness = (mk: () => Filter) => {
      const stds: number[] = [];
      for (const seed of [3, 7, 11, 19, 23]) {
        const r = rng(seed), f = mk();
        const pts = [tip, chin, LM.cheekLeft];
        const series = pts.flatMap(() => [[] as number[], [] as number[]]);
        for (let k = 0; k < 390; k++) {
          const lm = f.filter(frame(0.25 * gauss(r), 0.25 * gauss(r), 1.0, r), (k * 1000) / FPS, sc);
          if (k < 30) continue;
          pts.forEach((p, j) => { series[j * 2].push(lm[p * 3] * W); series[j * 2 + 1].push(lm[p * 3 + 1] * H); });
        }
        stds.push(...series.map(std));
      }
      return stds.reduce((a, b) => a + b, 0) / stds.length;
    };
    expect(steadiness(two)).toBeLessThan(steadiness(raw) * 0.75);
  });

  it('follows a pan with much less lag than the per-point filter, at the nose and the chin', () => {
    const lagOf = (mk: () => Filter) => {
      const r = rng(11), f = mk(); let worst = 0;
      for (let k = 0; k < 60; k++) {
        const ox = 200 * (k / FPS);
        const lm = f.filter(frame(ox, 0, 1.0, r), (k * 1000) / FPS, sc);
        if (k > 20) for (const p of [tip, chin]) worst = Math.max(worst, Math.abs(lm[p * 3] * W - (W / 2 + ox + S * base[p * 3])));
      }
      return worst;
    };
    const a = lagOf(perPoint), b = lagOf(two);
    expect(b).toBeLessThan(a * 0.75); // measured ~3.0 px against ~4.6 px
    expect(b).toBeLessThan(3.8);
  });

  it('keeps the lips and chin as close behind fast talking as the per-point filter does', () => {
    const below = new Set<number>(); for (let i = 0; i < 468; i++) if (base[i * 3 + 1] < base[LM.mouthCornerLeft * 3 + 1] - 0.2) below.add(i);
    const talking = (k: number, sigma: number, r: () => number) => {
      const open = 2 * 0.5 * (1 - Math.cos(2 * Math.PI * 3 * k / FPS));
      const lm = frame(0, 0, sigma, r);
      for (const i of below) lm[i * 3 + 1] += (S * open * (0.4 + 0.6 * Math.min(1, (base[LM.mouthCornerLeft * 3 + 1] - base[i * 3 + 1]) / 3))) / H;
      return lm;
    };
    const lag = (mk: () => Filter) => {
      const r = rng(5), f = mk(); let se = 0, n = 0;
      for (let k = 0; k < 150; k++) {
        const lm = f.filter(talking(k, 1.0, r), (k * 1000) / FPS, sc);
        if (k < 30) continue;
        const truth = talking(k, 0, rng(1));
        for (const p of [LM.lowerLipBottom, chin]) { const d = (lm[p * 3 + 1] - truth[p * 3 + 1]) * H; se += d * d; n++; }
      }
      return Math.sqrt(se / n);
    };
    expect(lag(two)).toBeLessThan(lag(perPoint) * 1.1);
    expect(lag(two)).toBeLessThan(4.2);
  });

  it('zooming or rolling the head costs almost no lag (scale and in-plane rotation are taken out of the local filter)', () => {
    const posed = (scale: number, roll: number) => {
      const lm = new Float32Array(478 * 3), c = Math.cos(roll), sn = Math.sin(roll);
      for (let i = 0; i < 468; i++) {
        const x = S * scale * base[i * 3], y = S * scale * base[i * 3 + 1];
        lm[i * 3] = (W / 2 + c * x + sn * y) / W; lm[i * 3 + 1] = (H / 2 - (-sn * x + c * y)) / H; lm[i * 3 + 2] = (-S * scale * base[i * 3 + 2]) / W;
      }
      return lm;
    };
    const lagOf = (mk: () => Filter) => {
      const f = mk(); let worst = 0;
      for (let k = 0; k < 90; k++) {
        const t = k / FPS, scale = 1 + 0.35 * Math.sin(2 * Math.PI * 0.5 * t), roll = 0.5 * Math.sin(2 * Math.PI * 0.5 * t);
        const lm = f.filter(posed(scale, roll), (k * 1000) / FPS, sc), truth = posed(scale, roll);
        if (k < 20) continue;
        for (const p of [tip, chin, LM.cheekLeft, LM.cheekRight]) worst = Math.max(worst, Math.hypot((lm[p * 3] - truth[p * 3]) * W, (lm[p * 3 + 1] - truth[p * 3 + 1]) * H));
      }
      return worst;
    };
    const a = lagOf(perPoint), b = lagOf(two);
    expect(b).toBeLessThan(a * 0.35);  // a few px behind with the per-point filter, a fraction of that here
    expect(b).toBeLessThan(2);
  });

  it('follows out-of-plane head turns and nods almost as closely as the raw landmarks (note 32)', () => {
    // A 3D head: the scanned mesh rotated about the vertical (turn) or horizontal (nod) axis. The head similarity cannot take out-of-plane
    // motion, so the head-frame filter has to follow it: its first settings (0.03 rigid beta) lagged 2.1 px behind a 40 degree turn.
    const posed = (yawDeg: number, pitchDeg: number, sigma: number, r: () => number) => {
      const a = (yawDeg * Math.PI) / 180, b = (pitchDeg * Math.PI) / 180, ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
      const lm = new Float32Array(478 * 3);
      for (let i = 0; i < 468; i++) {
        const x0 = base[i * 3], y0 = base[i * 3 + 1], z0 = base[i * 3 + 2];
        const x1 = ca * x0 + sa * z0, z1 = -sa * x0 + ca * z0, y2 = cb * y0 - sb * z1, z2 = sb * y0 + cb * z1;
        lm[i * 3] = (W / 2 + S * x1 + sigma * gauss(r)) / W; lm[i * 3 + 1] = (H / 2 - S * y2 + sigma * gauss(r)) / H; lm[i * 3 + 2] = (-S * z2) / W;
      }
      return lm;
    };
    const rmsOf = (mk: () => Filter, motion: (t: number) => [number, number]) => {
      const r = rng(7), f = mk(); let se = 0, n = 0;
      for (let k = 0; k < 150; k++) {
        const [yaw, pitch] = motion(k / FPS);
        const lm = f.filter(posed(yaw, pitch, 0.25, r), (k * 1000) / FPS, sc);
        if (k < 30) continue;
        const truth = posed(yaw, pitch, 0, rng(1));
        for (const p of [tip, chin, LM.cheekLeft, LM.cheekRight, LM.mouthCornerLeft]) { se += ((lm[p * 3] - truth[p * 3]) * W) ** 2 + ((lm[p * 3 + 1] - truth[p * 3 + 1]) * H) ** 2; n++; }
      }
      return Math.sqrt(se / n);
    };
    const turn = (t: number): [number, number] => [40 * Math.sin(2 * Math.PI * 0.4 * t), 0];
    const nod = (t: number): [number, number] => [0, 20 * Math.sin(2 * Math.PI * 0.5 * t)];
    const still = (): [number, number] => [0, 0];
    expect(rmsOf(two, turn)).toBeLessThan(0.9);    // measured 0.61 (raw 0.35, the previous per-point filter 2.6, the first similarity settings 2.1)
    expect(rmsOf(two, nod)).toBeLessThan(0.75);    // measured 0.50 (raw 0.35, previous 2.4)
    expect(rmsOf(two, still)).toBeLessThan(0.25);  // measured 0.18 against 0.35 for the raw landmarks
  });
});