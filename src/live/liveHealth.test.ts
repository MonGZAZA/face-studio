import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { createEditEngine } from '../edit';
import { PRESETS } from '../edit/controls';
import { computeLiveWarp } from './liveWarp';
import { HEALTH_TEXT, HealthSmoother, computeHealth, easeFactor, editFade, type HealthInput } from './liveHealth';
import { COVER_SAMPLES, JitterTracker, SpeedTracker, coveredFraction, edgeMargin, faceBox, mouthOfLive, mouthOfModel } from './liveMetrics';

const W = 1280, H = 720, S = 24;
const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
const engine = createEditEngine({
  positions: new Float32Array(CANONICAL_POSITIONS), uvs: new Float32Array(936), triangles: CANONICAL_TRIANGLES,
  texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) }, coverage: new Uint8Array(1), source: 'sample',
  stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 },
} as never);
const edited = engine.apply(PRESETS.find((p) => p.id === 'thai-trend')!.params).positions;

function rng(seed: number) { let s = seed; return () => { s = (s * 16807) % 2147483647; return s / 2147483647; }; }
const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(Math.max(1e-9, r()))) * Math.cos(2 * Math.PI * r());

/** Live landmarks of `positions` (cm) seen at head yaw `yawDeg`, S px per cm, face centred. */
function landmarksOf(positions: Float32Array, yawDeg = 0, noisePx = 0, r = rng(5)): Float32Array {
  const a = (yawDeg * Math.PI) / 180, c = Math.cos(a), sn = Math.sin(a);
  const lm = new Float32Array(478 * 3);
  for (let i = 0; i < 468; i++) {
    const x0 = positions[i * 3], y = positions[i * 3 + 1], z0 = positions[i * 3 + 2];
    const x = c * x0 + sn * z0, z = -sn * x0 + c * z0;
    lm[i * 3] = (W / 2 + S * x + noisePx * gauss(r)) / W;
    lm[i * 3 + 1] = (H / 2 - S * y + noisePx * gauss(r)) / H;
    lm[i * 3 + 2] = (-S * z) / W;
  }
  return lm;
}

// ---- synthetic expressions applied to the neutral model (cm) -------------------------------------
const sstep = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
function openMouth(pos: Float32Array, cm: number): Float32Array {
  const out = new Float32Array(pos), yMouth = (pos[LM.upperLipInner * 3 + 1] + pos[LM.lowerLipInner * 3 + 1]) / 2;
  for (let i = 0; i < 468; i++) {
    const y = pos[i * 3 + 1], x = pos[i * 3];
    const w = sstep(yMouth + 0.1, yMouth - 0.3, y) * Math.exp(-(x * x) / (2 * 7 * 7)); // lower lip and everything below follow the jaw fully
    out[i * 3 + 1] -= cm * w; out[i * 3 + 2] -= 0.25 * cm * w;
  }
  return out;
}
function bump(pos: Float32Array, centre: number, sigma: number, d: [number, number, number]): void {
  const cx = pos[centre * 3], cy = pos[centre * 3 + 1], cz = pos[centre * 3 + 2];
  for (let i = 0; i < 468; i++) {
    const r2 = (pos[i * 3] - cx) ** 2 + (pos[i * 3 + 1] - cy) ** 2 + (pos[i * 3 + 2] - cz) ** 2;
    const w = Math.exp(-r2 / (2 * sigma * sigma));
    pos[i * 3] += d[0] * w; pos[i * 3 + 1] += d[1] * w; pos[i * 3 + 2] += d[2] * w;
  }
}
const mirrorX = (d: [number, number, number]): [number, number, number] => [-d[0], d[1], d[2]];
function smile(pos: Float32Array): Float32Array {
  const o = new Float32Array(pos);
  bump(o, LM.mouthCornerLeft, 1.6, [0.7, 0.6, 0.1]); bump(o, LM.mouthCornerRight, 1.6, mirrorX([0.7, 0.6, 0.1]));
  bump(o, LM.cheekLeft, 2.2, [0.2, 0.5, 0.3]); bump(o, LM.cheekRight, 2.2, mirrorX([0.2, 0.5, 0.3]));
  return o;
}
function frown(pos: Float32Array): Float32Array {
  const o = new Float32Array(pos);
  bump(o, 336, 1.3, [-0.35, -0.45, 0.1]); bump(o, 107, 1.3, [0.35, -0.45, 0.1]); bump(o, 9, 1.4, [0, -0.2, 0.2]);
  return o;
}
function puff(pos: Float32Array): Float32Array {
  const o = new Float32Array(pos);
  bump(o, LM.cheekLeft, 2.8, [0.9, 0, 0.7]); bump(o, LM.cheekRight, 2.8, mirrorX([0.9, 0, 0.7]));
  return o;
}
function squint(pos: Float32Array): Float32Array {
  const o = new Float32Array(pos);
  for (const side of [LM.eyeLeft, LM.eyeRight]) {
    const cy = side.reduce((s, i) => s + pos[i * 3 + 1], 0) / side.length;
    for (const i of side) o[i * 3 + 1] = cy + (pos[i * 3 + 1] - cy) * 0.2; // blink: eyelids almost closed
  }
  return o;
}

function folds(w: ReturnType<typeof computeLiveWarp>): number {
  const area = (X: Float64Array, Y: Float64Array, a: number, b: number, c: number) => (X[b] - X[a]) * (Y[c] - Y[a]) - (X[c] - X[a]) * (Y[b] - Y[a]);
  let n = 0;
  for (const tris of [w.faceTris, w.bandTris]) {
    let pos = 0, neg = 0;
    for (let t = 0; t < tris.length; t += 3) { const s = area(w.srcX, w.srcY, tris[t], tris[t + 1], tris[t + 2]); if (s > 0) pos += s; else neg -= s; }
    const front = pos >= neg ? 1 : -1;
    for (let t = 0; t < tris.length; t += 3) {
      const s0 = area(w.srcX, w.srcY, tris[t], tris[t + 1], tris[t + 2]) * front, s1 = area(w.dstX, w.dstY, tris[t], tris[t + 1], tris[t + 2]) * front;
      if (s0 >= 3 && s1 < 0) n++;
    }
  }
  return n;
}

const neutralInput: HealthInput = {
  faceFound: true, fitError: 0.01, yawDeg: 0, pitchDeg: 0, rollDeg: 0, mouthOpenCm: 0.2, mouthWiden: 1, jitterPx: 0.5,
  faceWidthPx: 400, frameWidthPx: 1280, edgeMargin: 0.6, speed: 0.1, covered: 0, skinLuma: 0.5,
};

describe('tracking health', () => {
  it('a calm, centred, well-lit face is fully healthy and nothing is blamed', () => {
    const h = computeHealth(neutralInput);
    expect(h.confidence).toBe(1);
    expect(h.quality).toBe(1);
    expect(h.worst).toBeNull();
    expect(editFade(h.quality)).toBe(1);
  });

  it('every way of failing lowers the confidence, names itself, and fades the edit', () => {
    const cases: [keyof typeof HEALTH_TEXT, Partial<HealthInput>][] = [
      ['noFace', { faceFound: false }], ['turned', { yawDeg: 72 }], ['tilted', { rollDeg: 110 }], ['tilted', { pitchDeg: 60 }],
      ['fast', { speed: 3 }], ['mouth', { mouthOpenCm: 14 }], ['smile', { mouthWiden: 3.6 }], ['shaky', { jitterPx: 8 }],
      ['badFit', { fitError: 0.12 }], ['far', { faceWidthPx: 90 }], ['edge', { edgeMargin: -0.3 }], ['covered', { covered: 0.7 }], ['dark', { skinLuma: 0.04 }],
    ];
    for (const [reason, change] of cases) {
      const h = computeHealth({ ...neutralInput, ...change });
      expect(h.worst, JSON.stringify(change)).toBe(reason);
      expect(h.confidence, JSON.stringify(change)).toBeLessThan(0.05);
      expect(editFade(h.quality), JSON.stringify(change)).toBe(0);
      expect(HEALTH_TEXT[reason].en.length).toBeGreaterThan(3);
      expect(HEALTH_TEXT[reason].th.length).toBeGreaterThan(3);
    }
  });

  it('a normal face on a landscape webcam is not "too far" (judged against the short side, with a pixel floor)', () => {
    // Laptop 720p at ~55 cm: the face is ~200 px wide in a 1280x720 frame (16% of the WIDTH, 28% of the short side).
    expect(computeHealth({ ...neutralInput, faceWidthPx: 200, frameWidthPx: 720 }).worst).toBeNull();
    // 480p webcam: ~150 px of a 480 short side.
    expect(computeHealth({ ...neutralInput, faceWidthPx: 150, frameWidthPx: 480 }).worst).toBeNull();
    // Far from a big 1080p webcam: 25% of the short side but only 80 px of face -> too few pixels, ask to come closer.
    const far = computeHealth({ ...neutralInput, faceWidthPx: 80, frameWidthPx: 1080 });
    expect(far.worst).toBe('far');
  });

  it('warns before it fails: a head turn warns from ~48 deg, but the edit only fades near the tracker limit', () => {
    const yaws = [0, 20, 36, 42, 48, 54, 57, 60, 64, 70];
    const h = yaws.map((yaw) => computeHealth({ ...neutralInput, yawDeg: yaw }));
    for (let i = 1; i < h.length; i++) {
      expect(h[i].confidence).toBeLessThanOrEqual(h[i - 1].confidence + 1e-12); // never improves as you turn further
      expect(h[i].quality).toBeLessThanOrEqual(h[i - 1].quality + 1e-12);
      expect(h[i].quality).toBeGreaterThanOrEqual(h[i].confidence - 1e-12);      // the edit holds at least as long as the warning
    }
    expect(h[2].confidence).toBeGreaterThan(0.99);   // 36 deg: fine
    expect(h[5].confidence).toBeLessThan(0.78);      // 54 deg: the pill says "weak" (this is the early warning)
    expect(editFade(h[5].quality)).toBe(1);          // ... while the edit is still fully shown (measured accurate there)
    expect(editFade(h[7].quality)).toBe(1);          // 60 deg: the tracker still sees the face and the warp is still accurate
    expect(editFade(h[8].quality)).toBeLessThan(0.5);  // 64 deg: fading out, right where the tracker gives up
    expect(editFade(h[9].quality)).toBe(0);          // 70 deg: gone
  });

  it('talking, a normal smile and a frown are not failures', () => {
    expect(computeHealth({ ...neutralInput, mouthOpenCm: 1.4 }).confidence).toBe(1);   // talking
    expect(computeHealth({ ...neutralInput, mouthWiden: 1.2 }).confidence).toBe(1);    // smile
    expect(computeHealth({ ...neutralInput, mouthOpenCm: 4.5 }).confidence).toBe(1);   // even a big yawn: the warp follows the landmarks, nothing to warn about
  });

  it('the smoother drops at once, recovers slowly and does not flicker around a threshold', () => {
    const sm = new HealthSmoother();
    const bad = computeHealth({ ...neutralInput, yawDeg: 70 }), good = computeHealth(neutralInput);
    expect(sm.update(good).level).toBe('good');
    const afterBad = sm.update(bad);
    expect(afterBad.confidence).toBeLessThan(0.5);               // one bad frame already hurts
    for (let i = 0; i < 4; i++) sm.update(bad);
    expect(sm.level).toBe('lost');
    expect(sm.reason).toBe('turned');
    let framesToWeak = 0; while (sm.level === 'lost' && framesToWeak < 200) { sm.update(good); framesToWeak++; }
    expect(framesToWeak).toBeGreaterThan(3);                     // slow recovery
    // "Lost" means the edit itself is failing: a head turn that only WARNS (54 deg) is weak, never lost.
    const sm3 = new HealthSmoother();
    for (let i = 0; i < 40; i++) sm3.update(computeHealth({ ...neutralInput, yawDeg: 55 }));
    expect(sm3.level).toBe('weak');
    for (let i = 0; i < 40; i++) sm3.update(computeHealth({ ...neutralInput, yawDeg: 66 }));
    expect(sm3.level).toBe('lost');
    // A confidence hovering near the good/weak border must not toggle the level every frame.
    const sm2 = new HealthSmoother();
    const edge = (c: number) => ({ confidence: c, quality: c, factors: good.factors, worst: 'turned' as const });
    const levels: string[] = [];
    for (let i = 0; i < 60; i++) levels.push(sm2.update(edge(i % 2 ? 0.76 : 0.84)).level);
    let changes = 0; for (let i = 1; i < levels.length; i++) if (levels[i] !== levels[i - 1]) changes++;
    expect(changes).toBeLessThanOrEqual(2);
  });

  it('a lost face pins the confidence low whatever the other factors say', () => {
    const sm = new HealthSmoother();
    for (let i = 0; i < 30; i++) sm.update(computeHealth(neutralInput));
    sm.update(computeHealth({ ...neutralInput, faceFound: false }));
    expect(sm.confidence).toBeLessThanOrEqual(0.2);
  });
});

describe('tracking measurements', () => {
  const neutral = mouthOfModel(base);

  it('measures the mouth in cm, independent of distance and head turn', () => {
    const live0 = mouthOfLive(landmarksOf(base), W, H, S, 0, neutral);
    expect(live0.openCm).toBeLessThan(0.05);
    expect(live0.widen).toBeCloseTo(1, 1);
    // 3 cm of jaw opening reads as ~3 cm (minus the neutral gap) at a different distance too.
    for (const scale of [1, 1.6]) {
      const lm = landmarksOf(openMouth(base, 3));
      const m = mouthOfLive(lm.map((v, i) => (i % 3 === 2 ? v : 0.5 + (v - 0.5) * scale)), W, H, S * scale, 0, neutral);
      expect(m.openCm).toBeGreaterThan(2.2); expect(m.openCm).toBeLessThan(3.4);
    }
    // Turned 40 deg: the opening and the (foreshortened) width read the same as frontal.
    const t = mouthOfLive(landmarksOf(openMouth(base, 3), 40), W, H, S, 40, neutral);
    const f = mouthOfLive(landmarksOf(openMouth(base, 3), 0), W, H, S, 0, neutral);
    expect(Math.abs(t.openCm - f.openCm)).toBeLessThan(0.4);
    expect(computeHealth({ ...neutralInput, mouthOpenCm: t.openCm, mouthWiden: t.widen }).factors.smile).toBeGreaterThan(0.9);
    // A smile widens the mouth.
    expect(mouthOfLive(landmarksOf(smile(base)), W, H, S, 0, neutral).widen).toBeGreaterThan(1.1);
  });

  it('finds the face box and how close it is to the frame edge', () => {
    const b = faceBox(landmarksOf(base));
    expect(b.x1 - b.x0).toBeGreaterThan(0.2);
    expect(edgeMargin(b)).toBeGreaterThan(0.3);
    expect(edgeMargin({ x0: -0.05, y0: 0.1, x1: 0.35, y1: 0.8 })).toBeLessThan(0);
  });

  it('jitter reads the noise and ignores steady motion', () => {
    const r = rng(9);
    const noisy = new JitterTracker(); let est = 0;
    for (let k = 0; k < 120; k++) est = noisy.update(landmarksOf(base, 0, 1.0, r), W, H);
    expect(est).toBeGreaterThan(0.7); expect(est).toBeLessThan(1.3);
    const moving = new JitterTracker(); let m = 0;
    for (let k = 0; k < 120; k++) { const lm = landmarksOf(base); for (let i = 0; i < 468; i++) lm[i * 3] += (k * 9) / W; m = moving.update(lm, W, H); }
    expect(m).toBeLessThan(0.05); // 270 px/s of steady motion is not shaky
  });

  it('speed is in face widths per second', () => {
    const sp = new SpeedTracker(); let v = 0;
    for (let k = 0; k < 40; k++) { const lm = landmarksOf(base); for (let i = 0; i < 468; i++) lm[i * 3] += (k * 8) / W; v = sp.update(lm, W, H, 400, k * 33.3); }
    expect(v).toBeGreaterThan(0.5); expect(v).toBeLessThan(0.8); // 8 px per 33 ms = 240 px/s = 0.6 face widths per second
  });

  it('counts how much of the face a hand covers', () => {
    const lm = landmarksOf(base);
    const mask = (covers: (u: number, v: number) => boolean) => { const w = 128, h = 72, d = new Uint8Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) d[y * w + x] = covers((x + 0.5) / w, (y + 0.5) / h) ? 255 : 0; return { data: d, width: w, height: h }; };
    expect(coveredFraction(null, lm)).toBe(0);
    expect(coveredFraction(mask(() => false), lm)).toBe(0);
    expect(coveredFraction(mask(() => true), lm)).toBeGreaterThan(0.95);
    const lower = coveredFraction(mask((_u, v) => v > lm[LM.noseTip * 3 + 1]), lm);
    expect(lower).toBeGreaterThan(0.25); expect(lower).toBeLessThan(0.7);
    expect(COVER_SAMPLES.length).toBeGreaterThan(50);
  });

  it('an open mouth (the segmenter calls its inside "not skin") does not count as something covering the face', () => {
    const lm = landmarksOf(base);
    const [x0, x1] = [Math.min(...LM.lipsInner.map((i) => lm[i * 3])), Math.max(...LM.lipsInner.map((i) => lm[i * 3]))];
    const [y0, y1] = [Math.min(...LM.lipsInner.map((i) => lm[i * 3 + 1])), Math.max(...LM.lipsInner.map((i) => lm[i * 3 + 1]))];
    const w = 256, h = 144, d = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const u = (x + 0.5) / w, v = (y + 0.5) / h; if (u >= x0 && u <= x1 && v >= y0 && v <= y1) d[y * w + x] = 255; }
    expect(coveredFraction({ data: d, width: w, height: h }, lm)).toBeLessThan(0.04); // at most a stray vertex or two, never the lip ring
    for (const i of COVER_SAMPLES) expect([...LM.lipsOuter, ...LM.lipsInner]).not.toContain(i);
  });
});

describe('the warp holds up under expressions and head turns (synthetic)', () => {
  const tip = LM.noseTip;
  const neutralWarp = (yaw: number) => computeLiveWarp(base, edited, landmarksOf(base, yaw), W, H, CANONICAL_TRIANGLES);
  const expressions: [string, Float32Array][] = [
    ['mouth open 2 cm (talking)', openMouth(base, 2)], ['mouth wide open 4.5 cm', openMouth(base, 4.5)],
    ['smile', smile(base)], ['frown', frown(base)], ['cheeks puffed', puff(base)], ['eyes closed', squint(base)],
    ['smile + mouth open', openMouth(smile(base), 2.5)],
  ];

  it('never tears, keeps the pose and the fit, and keeps the nose edit attached, for every expression', () => {
    for (const yaw of [0, 25, 45]) {
      const ref = neutralWarp(yaw);
      for (const [name, pos] of expressions) {
        const w = computeLiveWarp(base, edited, landmarksOf(pos, yaw), W, H, CANONICAL_TRIANGLES);
        expect(folds(w), `${name} @${yaw}`).toBe(0);
        expect(w.fitError, `${name} @${yaw}`).toBeLessThan(0.05);                     // rigid points still fit
        expect(Math.abs(w.pose.yawDeg - ref.pose.yawDeg), `${name} @${yaw}`).toBeLessThan(3);
        // The nose edit is unchanged by what the mouth or cheeks do (displacement dst - src in px).
        const d = Math.hypot((w.dstX[tip] - w.srcX[tip]) - (ref.dstX[tip] - ref.srcX[tip]), (w.dstY[tip] - w.srcY[tip]) - (ref.dstY[tip] - ref.srcY[tip]));
        expect(d, `${name} @${yaw}`).toBeLessThan(1.5);
        expect(Number.isFinite(w.maxShiftPx)).toBe(true);
        expect(w.maxShiftPx, `${name} @${yaw}`).toBeLessThan(ref.maxShiftPx * 1.6 + 2);   // no runaway displacement
      }
    }
  });

  it('reports the head pose and scale correctly', () => {
    for (const yaw of [-50, -25, 0, 25, 50]) {
      const w = neutralWarp(yaw);
      expect(Math.abs(w.pose.yawDeg - yaw), `yaw ${yaw}`).toBeLessThan(4);
      expect(Math.abs(w.pose.pitchDeg)).toBeLessThan(4);
      expect(Math.abs(w.pose.rollDeg)).toBeLessThan(4);
      expect(w.pxPerCm / S).toBeGreaterThan(0.9); expect(w.pxPerCm / S).toBeLessThan(1.1);
    }
  });

  it('health reads the synthetic expressions sensibly: talking fine, yawning warned, turned away warned', () => {
    const neutral = mouthOfModel(base);
    const health = (pos: Float32Array, yaw: number) => {
      const lm = landmarksOf(pos, yaw), w = computeLiveWarp(base, edited, lm, W, H, CANONICAL_TRIANGLES);
      const m = mouthOfLive(lm, W, H, w.pxPerCm, w.pose.yawDeg, neutral);
      return computeHealth({ ...neutralInput, fitError: w.fitError, yawDeg: w.pose.yawDeg, pitchDeg: w.pose.pitchDeg, rollDeg: w.pose.rollDeg, mouthOpenCm: m.openCm, mouthWiden: m.widen, faceWidthPx: w.faceWidthPx });
    };
    expect(health(base, 0).confidence).toBeGreaterThan(0.95);
    expect(health(openMouth(base, 1.8), 0).confidence).toBeGreaterThan(0.9);     // talking
    expect(health(smile(base), 0).confidence).toBeGreaterThan(0.9);
    expect(health(frown(base), 0).confidence).toBeGreaterThan(0.9);
    const yawn = health(openMouth(base, 4.5), 0); expect(yawn.confidence).toBeGreaterThan(0.9);
    expect(editFade(yawn.quality)).toBe(1); // a yawn never fades the edit (the warp does not tear)
    const away = health(base, 62); expect(away.confidence).toBeLessThan(0.25); expect(away.worst).toBe('turned');
  });
});


describe('the pose fit ignores points an expression moves', () => {
  it('a raised, frowning brow does not tilt the head pose (trimmed refit)', () => {
    const neutral = computeLiveWarp(base, edited, landmarksOf(base), W, H, CANONICAL_TRIANGLES);
    const brow = new Float32Array(base);
    bump(brow, 8, 1.4, [0, 0.55, 0.15]); bump(brow, 168, 1.0, [0, 0.4, 0.1]); bump(brow, 193, 1.4, [0.15, 0.5, 0.1]); bump(brow, 417, 1.4, [-0.15, 0.5, 0.1]); // brows up, bridge pulled
    const raised = computeLiveWarp(base, edited, landmarksOf(brow), W, H, CANONICAL_TRIANGLES);
    const dPitch = Math.abs(raised.pose.pitchDeg - neutral.pose.pitchDeg), dYaw = Math.abs(raised.pose.yawDeg - neutral.pose.yawDeg), dRoll = Math.abs(raised.pose.rollDeg - neutral.pose.rollDeg);
    const noseMove = Math.hypot(raised.dstX[LM.noseTip] - neutral.dstX[LM.noseTip], raised.dstY[LM.noseTip] - neutral.dstY[LM.noseTip]);
    expect(dPitch).toBeLessThan(1.0);   // measured 0.73 deg (1.32 deg with the plain fit)
    expect(dYaw + dRoll).toBeLessThan(0.1);
    expect(noseMove).toBeLessThan(0.2); // px
  });
});

describe('in-plane roll is not a tracking problem (measured with the real tracker)', () => {
  it('a head rolled 40-60 degrees (a tilted phone, a head on a pillow) keeps full confidence and the full edit', () => {
    for (const roll of [20, 40, 55]) {
      const h = computeHealth({ ...neutralInput, rollDeg: roll });
      expect(h.confidence, `roll ${roll}`).toBe(1);
      expect(editFade(h.quality), `roll ${roll}`).toBe(1);
    }
    expect(computeHealth({ ...neutralInput, rollDeg: 72 }).confidence).toBeLessThan(0.9); // the warning starts well before the tracker's limit
    expect(editFade(computeHealth({ ...neutralInput, rollDeg: 105 }).quality)).toBe(0);     // upside down: the tracker flips (note 22)
  });
});

describe('easing is in time, not in camera frames', () => {
  /** Milliseconds for the shown edit strength to fall below `level` (starting at 1, target 0) with frames every `dt` ms. */
  const fadeOutMs = (dt: number, level: number) => { let s = 1, t = 0; while (s > level) { s += (0 - s) * easeFactor(0.4, dt); t += dt; } return t; };
  const fadeInMs = (dt: number, level: number) => { let s = 0, t = 0; while (s < level) { s += (1 - s) * easeFactor(0.15, dt); t += dt; } return t; };

  it('the same fade takes the same time on a 15, 30 or 60 fps camera', () => {
    for (const level of [0.5, 0.1]) {
      const a = fadeOutMs(1000 / 15, level), b = fadeOutMs(1000 / 30, level), c = fadeOutMs(1000 / 60, level);
      expect(Math.abs(a - b) / b, `fade out to ${level}`).toBeLessThan(0.45); // frames are discrete: 15 fps can only overshoot the level by up to one frame
      expect(Math.abs(c - b) / b, `fade out to ${level}`).toBeLessThan(0.3);
    }
    // the factor itself is exactly time-consistent: two 16.7 ms steps close the same gap as one 33.3 ms step
    const one = easeFactor(0.4, 1000 / 30), two = 1 - (1 - easeFactor(0.4, 1000 / 60)) ** 2;
    expect(two).toBeCloseTo(one, 10);
    expect(easeFactor(0.15, 1000 / 30)).toBeCloseTo(0.15, 10);   // at the design frame rate nothing changed
    expect(fadeInMs(1000 / 15, 0.9)).toBeGreaterThan(fadeOutMs(1000 / 15, 0.1)); // coming back is slower than going away, at any frame rate
  });

  it('survives silly frame gaps (a stall, a zero or NaN time step)', () => {
    for (const dt of [0, -5, NaN, 5000]) { const f = easeFactor(0.4, dt); expect(f).toBeGreaterThan(0); expect(f).toBeLessThan(1); }
  });

  it('the health smoother falls as fast on a slow camera as on a fast one', () => {
    const fallTime = (dt: number) => {
      const sm = new HealthSmoother(); const bad = { ...computeHealth({ ...neutralInput, yawDeg: 72 }) }; let t = 0;
      while (sm.update(bad, dt).confidence > 0.5 && t < 5000) t += dt;
      return t;
    };
    const a = fallTime(1000 / 15), b = fallTime(1000 / 30);
    expect(Math.abs(a - b)).toBeLessThanOrEqual(1000 / 15 + 1);
  });
});
