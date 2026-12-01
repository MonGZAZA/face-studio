/**
 * A phone turned sideways (or a camera switch) changes the video size mid-session. Measured: after a landscape -> portrait flip (the face landing
 * elsewhere and 30% bigger) the smoother is within 0.6 px on the first frame and 0.23 px rms over the next 15, with or without a reset, so it needs
 * none (note 36: no clear win, not added). What does go stale is the hand / person mask grid, made for the old frame shape: it is dropped
 * (docs/RESEARCH_NOTES.md, note 45).
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { maskFitsFrame } from './occlusion';
import { LIVE_SIM, SimilaritySmoother, liveBetaPerPoint } from './oneEuro';

const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
const S = 24, FPS = 30;
function rng(seed: number) { let s = seed; return () => { s = (s * 16807) % 2147483647; return s / 2147483647; }; }
const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(Math.max(1e-9, r()))) * Math.cos(2 * Math.PI * r());
function face(W: number, H: number, sigma: number, r: () => number, ox = 0, oy = 0, k = 1): Float32Array {
  const lm = new Float32Array(478 * 3);
  for (let i = 0; i < 468; i++) {
    lm[i * 3] = (W / 2 + ox + k * S * base[i * 3] + sigma * gauss(r)) / W; lm[i * 3 + 1] = (H / 2 + oy - k * S * base[i * 3 + 1] + sigma * gauss(r)) / H; lm[i * 3 + 2] = (-k * S * base[i * 3 + 2]) / W;
  }
  return lm;
}
const PTS = [LM.noseTip, LM.chin, LM.cheekLeft, LM.cheekRight, LM.mouthCornerLeft];

/** rms px error over `n` frames after the flip; `resetOnFlip` mirrors what LiveMirror does. */
export function flipError(resetOnFlip: boolean, n = 15): { first: number; rms: number } {
  const r = rng(9);
  const sm = new SimilaritySmoother(LM.rigid, LIVE_SIM, liveBetaPerPoint(base));
  let se = 0, c = 0, first = 0;
  for (let k = 0; k < 60 + n; k++) {
    const flipped = k >= 60;
    const [W, H] = flipped ? [720, 1280] : [1280, 720];
    if (flipped && k === 60 && resetOnFlip) sm.reset();
    const g = flipped ? [-150, 120, 1.3] : [200, 0, 1]; // the face lands elsewhere, and bigger, in the new frame
    const lm = sm.filter(face(W, H, 0.25, r, g[0], g[1], g[2]), (k * 1000) / FPS, [W, H, W]);
    if (!flipped) continue;
    const truth = face(W, H, 0, rng(1), g[0], g[1], g[2]);
    let e = 0;
    for (const p of PTS) e += ((lm[p * 3] - truth[p * 3]) * W) ** 2 + ((lm[p * 3 + 1] - truth[p * 3 + 1]) * H) ** 2;
    if (k === 60) first = Math.sqrt(e / PTS.length);
    se += e; c += PTS.length;
  }
  return { first, rms: Math.sqrt(se / c) };
}

describe('video size change mid-session', () => {
  it('the smoother absorbs it on its own: a reset would not win (kept as it is)', () => {
    const without = flipError(false), withReset = flipError(true);
    expect(without.first).toBeLessThan(1);       // the very first frame in the new layout
    expect(without.rms).toBeLessThan(0.5);       // and the 15 frames after it: no glide
    expect(withReset.rms).toBeLessThan(0.5);
  });
  it('a mask made for the old frame shape is dropped, a matching one kept', () => {
    expect(maskFitsFrame(null, 1280, 720)).toBe(true);
    expect(maskFitsFrame({ width: 512, height: 288 }, 1280, 720)).toBe(true);
    expect(maskFitsFrame({ width: 512, height: 288 }, 720, 1280)).toBe(false);
    expect(maskFitsFrame({ width: 256, height: 256 }, 640, 480)).toBe(false);
  });
});
