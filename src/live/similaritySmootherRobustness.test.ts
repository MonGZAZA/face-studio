/**
 * The similarity smoother takes the rigid landmarks' first-seen layout as its reference for scale and roll. Measured (+-30 deg turn, 0.25 px noise,
 * rms px against the truth after 2 s): the first frame at yaw 0 / 25 / 40 / -40 deg gives 0.43 / 0.42 / 0.42 / 0.45; a reset in mid-run 0.45; a different
 * person (mesh 8% wider, nose 15% longer) stepping in with no reset 0.45, with a reset 0.46. So the choice of reference frame does not matter.
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { LIVE_SIM, SimilaritySmoother, liveBetaPerPoint } from './oneEuro';

const W = 1280, H = 720, S = 24, FPS = 30;
const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
function rng(seed: number) { let s = seed; return () => { s = (s * 16807) % 2147483647; return s / 2147483647; }; }
const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(Math.max(1e-9, r()))) * Math.cos(2 * Math.PI * r());
function at(face: Float32Array, yawDeg: number, pitchDeg: number, sigma: number, r: () => number, scale = 1, ox = 0): Float32Array {
  const a = (yawDeg * Math.PI) / 180, b = (pitchDeg * Math.PI) / 180, ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
  const lm = new Float32Array(478 * 3);
  for (let i = 0; i < 468; i++) {
    const x0 = face[i * 3], y0 = face[i * 3 + 1], z0 = face[i * 3 + 2];
    const x1 = ca * x0 + sa * z0, z1 = -sa * x0 + ca * z0, y2 = cb * y0 - sb * z1, z2 = sb * y0 + cb * z1;
    lm[i * 3] = (W / 2 + ox + scale * S * x1 + sigma * gauss(r)) / W; lm[i * 3 + 1] = (H / 2 - scale * S * y2 + sigma * gauss(r)) / H; lm[i * 3 + 2] = (-scale * S * z2) / W;
  }
  return lm;
}
const sc: [number, number, number] = [W, H, W];
function rmsRun(startYaw: number, motion: (t: number) => [number, number], frames = 180, resetAt = -1, swapAt = -1): number {
  const r = rng(5);
  const sm = new SimilaritySmoother(LM.rigid, LIVE_SIM, liveBetaPerPoint(base));
  // a different person: the same mesh made 8% wider and the nose 15% longer
  const other = new Float32Array(base); for (let i = 0; i < 468; i++) { other[i * 3] *= 1.08; other[i * 3 + 2] *= 1.15; }
  let se = 0, n = 0;
  for (let k = 0; k < frames; k++) {
    const t = k / FPS; const [yaw, pitch] = k < 1 ? [startYaw, 0] : motion(t);
    const face = swapAt >= 0 && k >= swapAt ? other : base;
    if (k === resetAt) sm.reset();
    const lm = sm.filter(at(face, yaw, pitch, 0.25, r), (k * 1000) / FPS, sc);
    if (k < 60) continue;
    const truth = at(face, yaw, pitch, 0, rng(1));
    for (const p of [LM.noseTip, LM.chin, LM.cheekLeft, LM.cheekRight, LM.mouthCornerLeft]) { se += ((lm[p * 3] - truth[p * 3]) * W) ** 2 + ((lm[p * 3 + 1] - truth[p * 3 + 1]) * H) ** 2; n++; }
  }
  return Math.sqrt(se / n);
}
describe('SimilaritySmoother reference layout', () => {
  const sweep = (t: number): [number, number] => [30 * Math.sin(2 * Math.PI * 0.3 * t), 0];
  const frontal = rmsRun(0, sweep);
  it('does not care whether the first frame is a turned face', () => {
    for (const y of [25, 40, -40]) expect(rmsRun(y, sweep), 'first frame at yaw ' + y).toBeLessThan(frontal + 0.1);
  });
  it('survives a reset (face lost and found again) and a different person stepping in', () => {
    expect(rmsRun(0, sweep, 180, 90)).toBeLessThan(frontal + 0.1);
    expect(rmsRun(0, sweep, 180, -1, 90)).toBeLessThan(frontal + 0.15);
    expect(rmsRun(0, sweep, 180, 90, 90)).toBeLessThan(frontal + 0.15);
    expect(frontal).toBeLessThan(0.7);
  });
});
