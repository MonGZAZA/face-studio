/**
 * Health limits against natural 3D head motions (a synthetic head: the scanned mesh turned, nodded and tilted, 0.25 px landmark noise): slow looks,
 * a normal turn (+-40 deg at 0.4 Hz), a quick turn (0.8 Hz), shaking the head 'no' (+-25 deg at 1.5 Hz), nodding 'yes', and a tilt. The jitter factor reads
 * the head's acceleration as shakiness (measured 0.24 px still, 0.28 normal turn, 0.57 quick turn, 1.04 shaking 'no') and the speed factor starts at
 * 1.6 face-widths per second (the head shake peaks at 1.64): none of them lowers the confidence, so the warnings only fire on real trouble.
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { computeHealth } from './liveHealth';
import { JitterTracker, SpeedTracker } from './liveMetrics';
import { computeLiveWarp } from './liveWarp';

const W = 1280, H = 720, S = 24, FPS = 30;
const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
function rng(seed: number) { let s = seed; return () => { s = (s * 16807) % 2147483647; return s / 2147483647; }; }
const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(Math.max(1e-9, r()))) * Math.cos(2 * Math.PI * r());
function at(yawDeg: number, pitchDeg: number, sigma: number, r: () => number, rollDeg = 0): Float32Array {
  const a = (yawDeg * Math.PI) / 180, b = (pitchDeg * Math.PI) / 180, c = (rollDeg * Math.PI) / 180, ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b), cc = Math.cos(c), sc = Math.sin(c);
  const lm = new Float32Array(478 * 3);
  for (let i = 0; i < 468; i++) {
    const x0 = base[i * 3], y0 = base[i * 3 + 1], z0 = base[i * 3 + 2];
    const x1 = ca * x0 + sa * z0, z1 = -sa * x0 + ca * z0, y2 = cb * y0 - sb * z1, z2 = sb * y0 + cb * z1;
    const x3 = cc * x1 - sc * y2, y3 = sc * x1 + cc * y2;
    lm[i * 3] = (W / 2 + S * x3 + sigma * gauss(r)) / W; lm[i * 3 + 1] = (H / 2 - S * y3 + sigma * gauss(r)) / H; lm[i * 3 + 2] = (-S * z2) / W;
  }
  return lm;
}
describe('natural head motions never trigger a tracking warning', () => {
  const motions: [string, (t: number) => [number, number, number]][] = [
    ['look left-right slowly', (t) => [30 * Math.sin(2 * Math.PI * 0.2 * t), 0, 0]],
    ['normal turn', (t) => [40 * Math.sin(2 * Math.PI * 0.4 * t), 0, 0]],
    ['quick turn', (t) => [40 * Math.sin(2 * Math.PI * 0.8 * t), 0, 0]],
    ['shaking head no', (t) => [25 * Math.sin(2 * Math.PI * 1.5 * t), 0, 0]],
    ['nodding yes', (t) => [0, 15 * Math.sin(2 * Math.PI * 1.5 * t), 0]],
    ['head tilt', (t) => [0, 0, 20 * Math.sin(2 * Math.PI * 0.5 * t)]],
  ];
  for (const [name, motion] of motions) {
    it(name + ': full confidence throughout', () => {
      const r = rng(3), jit = new JitterTracker(), spd = new SpeedTracker();
      let minConf = 1;
      for (let k = 0; k < 150; k++) {
        const [yaw, pitch, roll] = motion(k / FPS), lm = at(yaw, pitch, 0.25, r, roll);
        const jitter = jit.update(lm, W, H), w = computeLiveWarp(base, base, lm, W, H, CANONICAL_TRIANGLES);
        const speed = spd.update(lm, W, H, w.faceWidthPx, (k * 1000) / FPS);
        if (k < 30) continue;
        const h = computeHealth({ faceFound: true, fitError: w.fitError, yawDeg: w.pose.yawDeg, pitchDeg: w.pose.pitchDeg, rollDeg: w.pose.rollDeg, mouthOpenCm: 0, mouthWiden: 1, jitterPx: jitter, faceWidthPx: w.faceWidthPx, frameWidthPx: H, edgeMargin: 0.8, speed, covered: 0, skinLuma: 0.5 });
        minConf = Math.min(minConf, h.confidence);
      }
      expect(minConf).toBeGreaterThan(0.95);
    });
  }
});
