import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { ACCESSORIES, capGeometry, drawAccessory, glassesGeometry, headFrame } from './accessories';

const W = 1280, H = 720;

/** The canonical face posed by yaw / pitch / roll (degrees) at `pxPerCm`, as normalised tracker landmarks (orthographic, MediaPipe axes). */
function posed(yaw: number, pitch: number, roll: number, pxPerCm = 28, cx = 640, cy = 360): Float32Array {
  const [a, b, c] = [yaw, pitch, roll].map((d) => (d * Math.PI) / 180);
  const out = new Float32Array(468 * 3);
  for (let i = 0; i < 468; i++) {
    let x = CANONICAL_POSITIONS[i * 3], y = CANONICAL_POSITIONS[i * 3 + 1], z = CANONICAL_POSITIONS[i * 3 + 2];
    [x, z] = [x * Math.cos(a) + z * Math.sin(a), -x * Math.sin(a) + z * Math.cos(a)];       // yaw about y
    [y, z] = [y * Math.cos(b) - z * Math.sin(b), y * Math.sin(b) + z * Math.cos(b)];        // pitch about x
    [x, y] = [x * Math.cos(c) - y * Math.sin(c), x * Math.sin(c) + y * Math.cos(c)];        // roll about z
    out[i * 3] = (cx + x * pxPerCm) / W; out[i * 3 + 1] = (cy - y * pxPerCm) / H; out[i * 3 + 2] = (-z * pxPerCm) / W;
  }
  return out;
}
const img = (lm: Float32Array, i: number): [number, number] => [lm[i * 3] * W, lm[i * 3 + 1] * H];
const mid = (p: [number, number], q: [number, number]): [number, number] => [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
const width = (pts: [number, number][]) => Math.max(...pts.map((p) => p[0])) - Math.min(...pts.map((p) => p[0]));
const height = (pts: [number, number][]) => Math.max(...pts.map((p) => p[1])) - Math.min(...pts.map((p) => p[1]));

describe('3D accessories: head fit and placement', () => {
  const POSES: [number, number, number][] = [[0, 0, 0], [25, 0, 0], [-25, 0, 0], [40, 0, 0], [0, 15, 0], [0, -15, 0], [0, 0, 20], [20, 10, -15]];
  it('the head fit recovers the pose and scale (the lenses land on the eyes at every angle)', () => {
    for (const [y, p, r] of POSES) {
      const lm = posed(y, p, r);
      const hf = headFrame(lm, W, H)!;
      expect(hf.pxPerCm).toBeCloseTo(28, 0);
      const g = glassesGeometry(hf);
      const eyeD = Math.hypot(img(lm, 33)[0] - img(lm, 263)[0], img(lm, 33)[1] - img(lm, 263)[1]);
      const eyes = [mid(img(lm, 33), img(lm, 133)), mid(img(lm, 362), img(lm, 263))];
      for (let k = 0; k < 2; k++) {
        // The lens centre is on the eye, in front of it on the lens plane: off by at most a few % of the eye distance in the picture.
        const e = Math.hypot(g.centres[k][0] - eyes[k][0], g.centres[k][1] - eyes[k][1]) / eyeD;
        expect(e, `pose ${y}/${p}/${r} lens ${k}`).toBeLessThan(y === 40 ? 0.2 : 0.12);
      }
    }
  });
  it('is symmetric face-on and foreshortens the far lens when the head turns; the far temple is hidden', () => {
    const g0 = glassesGeometry(headFrame(posed(0, 0, 0), W, H)!);
    expect(width(g0.lenses[0]) / width(g0.lenses[1])).toBeCloseTo(1, 2);
    expect(g0.templeVisible).toEqual([true, true]);
    for (const yaw of [30, -30]) {
      const g = glassesGeometry(headFrame(posed(yaw, 0, 0), W, H)!);
      const [w0, w1] = [width(g.lenses[0]), width(g.lenses[1])];
      // Turned 30 degrees: one lens is clearly narrower, and exactly one temple shows (on the side that turns towards the camera).
      expect(Math.max(w0, w1) / Math.min(w0, w1)).toBeGreaterThan(1.1);
      expect(g.templeVisible.filter(Boolean).length).toBe(1);
      const near = w0 > w1 ? 0 : 1;
      expect(g.templeVisible[near]).toBe(true);
    }
  });
  it('nodding shortens the lenses vertically, and the frame thickness follows the distance', () => {
    const h0 = height(glassesGeometry(headFrame(posed(0, 0, 0), W, H)!).lenses[0]);
    const h30 = height(glassesGeometry(headFrame(posed(0, 30, 0), W, H)!).lenses[0]);
    expect(h30 / h0).toBeLessThan(0.95);
    const near = glassesGeometry(headFrame(posed(0, 0, 0, 40), W, H)!).frameWidth, far = glassesGeometry(headFrame(posed(0, 0, 0, 20), W, H)!).frameWidth;
    expect(near / far).toBeCloseTo(2, 1);
  });
  it('the beanie sits on the head: above the eyes, covering the forehead top, wider than the temples', () => {
    for (const [y, p, r] of POSES) {
      const lm = posed(y, p, r);
      const c = capGeometry(headFrame(lm, W, H)!);
      const ys = c.crown.map((q) => q[1]);
      const eyeY = (img(lm, 33)[1] + img(lm, 263)[1]) / 2;
      expect(Math.max(...ys), `pose ${y}/${p}/${r}`).toBeLessThan(eyeY);
      expect(c.cuff.length).toBeGreaterThan(8);
      if (r === 0) {
        expect(Math.min(...ys)).toBeLessThan(img(lm, 10)[1]);
        expect(width(c.crown)).toBeGreaterThan(Math.abs(img(lm, 356)[0] - img(lm, 127)[0]) * (y === 40 ? 0.8 : 1));
      }
    }
  });
});

/** A context that records which drawing calls were made (no pixels needed). */
function recorder() {
  const calls: string[] = [];
  const grad = { addColorStop: () => undefined };
  const ctx = new Proxy({}, {
    get: (_t, k: string) => (k === 'createLinearGradient' || k === 'createRadialGradient' ? () => grad : () => { calls.push(k); }),
    set: () => true,
    has: () => true,
  }) as unknown as CanvasRenderingContext2D;
  return { ctx, calls };
}

describe('virtual accessories: drawing', () => {
  it('draws nothing for "none" or without a face, and always clears the overlay first', () => {
    for (const lm of [posed(0, 0, 0), null]) { const r = recorder(); drawAccessory(r.ctx, 'none', lm, W, H); expect(r.calls).toEqual(['clearRect']); }
    const r = recorder(); drawAccessory(r.ctx, 'glasses', null, W, H); expect(r.calls).toEqual(['clearRect']);
  });
  it('every accessory draws on a tracked face, and a hand mask erases it', () => {
    for (const k of ACCESSORIES.filter((a) => a !== 'none')) {
      const r = recorder(); drawAccessory(r.ctx, k, posed(10, 5, 0), W, H);
      expect(r.calls.filter((c) => c === 'fill' || c === 'stroke').length, k).toBeGreaterThan(2);
      const r2 = recorder(); drawAccessory(r2.ctx, k, posed(10, 5, 0), W, H, { hands: {} as CanvasImageSource });
      expect(r2.calls[r2.calls.length - 2], k).toBe('drawImage');
    }
  });
});
