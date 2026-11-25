import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { computeLiveWarp } from './liveWarp';

const W = 1280, H = 720;
const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));

/** Synthetic live landmarks: the face seen frontally (or turned by yawDeg), s px per cm, centred. */
function liveLandmarks(yawDeg = 0, s = 22): Float32Array {
  const c = Math.cos((yawDeg * Math.PI) / 180), sn = Math.sin((yawDeg * Math.PI) / 180);
  const lm = new Float32Array(478 * 3);
  for (let i = 0; i < 468; i++) {
    const x0 = base[i * 3], y = base[i * 3 + 1], z0 = base[i * 3 + 2];
    const x = c * x0 + sn * z0, z = -sn * x0 + c * z0;
    lm[i * 3] = (W / 2 + s * x) / W;
    lm[i * 3 + 1] = (H / 2 - s * y) / H;
    lm[i * 3 + 2] = (-s * z) / W;
  }
  return lm;
}

function nudge(id: number, d: [number, number, number]): Float32Array {
  const e = new Float32Array(base);
  e[id * 3] += d[0]; e[id * 3 + 1] += d[1]; e[id * 3 + 2] += d[2];
  return e;
}

describe('live mirror warp', () => {
  it('leaves the frame untouched when nothing is edited', () => {
    const w = computeLiveWarp(base, base, liveLandmarks(), W, H, CANONICAL_TRIANGLES);
    expect(w.maxShiftPx).toBeLessThan(1e-6);
    expect(w.rmsPx).toBeLessThan(0.5); // the model fits its own projection
  });

  it('moves an edited point the right way in the image, scaled to the face size', () => {
    const tip = LM.noseTip;
    const e = nudge(tip, [0, -0.2, 0]); // 2 mm down
    const w = computeLiveWarp(base, e, liveLandmarks(0, 22), W, H, CANONICAL_TRIANGLES);
    const dy = w.dstY[tip] - w.srcY[tip], dx = w.dstX[tip] - w.srcX[tip];
    expect(dy).toBeGreaterThan(0.2 * 22 * 0.8); // image y is down
    expect(Math.abs(dx)).toBeLessThan(0.5);
    // Bigger face in frame = bigger shift.
    const near = computeLiveWarp(base, e, liveLandmarks(0, 40), W, H, CANONICAL_TRIANGLES);
    expect(near.dstY[tip] - near.srcY[tip]).toBeGreaterThan(dy * 1.5);
  });

  it('follows head turns: forward nose projection shifts sideways in a turned view', () => {
    const tip = LM.noseTip;
    const e = nudge(tip, [0, 0, 0.3]);
    const front = computeLiveWarp(base, e, liveLandmarks(0), W, H, CANONICAL_TRIANGLES);
    const turned = computeLiveWarp(base, e, liveLandmarks(40), W, H, CANONICAL_TRIANGLES);
    expect(Math.abs(front.dstX[tip] - front.srcX[tip])).toBeLessThan(1);
    expect(Math.abs(turned.dstX[tip] - turned.srcX[tip])).toBeGreaterThan(2);
  });

  it('keeps the outer frame fixed (no seam) and blends with strength', () => {
    const e = new Float32Array(base);
    for (let i = 0; i < 468; i++) e[i * 3] *= 0.95; // slimmer face
    const w = computeLiveWarp(base, e, liveLandmarks(), W, H, CANONICAL_TRIANGLES);
    expect(w.maxShiftPx).toBeGreaterThan(1);
    // Vertices outside the moving rings never move.
    let movedOuter = 0;
    for (let i = 0; i < w.vertexCount; i++) {
      const r = Math.hypot(w.srcX[i] - W / 2, w.srcY[i] - H / 2);
      if (r > 330 && Math.hypot(w.dstX[i] - w.srcX[i], w.dstY[i] - w.srcY[i]) > 1e-9) movedOuter++;
    }
    expect(movedOuter).toBe(0);
    const half = computeLiveWarp(base, e, liveLandmarks(), W, H, CANONICAL_TRIANGLES, 0.5);
    expect(half.maxShiftPx).toBeCloseTo(w.maxShiftPx / 2, 1);
    expect(computeLiveWarp(base, e, liveLandmarks(), W, H, CANONICAL_TRIANGLES, 0).maxShiftPx).toBeLessThan(1e-9);
  });

  it('every triangle index is valid and the band is drawn before the face', () => {
    const w = computeLiveWarp(base, base, liveLandmarks(), W, H, CANONICAL_TRIANGLES);
    for (const t of [...w.bandTris, ...w.faceTris]) expect(t).toBeLessThan(w.vertexCount);
    expect(w.faceTris.length).toBe(CANONICAL_TRIANGLES.length);
    expect(w.bandTris.length).toBeGreaterThan(0);
  });
});
