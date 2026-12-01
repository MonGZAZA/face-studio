/**
 * Live mirror stress test: the warp must never tear. Tearing = a warp-mesh triangle that flips
 * orientation (folds over) between the camera frame and the warped frame. Checked for every preset and
 * every single slider pushed to both ends, at several head angles, in natural mode (what users get).
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { createEditEngine } from '../edit';
import { CONTROL_SPECS, PRESETS } from '../edit/controls';
import { computeLiveWarp, untangle, type LiveWarpFrame } from './liveWarp';

const W = 1280, H = 720, S = 24;
const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
const engine = createEditEngine({
  positions: new Float32Array(CANONICAL_POSITIONS), uvs: new Float32Array(936), triangles: CANONICAL_TRIANGLES,
  texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) }, coverage: new Uint8Array(1), source: 'sample',
  stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 },
} as never);

function landmarks(yawDeg: number, pitchDeg = 0): Float32Array {
  const a = (yawDeg * Math.PI) / 180, b = (pitchDeg * Math.PI) / 180;
  const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
  const lm = new Float32Array(478 * 3);
  for (let i = 0; i < 468; i++) {
    const x0 = base[i * 3], y0 = base[i * 3 + 1], z0 = base[i * 3 + 2];
    const x = ca * x0 + sa * z0, z1 = -sa * x0 + ca * z0;
    const y = cb * y0 - sb * z1, z = sb * y0 + cb * z1;
    lm[i * 3] = (W / 2 + S * x) / W; lm[i * 3 + 1] = (H / 2 - S * y) / H; lm[i * 3 + 2] = (-S * z) / W;
  }
  return lm;
}

/** Triangles of the drawn mesh (band + face) whose orientation flips from source to warped. */
function folds(w: LiveWarpFrame): { band: number; face: number; worst: number } {
  const area = (X: Float64Array, Y: Float64Array, a: number, b: number, c: number) => (X[b] - X[a]) * (Y[c] - Y[a]) - (X[c] - X[a]) * (Y[b] - Y[a]);
  const count = (tris: Uint32Array) => {
    let pos = 0, neg = 0;
    for (let t = 0; t < tris.length; t += 3) { const s = area(w.srcX, w.srcY, tris[t], tris[t + 1], tris[t + 2]); if (s > 0) pos += s; else neg -= s; }
    const front = pos >= neg ? 1 : -1;
    let n = 0;
    for (let t = 0; t < tris.length; t += 3) {
      const s0 = area(w.srcX, w.srcY, tris[t], tris[t + 1], tris[t + 2]) * front;
      const s1 = area(w.dstX, w.dstY, tris[t], tris[t + 1], tris[t + 2]) * front;
      // Only triangles that are visible (front-facing, not edge-on) in the camera view can tear.
      if (s0 < 3) continue;
      if (s1 < 0) n++;
    }
    return n;
  };
  return { band: count(w.bandTris), face: count(w.faceTris), worst: w.maxShiftPx };
}

describe('live warp never tears', () => {
  const angles: [number, number][] = [[0, 0], [25, 0], [-30, 8], [0, -12]];

  it('every preset, at every head angle', () => {
    for (const p of PRESETS) {
      const edited = engine.apply(p.params).positions;
      for (const [yaw, pitch] of angles) {
        const f = folds(computeLiveWarp(base, edited, landmarks(yaw, pitch), W, H, CANONICAL_TRIANGLES, { rigidFit: true }));
        expect(f.band, `${p.id} yaw ${yaw}: band folds`).toBe(0);
        expect(f.face, `${p.id} yaw ${yaw}: face folds`).toBe(0);
      }
    }
  });

  it('every single slider at both ends (natural mode)', () => {
    const bad: string[] = [];
    for (const c of CONTROL_SPECS) {
      for (const v of [-1, 1]) {
        const edited = engine.apply({ [c.id]: v }).positions;
        const f = folds(computeLiveWarp(base, edited, landmarks(0, 0), W, H, CANONICAL_TRIANGLES));
        if (f.band > 0 || f.face > 0) bad.push(`${c.id}=${v}: band ${f.band}, face ${f.face}`);
      }
    }
    expect(bad, bad.join('\n')).toEqual([]);
  });

  it('untangle relaxes only folded visible triangles and leaves the rest of the edit alone', () => {
    // One front-facing triangle pushed through itself, plus a far-away vertex moved freely.
    const srcX = Float64Array.from([0, 10, 0, 100]), srcY = Float64Array.from([0, 0, 10, 100]);
    const dstX = Float64Array.from([0, 10, 8, 120]), dstY = Float64Array.from([0, 0, -6, 90]);
    const n = untangle(srcX, srcY, dstX, dstY, [0, 1, 2], 99);
    expect(n).toBe(1);
    expect((dstX[1] - dstX[0]) * (dstY[2] - dstY[0]) - (dstX[2] - dstX[0]) * (dstY[1] - dstY[0])).toBeGreaterThan(0);
    expect(dstX[3]).toBe(120); expect(dstY[3]).toBe(90); // not in a folded triangle: untouched
    expect(dstX[2]).toBeGreaterThan(0); // relaxed, not reset
  });

  it('a close selfie (big face in frame) with the strongest look still has no band folds', () => {
    const strong = engine.apply({ 'face.vline': 1, 'jaw.width': -1, 'chin.length': 1, 'nose.width': -1, 'eyes.size': 1 }).positions;
    const f = folds(computeLiveWarp(base, strong, landmarks(0, 0).map((v, i) => (i % 3 === 2 ? v : 0.5 + (v - 0.5) * 1.8)), W, H, CANONICAL_TRIANGLES));
    expect(f.band).toBe(0);
  });
});
