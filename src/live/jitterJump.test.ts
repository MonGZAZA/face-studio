/**
 * The jitter estimate (second difference of the rigid landmarks, smoothed per frame) read a face that JUMPS (another person's face taking over
 * the tracker, the track re-acquiring) as huge shake and needed ~30 frames to settle: "Lost - tracking is shaky" long after the user was back
 * and steady. A jump of more than a third of the face's width in one frame is a discontinuity, not jitter: the estimate restarts.
 * (docs/RESEARCH_NOTES.md, note 50)
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { JitterTracker } from './liveMetrics';

const W = 1280, H = 720, S = 24;
function rng(seed: number) { let s = seed; return () => { s = (s * 16807) % 2147483647; return s / 2147483647; }; }
function frame(ox: number, k: number, r: () => number, sigma = 0.2): Float32Array {
  const lm = new Float32Array(478 * 3);
  for (let i = 0; i < 468; i++) {
    lm[i * 3] = (W / 2 + ox + k * S * CANONICAL_POSITIONS[i * 3] + sigma * (r() - 0.5) * 3.4) / W;
    lm[i * 3 + 1] = (H / 2 - k * S * CANONICAL_POSITIONS[i * 3 + 1] + sigma * (r() - 0.5) * 3.4) / H;
  }
  return lm;
}

/** frames until the estimate is back under `limit` px after a jump (to another face place / size) at frame 40, or -1. */
export function settleFrames(jump: { ox: number; k: number }, limit = 0.5, n = 120): { peak: number; frames: number } {
  const r = rng(3), j = new JitterTracker();
  let peak = 0, frames = -1;
  for (let f = 0; f < n; f++) {
    const after = f >= 40;
    const v = j.update(after ? frame(jump.ox, jump.k, r) : frame(0, 1, r), W, H);
    if (after) { peak = Math.max(peak, v); if (frames < 0 && v < limit) frames = f - 40; }
  }
  return { peak, frames };
}

describe('jitter estimate across a jump', () => {
  it('a steady face reads about its own noise', () => {
    const r = rng(1), j = new JitterTracker(); let v = 0;
    for (let f = 0; f < 80; f++) v = j.update(frame(0, 1, r), W, H);
    expect(v).toBeLessThan(0.5);
  });
  it('settles within a few frames after a jump to another face place and size', () => {
    const a = settleFrames({ ox: 300, k: 0.8 }), b = settleFrames({ ox: -250, k: 1.3 });
    console.log('jump settle', a, b);
    expect(a.frames).toBeGreaterThanOrEqual(0); expect(a.frames).toBeLessThanOrEqual(8);
    expect(b.frames).toBeGreaterThanOrEqual(0); expect(b.frames).toBeLessThanOrEqual(8);
  });
  it('real head motion is not mistaken for a jump (0.1 face-width per frame)', () => {
    const r = rng(2), j = new JitterTracker(); let v = 0;
    for (let f = 0; f < 60; f++) v = j.update(frame(Math.sin(f / 4) * 30, 1, r, 0.2), W, H);
    expect(v).toBeLessThan(1.5);
  });
});
