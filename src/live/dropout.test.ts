import { describe, expect, it } from 'vitest';
import { HOLD_MS, RESET_AFTER_MS, holdLastWarp, resetOnReturn } from './dropout';

/** The old frame-count rule: hold while missed <= 4, reset when the face returns after missed > 5. */
const oldHold = (missed: number) => missed <= 4;
const oldReset = (missed: number) => missed > 5;

describe('dropout policy in time', () => {
  it('holds a 100 ms blip at every camera rate (the old rule flashed the unedited face above ~40 fps)', () => {
    for (const fps of [15, 30, 60, 120]) {
      const frameMs = 1000 / fps; const missed = Math.floor(100 / frameMs) || 1;
      expect(holdLastWarp(missed, missed * frameMs)).toBe(true);
    }
    expect(oldHold(Math.round(100 / (1000 / 60)))).toBe(false); // 6 frames at 60 fps: the old rule had already dropped the edit
  });
  it('drops the edit for a real loss at every rate, after about the same time', () => {
    for (const fps of [30, 60, 120]) {
      const frameMs = 1000 / fps; let m = 0; while (holdLastWarp(m + 1, (m + 1) * frameMs)) m++;
      expect((m + 1) * frameMs).toBeLessThan(HOLD_MS + frameMs + 1);
    }
    expect(holdLastWarp(1, 400)).toBe(true);   // a 2.5 fps camera: one missed frame is still held
    expect(holdLastWarp(2, 800)).toBe(false);
  });
  it('restarts the smoothers after a loss of ~170 ms or more, not after a blip', () => {
    expect(resetOnReturn(3, 100)).toBe(false);
    expect(resetOnReturn(6, 200)).toBe(true);
    expect(resetOnReturn(1, 500)).toBe(false); // a single missed frame on a slow camera is not a loss
    expect(oldReset(6)).toBe(true);
    expect(RESET_AFTER_MS).toBeGreaterThan(HOLD_MS);
  });
});
