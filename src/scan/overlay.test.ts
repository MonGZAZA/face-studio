import { describe, expect, it } from 'vitest';
import { coverMapping, groupFill, pointerAngle, ringTicks, tickLit } from './overlay';
import { BINS } from './captureController';

describe('coverMapping', () => {
  it('round-trips and mirrors horizontally', () => {
    const m = coverMapping(720, 1280, 390, 844, true);
    const [x, y] = m.toScreen(0.25, 0.4);
    const [u, v] = m.toFrame(x, y);
    expect(u).toBeCloseTo(0.25, 6);
    expect(v).toBeCloseTo(0.4, 6);
    // Mirrored: a point on the frame's left half is drawn on the screen's right half.
    expect(x).toBeGreaterThan(195);
    expect(m.toScreen(0.5, 0.5)).toEqual([195, 422]);
  });

  it('covers the box (crops the overflow, never letterboxes)', () => {
    const m = coverMapping(1280, 720, 390, 844, false);
    const [x0] = m.toScreen(0, 0), [x1, y1] = m.toScreen(1, 1);
    expect(x0).toBeLessThanOrEqual(0);
    expect(x1).toBeGreaterThanOrEqual(390);
    expect(y1).toBeCloseTo(844, 6);
  });
});

describe('ring', () => {
  const ticks = ringTicks(72);
  it('has four arcs and gaps', () => {
    const groups = new Set(ticks.map((t) => t.group));
    expect([...groups].sort()).toEqual(['down', 'gap', 'screenLeft', 'screenRight', 'up']);
    expect(ticks.find((t) => t.angle === 180)!.group).toBe('screenLeft');
    expect(ticks.find((t) => t.angle === 0)!.group).toBe('screenRight');
    expect(ticks.find((t) => t.angle === 90)!.group).toBe('up');
  });

  it('fills side arcs from the centre outward; subject-left bins light the screen-left arc', () => {
    const bins = BINS.map((b) => ({ id: b.id, side: b.side, filled: b.id === 'y1' || b.id === 'y2' }));
    const fill = groupFill(bins);
    expect(fill.screenLeft).toBeCloseTo(2 / 5, 6); // 2 of the 5 subject-left bins
    expect(fill.screenRight).toBe(0);
    const lit = ticks.filter((t) => tickLit(t, fill));
    expect(lit.every((t) => t.group === 'screenLeft')).toBe(true);
    expect(lit.some((t) => t.angle === 180)).toBe(true);
    expect(lit.some((t) => t.angle === 130)).toBe(false);
  });

  it('pointer follows the mirrored head direction', () => {
    expect(pointerAngle(0, 0)).toBeNull();
    expect(pointerAngle(30, 0)).toBeCloseTo(180, 6); // own left -> screen left
    expect(pointerAngle(-30, 0)).toBeCloseTo(0, 6);
    expect(pointerAngle(0, 20)).toBeCloseTo(90, 6);
  });
});
