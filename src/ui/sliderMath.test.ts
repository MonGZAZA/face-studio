import { describe, expect, it } from 'vitest';
import { relativeDragValue, type RelativeDrag } from './sliderMath';

describe('relative slider drag with natural limits', () => {
  const W = 300, min = -1, range = 2, DT = 16;
  const start = (v: number): RelativeDrag => ({ v0: v, x0: 0, last: v, shownPrev: v, stallSince: 0, limited: false });

  it('follows the finger when nothing holds the edit back', () => {
    const d = start(0);
    let shown = 0, t = 0;
    for (let x = 0; x <= 90; x += 10) { const v = relativeDragValue(d, x, W, shown, min, range, (t += DT)); d.last = v; shown = v; }
    expect(shown).toBeCloseTo(0.6, 5); // 90 px of 300 = 30% of the track = 0.6 of the -1..1 range
  });

  it('answers soon when the finger turns around after hitting a limit', () => {
    const d = start(0);
    const limit = 0.3;
    let shown = 0, t = 0;
    const move = (x: number) => { const v = relativeDragValue(d, x, W, shown, min, range, (t += DT)); d.last = v; shown = Math.min(v, limit); return v; };
    for (let x = 0; x <= 300; x += 10) move(x);           // finger goes far past the limit (requested 1.0, applied 0.3) for ~0.5 s
    expect(shown).toBe(limit);
    const v = move(290);                                   // 10 px back
    expect(v).toBeLessThan(limit);                         // a plain relative drag would stay pinned at 0.3 until ~150 px back
    expect(v).toBeGreaterThan(limit - 0.1);
  });

  it('does not mistake a re-render that is a frame or two late for a limit', () => {
    const d = start(0);
    let t = 0;
    const v1 = relativeDragValue(d, 30, W, 0, min, range, (t += DT)); d.last = v1;     // requested 0.2, thumb not updated yet
    const v2 = relativeDragValue(d, 45, W, 0, min, range, (t += DT)); d.last = v2;     // still the old shown value, a second event later
    const v3 = relativeDragValue(d, 60, W, 0, min, range, (t += DT)); d.last = v3;
    expect(v3).toBeCloseTo(0.4, 5);                                                    // the finger is still followed exactly (no re-anchor)
  });
});