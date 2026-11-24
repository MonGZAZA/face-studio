/**
 * UX review: slider feel under natural limits.
 *
 * StudioScreen feeds the Slider `value = result.effective[id]` (valueOf, StudioScreen.tsx ~433),
 * but every drag / key press writes `params[id] = value + delta` (Slider.tsx onPointerMove /
 * onKeyDown -> handleParam). In natural mode apply() runs the RAW param through a soft knee
 * (engine.ts SOFT_KNEE=0.65, CAP=1.1), so effective != raw above 0.65 even when no limit note
 * is raised. Re-grabbing a slider therefore re-interprets the displayed (compressed) value as a
 * raw value, and the thumb jumps BACKWARDS when the user moves it forwards.
 *
 * These tests reproduce the exact StudioScreen/Slider arithmetic with the real edit engine.
 * Tests named "BUG:" are expected to FAIL until the product code is fixed.
 */
import { describe, expect, it } from 'vitest';
import type { EditParams } from '../core/types';
import { createSampleFace } from '../reconstruct';
import { createEditEngine } from '../edit';

const model = createSampleFace();
const engine = createEditEngine(model);

/** StudioScreen.valueOf */
function valueOf(params: EditParams, id: string, natural = true): number {
  const r = engine.apply(params, { natural });
  const v = r.effective[id] ?? params[id] ?? 0;
  return Math.abs(v) < 1e-4 ? 0 : v;
}

/** Slider.onPointerMove for a small rightward drag starting at the displayed value. */
function nudge(params: EditParams, id: string, delta: number): EditParams {
  const v0 = valueOf(params, id);               // d.v0 = value (the displayed, effective value)
  const next = Math.min(1, Math.max(-1, v0 + delta));
  return { ...params, [id]: next };              // handleParam('move') -> params[id] = raw next
}

describe('review: slider round-trip under natural limits', () => {
  it('sanity: a full drag to +1 with no limit note displays exactly what was committed', () => {
    // CORRECTED for the fix: `effective` is now reported in slider units (soft knee inverted), so an
    // un-limited slider shows its own value (it showed 0.893 for a committed 1).
    const p: EditParams = { 'nose.width': 1 };
    const r = engine.apply(p);
    expect(r.notes).toEqual([]);
    expect(r.effective['nose.width']).toBeCloseTo(1, 9);
  });

  it('BUG: re-grabbing a maxed slider and dragging RIGHT moves the thumb LEFT', () => {
    const id = 'nose.width';
    const committed: EditParams = { [id]: 1 };
    const shownBefore = valueOf(committed, id);
    const after = nudge(committed, id, +0.02);     // ~7 px of rightward drag on a 360 px phone
    const shownAfter = valueOf(after, id);
    // Expected: the thumb moves right (or at least does not move left).
    expect(shownAfter).toBeGreaterThanOrEqual(shownBefore - 1e-6);
  });

  it('BUG: pressing ArrowRight on a slider above the knee lowers the value', () => {
    const id = 'lips.upper';
    const committed: EditParams = { [id]: 0.9 };
    const shown = valueOf(committed, id);
    // Slider.onKeyDown: cur = value; next = round(cur + 0.05)
    const next = Math.round(Math.min(1, shown + 0.05) * 100) / 100;
    const shownAfter = valueOf({ [id]: next }, id);
    expect(shownAfter).toBeGreaterThan(shown);
  });

  it('BUG: each re-grab ratchets the stored value down even with zero net finger movement', () => {
    // Drag right 0.01 then left 0.01 in two separate gestures: the user expects no change.
    const id = 'eyes.size';
    // CORRECTED: start at 0.9 (well above the 0.65 knee, where the ratchet happened) instead of 1, so the
    // +0.01 nudge is not swallowed by the slider's own clamp at 1 (which makes right-then-left net -0.01).
    let p: EditParams = { [id]: 0.9 };
    const start = valueOf(p, id);
    p = nudge(p, id, +0.01);
    p = nudge(p, id, -0.01);
    expect(Math.abs(valueOf(p, id) - start)).toBeLessThan(0.01);
  });
});
