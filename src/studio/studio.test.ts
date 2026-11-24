import { describe, expect, it, vi } from 'vitest';
import {
  canRedo, canUndo, currentDoc, emptyDoc, historyReducer, initHistory, isPristine, HISTORY_LIMIT, type StudioDoc,
} from './history';
import { describeValue, formatAmount, parseRangeLabel, wordsFor, describeStrength, naturalnessBand, valueText } from './descriptors';
import { easeInOutCubic, lerpParams, tweenAt } from './tween';
import { throttle } from './throttle';
import { friendlyStage } from '../screens/ProcessingScreen';

const doc = (params: Record<string, number>): StudioDoc => ({ params, skin: emptyDoc().skin });

describe('history reducer', () => {
  it('a drag is one undo step: previews do not create history', () => {
    let s = initHistory();
    s = historyReducer(s, { type: 'preview', doc: doc({ 'nose.width': 0.1 }) });
    s = historyReducer(s, { type: 'preview', doc: doc({ 'nose.width': 0.3 }) });
    expect(currentDoc(s).params['nose.width']).toBe(0.3);
    expect(canUndo(s)).toBe(false);
    s = historyReducer(s, { type: 'commit' });
    expect(s.draft).toBeNull();
    expect(s.past).toHaveLength(1);
    expect(s.present.params['nose.width']).toBe(0.3);
  });

  it('undo / redo round-trips and new commits clear the redo stack', () => {
    let s = initHistory();
    s = historyReducer(s, { type: 'commit', doc: doc({ a: 0.5 }) });
    s = historyReducer(s, { type: 'commit', doc: doc({ a: 0.5, b: -0.2 }) });
    s = historyReducer(s, { type: 'undo' });
    expect(s.present.params).toEqual({ a: 0.5 });
    expect(canRedo(s)).toBe(true);
    s = historyReducer(s, { type: 'redo' });
    expect(s.present.params).toEqual({ a: 0.5, b: -0.2 });
    s = historyReducer(s, { type: 'undo' });
    s = historyReducer(s, { type: 'commit', doc: doc({ c: 1 }) });
    expect(canRedo(s)).toBe(false);
  });

  it('ignores commits that change nothing and strips ~0 params', () => {
    let s = initHistory();
    s = historyReducer(s, { type: 'commit', doc: doc({ a: 0 }) });
    expect(s.past).toHaveLength(0);
    s = historyReducer(s, { type: 'commit', doc: doc({ a: 0.4, b: 0.00001 }) });
    expect(s.present.params).toEqual({ a: 0.4 });
    expect(isPristine(s.present)).toBe(false);
    expect(isPristine(emptyDoc())).toBe(true);
  });

  it('undo discards an uncommitted draft first when there is no past', () => {
    let s = historyReducer(initHistory(), { type: 'preview', doc: doc({ a: 1 }) });
    s = historyReducer(s, { type: 'undo' });
    expect(currentDoc(s).params).toEqual({});
  });

  it('caps history length', () => {
    let s = initHistory();
    for (let i = 1; i <= HISTORY_LIMIT + 15; i++) s = historyReducer(s, { type: 'commit', doc: doc({ a: i / 100 }) });
    expect(s.past.length).toBe(HISTORY_LIMIT);
  });

  it('skin edits (incl. heals) are part of history', () => {
    let s = initHistory();
    const skin = { ...emptyDoc().skin, heals: [{ u: 0.4, v: 0.5, radius: 0.01 }] };
    s = historyReducer(s, { type: 'commit', doc: { params: {}, skin } });
    expect(s.past).toHaveLength(1);
    s = historyReducer(s, { type: 'undo' });
    expect(s.present.skin.heals).toHaveLength(0);
  });
});

describe('descriptors', () => {
  const nose = { id: 'nose.width', label: 'Nose width', rangeLabel: '±3 mm', hint: '', feature: 'nose' as const, softLimit: 0.6 };

  it('maps value to friendly words with intensity', () => {
    expect(describeValue(nose, 0)).toBe('Natural');
    expect(describeValue(nose, 0.02)).toBe('Natural');
    expect(describeValue(nose, -0.2)).toBe('Slightly narrower');
    expect(describeValue(nose, 0.5)).toBe('Wider');
    expect(describeValue(nose, 0.9)).toBe('Much wider');
  });

  it('uses "Very" for non-comparatives', () => {
    expect(describeValue({ id: 'eyes.tilt', label: 'Tilt' }, 0.9)).toBe('Very lifted');
    expect(describeValue({ id: 'face.cheekbones', label: 'Cheekbones' }, 0.9)).toBe('Much more defined');
  });

  it('falls back to pattern rules for unknown controls', () => {
    expect(wordsFor({ id: 'x.lipFullness', label: 'Fullness' })).toEqual({ neg: 'Thinner', pos: 'Fuller' });
    expect(wordsFor({ id: 'x.eyeDistance', label: 'Distance' }).pos).toBe('Wider apart');
    expect(wordsFor({ id: 'x.mystery', label: 'Mystery' })).toEqual({ neg: 'Less', pos: 'More' });
  });

  it('parses range labels', () => {
    expect(parseRangeLabel('±3 mm')).toEqual({ amount: 3, unit: 'mm' });
    expect(parseRangeLabel('±2.5 mm per side')).toEqual({ amount: 2.5, unit: 'mm' });
    expect(parseRangeLabel('±12%')).toEqual({ amount: 12, unit: '%' });
    expect(parseRangeLabel('±6°')).toEqual({ amount: 6, unit: '°' });
    expect(parseRangeLabel('subtle')).toBeNull();
  });

  it('formats physical amounts', () => {
    expect(formatAmount(nose, 0)).toBe('');
    expect(formatAmount(nose, 0.4)).toBe('+1.2 mm');
    expect(formatAmount(nose, -0.5)).toBe('−1.5 mm');
    expect(formatAmount({ rangeLabel: '±12%' }, 0.5)).toBe('+6%');
    expect(formatAmount({ rangeLabel: '???' }, 0.25)).toBe('+25');
    expect(valueText(nose, 0.4)).toBe('Slightly wider, +1.2 mm');
  });

  it('strength + naturalness bands', () => {
    expect(describeStrength(0)).toBe('Off');
    expect(describeStrength(0.9)).toBe('Strong');
    expect(naturalnessBand(90)).toBe('good');
    expect(naturalnessBand(75)).toBe('caution');
    expect(naturalnessBand(55)).toBe('caution');
    expect(naturalnessBand(40)).toBe('warn');
  });
});

describe('preset tween', () => {
  it('easing is monotonic with fixed ends', () => {
    expect(easeInOutCubic(0)).toBe(0);
    expect(easeInOutCubic(1)).toBe(1);
    expect(easeInOutCubic(0.5)).toBeCloseTo(0.5);
    let prev = 0;
    for (let t = 0.05; t <= 1; t += 0.05) { const e = easeInOutCubic(t); expect(e).toBeGreaterThanOrEqual(prev); prev = e; }
  });

  it('interpolates union of keys, missing = 0', () => {
    const from = { a: 0.4, b: -0.2 };
    const to = { b: 0.6, c: 1 };
    expect(lerpParams(from, to, 0)).toEqual(from);
    const end = lerpParams(from, to, 1);
    expect(end).toEqual({ b: 0.6, c: 1 });
    const mid = lerpParams(from, to, 0.5);
    expect(mid.a).toBeCloseTo(0.2);
    expect(mid.b).toBeCloseTo(0.2);
    expect(mid.c).toBeCloseTo(0.5);
  });

  it('tweenAt clamps to the target after the duration', () => {
    expect(tweenAt({ a: 0 }, { a: 1 }, 1000, 400)).toEqual({ a: 1 });
    expect(tweenAt({ a: 0 }, { a: 1 }, 0, 400)).toEqual({});
    expect(tweenAt({ a: 0 }, { a: 1 }, 50, 0)).toEqual({ a: 1 });
  });
});

describe('throttle', () => {
  it('runs leading, coalesces, and guarantees the trailing call', () => {
    let now = 0;
    const timers: { cb: () => void; at: number }[] = [];
    const fn = vi.fn();
    const t = throttle(fn, 100, () => now, (cb, ms) => { const h = { cb, at: now + ms }; timers.push(h); return h; },
      (h) => { const i = timers.indexOf(h as never); if (i >= 0) timers.splice(i, 1); });
    t(1); // leading
    expect(fn).toHaveBeenCalledTimes(1);
    now = 20; t(2);
    now = 40; t(3);
    expect(fn).toHaveBeenCalledTimes(1);
    expect(timers).toHaveLength(1);
    now = 100; timers.shift()!.cb();
    expect(fn).toHaveBeenCalledTimes(2);
    expect(fn).toHaveBeenLastCalledWith(3);
  });

  it('flush runs the pending call immediately', () => {
    let now = 0;
    const fn = vi.fn();
    const t = throttle(fn, 100, () => now, () => 1, () => {});
    t('a'); now = 10; t('b');
    t.flush();
    expect(fn).toHaveBeenLastCalledWith('b');
    t.flush();
    expect(fn).toHaveBeenCalledTimes(2);
  });
});

describe('friendlyStage', () => {
  it('capitalises and adds an ellipsis', () => {
    expect(friendlyStage('aligning views')).toBe('Aligning views…');
    expect(friendlyStage('Baking texture...')).toBe('Baking texture…');
    expect(friendlyStage('')).toBe('Working…');
  });
});
