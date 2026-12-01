import { describe, expect, it } from 'vitest';
import { ACCESSORIES, drawAccessory, rollOf } from './accessories';

/** A context that records which drawing calls were made (no pixels needed). */
function recorder() {
  const calls: string[] = [];
  const grad = { addColorStop: () => undefined };
  const ctx = new Proxy({}, {
    get: (_t, k: string) => {
      if (k === 'createLinearGradient') return () => grad;
      return (...a: unknown[]) => { calls.push(k); void a; };
    },
    set: () => true,
  }) as unknown as CanvasRenderingContext2D;
  return { ctx, calls };
}
const face = () => {
  const lm = new Float32Array(468 * 3);
  const set = (i: number, x: number, y: number) => { lm[i * 3] = x; lm[i * 3 + 1] = y; };
  set(33, 0.4, 0.4); set(133, 0.46, 0.4); set(362, 0.54, 0.4); set(263, 0.6, 0.4);
  set(127, 0.33, 0.42); set(356, 0.67, 0.42); set(10, 0.5, 0.22); set(152, 0.5, 0.78); set(168, 0.5, 0.42); set(1, 0.5, 0.52);
  set(123, 0.4, 0.5); set(352, 0.6, 0.5);
  for (const i of [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454]) set(i, 0.35 + (i % 7) * 0.05, 0.6 + (i % 5) * 0.03);
  return lm;
};

describe('virtual accessories', () => {
  it('draws nothing for "none" or without a face, and always clears the overlay first', () => {
    for (const lm of [face(), null]) {
      const r = recorder(); drawAccessory(r.ctx, 'none', lm, 100, 100);
      expect(r.calls).toEqual(['clearRect']);
    }
    const r = recorder(); drawAccessory(r.ctx, 'glasses', null, 100, 100);
    expect(r.calls).toEqual(['clearRect']);
  });
  it('every accessory draws something on a tracked face', () => {
    for (const k of ACCESSORIES.filter((a) => a !== 'none')) {
      const r = recorder(); drawAccessory(r.ctx, k, face(), 1000, 1000);
      expect(r.calls.length, k).toBeGreaterThan(5);
      expect(r.calls.filter((c) => c === 'fill' || c === 'stroke').length, k).toBeGreaterThan(0);
    }
  });
  it('measures head roll from the eye corners', () => {
    const lm = face();
    expect(rollOf(lm, 1000, 1000)).toBeCloseTo(0, 5);
    lm[263 * 3 + 1] = 0.5; // right eye corner lower: the head is rolled
    expect(rollOf(lm, 1000, 1000)).toBeGreaterThan(0.3);
  });
});
