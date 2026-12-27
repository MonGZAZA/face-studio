import { describe, expect, it } from 'vitest';
import { BurstMedianBuffer, temporalMedianLandmarks } from './burstMedian';

describe('BurstMedianBuffer', () => {
  it('suppresses a single-frame spike in a 3-frame burst', () => {
    const buf = new BurstMedianBuffer(3, 180);
    const f1 = new Float32Array([1, 2, 3, 4, 5, 6]);
    const f2 = new Float32Array([100, 2, -50, 4, 5, 6]); // outlier spike
    const f3 = new Float32Array([1.1, 2.05, 2.95, 4.02, 4.98, 6.01]);

    buf.push(f1, 0);
    buf.push(f2, 50);
    const out = buf.push(f3, 100);

    expect(out[0]).toBeCloseTo(1.1, 5);
    expect(out[1]).toBeCloseTo(2.0, 5);
    expect(out[2]).toBeCloseTo(2.95, 5);
    expect(out[3]).toBeCloseTo(4.0, 5);
    expect(buf.size).toBe(3);
  });

  it('evicts stale frames older than the 180 ms window', () => {
    const buf = new BurstMedianBuffer(3, 180);
    buf.push(new Float32Array([10, 10, 10]), 0);
    buf.push(new Float32Array([10, 10, 10]), 50);
    const out = buf.push(new Float32Array([2, 3, 4]), 300);

    expect(buf.size).toBe(1);
    expect(Array.from(out)).toEqual([2, 3, 4]);
  });

  it('ignores NaN entries gracefully when computing median', () => {
    const out = temporalMedianLandmarks([
      { landmarks: new Float32Array([1, Number.NaN, 3]), timestampMs: 0 },
      { landmarks: new Float32Array([3, 5, Number.POSITIVE_INFINITY]), timestampMs: 40 },
      { landmarks: new Float32Array([2, 7, 4]), timestampMs: 80 },
    ]);
    expect(out[0]).toBeCloseTo(2, 5);
    expect(out[1]).toBeCloseTo(6, 5);
    expect(out[2]).toBeCloseTo(3.5, 5);
  });
});
