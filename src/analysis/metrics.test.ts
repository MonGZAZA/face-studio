import { describe, expect, it } from 'vitest';
import { computeMetrics } from './metrics';
import { createEditEngine } from '../edit';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES, CANONICAL_UVS } from '../data/canonicalFace';
import { createImage } from '../core/image';
import type { FaceModel } from '../core/types';

const model: FaceModel = {
  positions: new Float32Array(CANONICAL_POSITIONS), uvs: CANONICAL_UVS, triangles: CANONICAL_TRIANGLES,
  texture: createImage(4, 4), coverage: new Uint8Array(16), source: 'sample', stats: { viewsUsed: 0, yawRangeDeg: [0, 0], meanResidualCm: 0 },
};
const engine = createEditEngine(model);
const get = (p: ArrayLike<number>, id: string) => computeMetrics(p).find((m) => m.id === id)!.value;

describe('facial analysis metrics', () => {
  it('gives plausible values on the canonical (average) face', () => {
    const m = computeMetrics(CANONICAL_POSITIONS);
    for (const x of m) expect(Number.isFinite(x.value), x.id).toBe(true);
    expect(get(CANONICAL_POSITIONS, 'nose-icd')).toBeGreaterThan(0.7);
    expect(get(CANONICAL_POSITIONS, 'nose-icd')).toBeLessThan(1.4);
    expect(get(CANONICAL_POSITIONS, 'mouth-nose')).toBeGreaterThan(1.1);
    expect(get(CANONICAL_POSITIONS, 'mouth-nose')).toBeLessThan(1.9);
    expect(get(CANONICAL_POSITIONS, 'thirds')).toBeGreaterThan(0.7);
    expect(get(CANONICAL_POSITIONS, 'thirds')).toBeLessThan(1.3);
  });

  it('responds to edits in the expected direction', () => {
    const base = CANONICAL_POSITIONS;
    const narrow = engine.apply({ 'nose.width': -1 }, { natural: false }).positions;
    expect(get(narrow, 'nose-icd')).toBeLessThan(get(base, 'nose-icd'));
    expect(get(narrow, 'mouth-nose')).toBeGreaterThan(get(base, 'mouth-nose'));
    const chin = engine.apply({ 'chin.projection': 1 }, { natural: false }).positions;
    expect(get(chin, 'eline')).toBeLessThan(get(base, 'eline')); // a stronger chin puts the lip further behind the E-line
    const longChin = engine.apply({ 'chin.length': 1 }, { natural: false }).positions;
    expect(get(longChin, 'thirds')).toBeLessThan(get(base, 'thirds'));
    const upturned = engine.apply({ 'nose.tipRotation': 1 }, { natural: false }).positions;
    expect(get(upturned, 'nasolabial')).toBeGreaterThan(get(base, 'nasolabial'));
  });
});

describe('E-line reference range', () => {
  it('is the Thai adult range (lower lip about 1.7 +- 2 mm ahead of the line), not the Caucasian on-or-behind range, and the note cites the Thai sources', () => {
    const m = computeMetrics(CANONICAL_POSITIONS).find((x) => x.id === 'eline')!;
    expect(m.range[0]).toBeLessThan(0);
    expect(m.range[1]).toBeGreaterThanOrEqual(3);
    expect(m.noteEn).toMatch(/Thai adults/);
    expect(m.noteTh).toMatch(/คนไทย/);
  });
});
