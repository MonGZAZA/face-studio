import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { createEditEngine } from './index';
import { balanceFeature, NOSE_BALANCE } from './suggest';
import { computeMetrics } from '../analysis/metrics';

const model = {
  positions: new Float32Array(CANONICAL_POSITIONS), uvs: new Float32Array(936), triangles: CANONICAL_TRIANGLES,
  texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) }, coverage: new Uint8Array(1), source: 'sample',
  stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 },
} as never;

describe('balance proportions (nose)', () => {
  const engine = createEditEngine(model);
  it('brings out-of-range nose measurements back toward their typical ranges with a natural result', () => {
    // Start from an unbalanced nose: wide, low bridge, under-projected tip.
    const start = { 'nose.width': 0.8, 'nose.bridge': -0.7, 'nose.tipProjection': -0.7 };
    const outBefore = computeMetrics(engine.apply(start).positions).filter((m) => NOSE_BALANCE.targets.includes(m.id) && (m.value < m.range[0] || m.value > m.range[1]));
    expect(outBefore.length).toBeGreaterThan(0);
    const r = balanceFeature(engine, start, NOSE_BALANCE.controls, NOSE_BALANCE.targets);
    expect(r.after).toBeLessThan(r.before * 0.5);
    const res = engine.apply(r.params);
    expect(res.naturalness).toBeGreaterThanOrEqual(70);
    // Only nose controls are touched.
    for (const id of Object.keys(r.params)) if (!(id in start)) expect(id.startsWith('nose.')).toBe(true);
  });

  it('leaves an already balanced nose (almost) alone', () => {
    const r = balanceFeature(engine, {}, NOSE_BALANCE.controls, NOSE_BALANCE.targets);
    const moved = Object.values(r.params).reduce((s, v) => s + Math.abs(v), 0);
    expect(moved).toBeLessThan(0.8);
  });
});

describe('balance profile (chin / lips)', () => {
  const engine = createEditEngine(model);
  it('fixes a retruded chin (lips in front of the E-line) with chin / lip moves only', async () => {
    const { PROFILE_BALANCE } = await import('./suggest');
    const start = { 'chin.projection': -0.8, 'chin.length': -0.5 };
    const r = balanceFeature(engine, start, PROFILE_BALANCE.controls, PROFILE_BALANCE.targets);
    expect(r.after).toBeLessThan(r.before * 0.6);
    expect(engine.apply(r.params).naturalness).toBeGreaterThanOrEqual(70);
    for (const id of Object.keys(r.params)) expect(PROFILE_BALANCE.controls.includes(id) || id in start).toBe(true);
  });
});
