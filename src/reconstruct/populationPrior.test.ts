import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { THAI_LOWER_LIP_CM, THAI_NOSE_PROJECTION_CM, profileDepths, thaiProfilePrior } from './populationPrior';

describe('Thai profile prior', () => {
  const p = thaiProfilePrior();
  it('sets nose projection and lower-lip depth to the published figures (13.1 mm, +1.4 mm from the subnasale)', () => {
    const d = profileDepths(p);
    expect(d.nose).toBeCloseTo(THAI_NOSE_PROJECTION_CM, 2);
    expect(d.lip).toBeCloseTo(THAI_LOWER_LIP_CM, 2);
    // The generic face is more projecting at the nose and further back at the lip.
    const g = profileDepths(CANONICAL_POSITIONS);
    expect(g.nose).toBeGreaterThan(d.nose + 0.15);
    expect(g.lip).toBeLessThan(d.lip - 0.3);
  });
  it('only moves depth, near the nose and the lower lip, by a few millimetres, and leaves the chin and the upper face alone', () => {
    let maxMove = 0, farMove = 0;
    for (let v = 0; v < 468; v++) {
      const dx = p[v * 3] - CANONICAL_POSITIONS[v * 3], dy = p[v * 3 + 1] - CANONICAL_POSITIONS[v * 3 + 1], dz = p[v * 3 + 2] - CANONICAL_POSITIONS[v * 3 + 2];
      expect(Math.abs(dx) + Math.abs(dy)).toBeLessThan(1e-9);
      maxMove = Math.max(maxMove, Math.abs(dz));
      // forehead and chin vertices (glabella 9, forehead 10, chin 152)
      if ([10, 9, 152, 234, 454].includes(v)) farMove = Math.max(farMove, Math.abs(dz));
    }
    expect(maxMove).toBeLessThan(0.7);
    expect(farMove).toBeLessThan(0.05);
  });
});

import { computeMetrics, setMetricsCalibration } from '../analysis/metrics';
import { reconstruct } from './reconstruct';
import { ARC_POSES, makeScan, trueFace, with478 } from '../review/reconstructionSynth';

describe('profile prior bookkeeping', () => {
  it('metrics calibrated on the Thai prior put that face mid-range (angles, Goode, E-line), and calibrating back restores the generic face', () => {
    setMetricsCalibration(thaiProfilePrior());
    const ms = computeMetrics(thaiProfilePrior());
    for (const id of ['nasolabial', 'nasofrontal', 'goode', 'eline']) {
      const m = ms.find((x) => x.id === id)!;
      expect(m.value, id).toBeCloseTo((m.range[0] + m.range[1]) / 2, 6);
    }
    setMetricsCalibration(CANONICAL_POSITIONS);
    const g = computeMetrics(CANONICAL_POSITIONS).find((x) => x.id === 'goode')!;
    expect(g.value).toBeCloseTo((g.range[0] + g.range[1]) / 2, 6);
  });

  it('a single photo and a front-only scan record the Thai prior; a full arc keeps the generic one', async () => {
    const F = with478(trueFace());
    const opts = { textureSize: 64, delight: false, measureFov: false };
    const one = await reconstruct(makeScan(F, [{ yaw: 0, pitch: 0 }]), undefined, opts);
    expect(one.stats.profilePrior).toBe('thai');
    const arc = await reconstruct(makeScan(F, ARC_POSES.map(([yaw, pitch]) => ({ yaw, pitch }))), undefined, opts);
    expect(arc.stats.profilePrior).toBe('generic');
  }, 60_000);
});
