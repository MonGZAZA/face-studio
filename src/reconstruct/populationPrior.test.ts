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
