import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { computeMetrics } from './metrics';

describe('metric notes', () => {
  it('say the reference range may not suit East Asian faces where the literature range is mostly non-Asian', () => {
    const ms = computeMetrics(CANONICAL_POSITIONS);
    for (const id of ['mouth-nose', 'eye-icd', 'goode', 'eline']) {
      const m = ms.find((x) => x.id === id)!;
      expect(m.noteEn, id).toMatch(/East Asian/);
      expect(m.noteTh, id).toMatch(/เอเชีย/);
    }
  });
});
