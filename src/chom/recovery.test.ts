import { describe, expect, it } from 'vitest';
import { applySwelling, editedFeatures, swellingFraction } from './recovery';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { createEditEngine } from '../edit';
import { createSampleFace } from '../reconstruct';

describe('recovery preview', () => {
  it('swelling peaks early and fades to zero by the final stage', () => {
    expect(swellingFraction('nose', 3)).toBeCloseTo(1, 5);
    expect(swellingFraction('nose', 42)).toBeCloseTo(0.5, 5);
    expect(swellingFraction('nose', 90)).toBeLessThan(swellingFraction('nose', 30));
    expect(swellingFraction('nose', 365)).toBe(0);
    expect(swellingFraction('lips', 30)).toBe(0);
    // Eyelids settle faster than the nose.
    expect(swellingFraction('eyes', 30)).toBeLessThan(swellingFraction('nose', 30));
  });

  it('swells only the edited feature, smoothly, and not at all at the final stage', () => {
    const engine = createEditEngine(createSampleFace());
    const featureOf = (id: string) => engine.controls.find((c) => c.id === id)?.feature;
    const edited = editedFeatures({ 'nose.bridge': 0.6 }, featureOf);
    expect([...edited.keys()]).toEqual(['nose']);
    const pos = new Float32Array(CANONICAL_POSITIONS);
    const day2 = applySwelling(pos, CANONICAL_TRIANGLES, (i) => engine.featureOfVertex(i), edited, 2);
    const d = (i: number) => Math.hypot(day2[i * 3] - pos[i * 3], day2[i * 3 + 1] - pos[i * 3 + 1], day2[i * 3 + 2] - pos[i * 3 + 2]);
    expect(d(4)).toBeGreaterThan(0.05);   // nose tip swollen
    expect(d(152)).toBeLessThan(0.005);   // chin untouched
    expect(d(10)).toBeLessThan(0.005);    // forehead untouched
    const final = applySwelling(pos, CANONICAL_TRIANGLES, (i) => engine.featureOfVertex(i), edited, 365);
    expect(final).toEqual(pos);
  });
});
