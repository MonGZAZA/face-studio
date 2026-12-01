import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { LM } from '../core/landmarks';

/** The demo face ships with precomputed landmarks so building it never touches the live face tracker. */
describe('demo face landmarks file', () => {
  const j = JSON.parse(readFileSync('public/demo/demo-face-2.landmarks.json', 'utf8')) as { landmarks: number[]; transform: number[] | null };

  it('has 478 landmarks (468 mesh + 10 iris) and a 4x4 transform', () => {
    expect(j.landmarks).toHaveLength(478 * 3);
    expect(j.transform).toHaveLength(16);
    expect(j.landmarks.every(Number.isFinite)).toBe(true);
  });

  it('looks like a frontal face in normalised image coordinates', () => {
    const p = (i: number) => [j.landmarks[i * 3], j.landmarks[i * 3 + 1]];
    for (let i = 0; i < 478; i++) { const [x, y] = p(i); expect(x).toBeGreaterThan(0); expect(x).toBeLessThan(1); expect(y).toBeGreaterThan(0); expect(y).toBeLessThan(1); }
    const [lx] = p(LM.eyeOuterLeft), [rx] = p(LM.eyeOuterRight);
    expect(Math.abs(lx - rx)).toBeGreaterThan(0.2);                       // eyes apart
    expect(p(LM.foreheadTop)[1]).toBeLessThan(p(LM.noseTip)[1]);          // forehead above nose (y down)
    expect(p(LM.noseTip)[1]).toBeLessThan(p(LM.chin)[1]);                 // nose above chin
    expect(Math.abs(j.transform![15] - 1)).toBeLessThan(1e-6);            // a rigid transform's homogeneous corner
  });
});
