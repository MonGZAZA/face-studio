import { describe, expect, it } from 'vitest';
import { createEditEngine } from './index';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES, CANONICAL_UVS, MIRROR_MAP } from '../data/canonicalFace';
import { createImage } from '../core/image';
import type { FaceModel } from '../core/types';
import { LM } from '../core/landmarks';

/** Canonical face with a crooked nose (tip shifted toward the subject's right) and a lower left jaw. */
function crookedFace(): FaceModel {
  const p = new Float32Array(CANONICAL_POSITIONS);
  for (let i = 0; i < 468; i++) {
    const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
    // Nose deviation: lateral shift fading with distance from the tip.
    const dTip = Math.hypot(x, y - CANONICAL_POSITIONS[LM.noseTip * 3 + 1], z - CANONICAL_POSITIONS[LM.noseTip * 3 + 2]);
    p[i * 3] -= 0.25 * Math.max(0, 1 - dTip / 3);
    // Left jaw (+X) a little lower.
    if (x > 2 && y < -4) p[i * 3 + 1] -= 0.15 * Math.min(1, (x - 2) / 4);
  }
  return {
    positions: p, uvs: CANONICAL_UVS, triangles: CANONICAL_TRIANGLES,
    texture: createImage(4, 4), coverage: new Uint8Array(16), source: 'photo',
    stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 },
  };
}

/** Mean left/right mismatch (cm) over mirrored vertex pairs. */
function asymmetry(p: ArrayLike<number>): number {
  let acc = 0, n = 0;
  for (let i = 0; i < 468; i++) {
    const m = MIRROR_MAP[i];
    if (m <= i) continue;
    acc += Math.hypot(p[i * 3] + p[m * 3], p[i * 3 + 1] - p[m * 3 + 1], p[i * 3 + 2] - p[m * 3 + 2]);
    n++;
  }
  return acc / n;
}

describe('face symmetry (asymmetry correction)', () => {
  const model = crookedFace();
  const engine = createEditEngine(model);

  it('reduces left/right mismatch steadily as the slider goes up', () => {
    const a0 = asymmetry(model.positions);
    const a50 = asymmetry(engine.apply({ 'face.symmetry': 0.5 }, { natural: false }).positions);
    const a100 = asymmetry(engine.apply({ 'face.symmetry': 1 }, { natural: false }).positions);
    expect(a50).toBeLessThan(a0 * 0.7);
    expect(a100).toBeLessThan(a0 * 0.25);
  });

  it('is one-sided: negative values do nothing', () => {
    const r = engine.apply({ 'face.symmetry': -1 });
    expect(asymmetry(r.positions)).toBeCloseTo(asymmetry(model.positions), 5);
    expect(r.effective['face.symmetry']).toBe(0);
  });

  it('works in natural mode and combines with other edits', () => {
    const r = engine.apply({ 'face.symmetry': 1, 'nose.bridge': 0.5 });
    expect(asymmetry(r.positions)).toBeLessThan(asymmetry(model.positions) * 0.5);
    expect(r.naturalness).toBeGreaterThanOrEqual(55);
  });

  it('does nothing on a face that is already symmetric', () => {
    const sym = createEditEngine({ ...model, positions: new Float32Array(CANONICAL_POSITIONS) });
    const r = sym.apply({ 'face.symmetry': 1 });
    let mx = 0;
    for (let k = 0; k < 468 * 3; k++) mx = Math.max(mx, Math.abs(r.positions[k] - CANONICAL_POSITIONS[k]));
    expect(mx).toBeLessThan(1e-4);
  });
});
