import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { buildHead, N_LAT, N_LON } from './head';
import { LM } from '../core/landmarks';

describe('procedural head', () => {
  const rig = buildHead(CANONICAL_POSITIONS, CANONICAL_TRIANGLES);
  const C = rig.frame.center;
  const W = N_LON + 1;

  it('has adult head proportions around the face', () => {
    const f = rig.frame;
    expect(2 * f.a).toBeGreaterThan(13);
    expect(2 * f.a).toBeLessThan(18);
    expect(f.cFront + f.cBack).toBeGreaterThan(17);
    expect(f.cFront + f.cBack).toBeLessThan(23);
    expect(rig.crownY).toBeGreaterThan(CANONICAL_POSITIONS[LM.foreheadTop * 3 + 1] + 2);
    expect(rig.backZ).toBeLessThan(-10);
  });

  it('keeps the skin shell behind the face (never pokes through)', () => {
    // For every face vertex, the shell along the same direction from the centre is closer to the centre.
    let worst = Infinity;
    for (let v = 0; v < 468; v++) {
      const x = CANONICAL_POSITIONS[v * 3] - C[0], y = CANONICAL_POSITIONS[v * 3 + 1] - C[1], z = CANONICAL_POSITIONS[v * 3 + 2] - C[2];
      const r = Math.hypot(x, y, z);
      let best = -1, bd = -Infinity;
      for (let k = 0; k < rig.shell.length / 3; k++) {
        const sx = rig.shell[k * 3] - C[0], sy = rig.shell[k * 3 + 1] - C[1], sz = rig.shell[k * 3 + 2] - C[2];
        const dot = (sx * x + sy * y + sz * z) / (Math.hypot(sx, sy, sz) * r);
        if (dot > bd) { bd = dot; best = k; }
      }
      const rs = Math.hypot(rig.shell[best * 3] - C[0], rig.shell[best * 3 + 1] - C[1], rig.shell[best * 3 + 2] - C[2]);
      worst = Math.min(worst, r - rs);
    }
    expect(worst).toBeGreaterThan(-0.6); // grid sampling slack near the silhouette
  });

  it('follows face edits (narrower jaw pulls the shell in)', () => {
    const edited = new Float32Array(CANONICAL_POSITIONS);
    for (let v = 0; v < 468; v++) if (edited[v * 3 + 1] < -3) edited[v * 3] *= 0.85;
    const before = new Float32Array(rig.shell);
    rig.update(edited);
    let moved = 0;
    for (let i = 0; i < before.length; i++) if (Math.abs(before[i] - rig.shell[i]) > 0.05) moved++;
    expect(moved).toBeGreaterThan(20);
    rig.update(CANONICAL_POSITIONS);
    expect(Math.max(...rig.shell.map((s, i) => Math.abs(s - before[i])))).toBeLessThan(1e-4);
  });

  it('hair covers the crown and back but not the face', () => {
    const crown = 0, back = Math.round(N_LAT * 0.45) * W + 0, front = Math.round(N_LAT * 0.5) * W + N_LON / 2;
    expect(rig.hairAlpha[crown]).toBeGreaterThan(0.95);
    expect(rig.hairAlpha[back]).toBeGreaterThan(0.95);
    expect(rig.hairAlpha[front]).toBeLessThan(0.05);
    expect(rig.hairIndex.length).toBeGreaterThan(300);
  });

  it('places one ear on each side at ear height, behind the face', () => {
    for (const [ear, side] of [[rig.ears[0], 1], [rig.ears[1], -1]] as const) {
      let sx = 0, sy = 0, sz = 0;
      const n = ear.positions.length / 3;
      for (let i = 0; i < n; i++) { sx += ear.positions[i * 3]; sy += ear.positions[i * 3 + 1]; sz += ear.positions[i * 3 + 2]; }
      expect(Math.sign(sx / n)).toBe(side);
      expect(Math.abs(sx / n)).toBeGreaterThan(6);
      expect(sy / n).toBeGreaterThan(CANONICAL_POSITIONS[LM.subnasale * 3 + 1]);
      expect(sy / n).toBeLessThan(CANONICAL_POSITIONS[LM.browLeft[0] * 3 + 1]);
      expect(sz / n).toBeLessThan(CANONICAL_POSITIONS[234 * 3 + 2]);
    }
  });
});
