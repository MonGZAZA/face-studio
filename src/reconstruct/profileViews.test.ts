import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { createImage } from '../core/image';
import { pickProfileViews } from './reconstruct';

describe('profile crops for the silhouette fit', () => {
  it('keep the camera mapping, landmarks and principal point consistent with the crop', () => {
    const W = 1280, H = 960;
    const a = (60 * Math.PI) / 180;
    const sim = { s: 22, R: [Math.cos(a), 0, Math.sin(a), 0, 1, 0, -Math.sin(a), 0, Math.cos(a)], t: [700, -500, 0] };
    const lm = new Float32Array(478 * 3);
    for (let i = 0; i < 468; i++) {
      const x = CANONICAL_POSITIONS[i * 3], y = CANONICAL_POSITIONS[i * 3 + 1], z = CANONICAL_POSITIONS[i * 3 + 2], R = sim.R;
      lm[i * 3] = (sim.s * (R[0] * x + R[1] * y + R[2] * z) + sim.t[0]) / W;
      lm[i * 3 + 1] = -(sim.s * (R[3] * x + R[4] * y + R[5] * z) + sim.t[1]) / H;
    }
    const views = [{ image: createImage(W, H), landmarks: lm, yawDeg: 60 }] as never;
    const [pv] = pickProfileViews(views, [{ sim, yawDeg: 60 }], [40]);
    expect(pv).toBeDefined();
    expect(pv.distanceCm).toBe(40);
    for (const i of [1, 152, 234, 10]) {
      const x = CANONICAL_POSITIONS[i * 3], y = CANONICAL_POSITIONS[i * 3 + 1], z = CANONICAL_POSITIONS[i * 3 + 2], R = pv.sim.R;
      const px = pv.sim.s * (R[0] * x + R[1] * y + R[2] * z) + pv.sim.t[0];
      const py = -(pv.sim.s * (R[3] * x + R[4] * y + R[5] * z) + pv.sim.t[1]);
      expect(Math.abs(px - pv.landmarks[i * 3] * pv.image.width)).toBeLessThan(0.5);
      expect(Math.abs(py - pv.landmarks[i * 3 + 1] * pv.image.height)).toBeLessThan(0.5);
    }
    // Principal point = original frame centre expressed in crop pixels.
    const lmTip = [lm[3] * W, lm[4] * H];
    const tipCrop = [pv.landmarks[3] * pv.image.width, pv.landmarks[4] * pv.image.height];
    const fx = pv.sim.s / sim.s;
    expect(Math.abs((lmTip[0] - W / 2) * fx - (tipCrop[0] - pv.principal[0]))).toBeLessThan(0.5);
    expect(Math.abs((lmTip[1] - H / 2) * fx - (tipCrop[1] - pv.principal[1]))).toBeLessThan(0.5);
    expect(pickProfileViews(views, [{ sim, yawDeg: 20 }], undefined)).toHaveLength(0);
  });
});
