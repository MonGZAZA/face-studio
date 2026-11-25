import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { createImage } from '../core/image';
import { buildHead, N_LAT, N_LON } from './head';
import { fitHair } from './hairFit';

/**
 * Synthetic frontal view (orthographic, 20 px/cm): hair = everything inside a circle 2.5 cm larger than
 * the skull, above y_hairline (cm). The fit should find hair on top, none on the face, ~2.5 cm thick.
 */
describe('hair fit from segmentation masks', () => {
  const rig = buildHead(CANONICAL_POSITIONS, CANONICAL_TRIANGLES, 'short');
  const C = rig.frame.center;
  const S = 20, Wd = 640, Hd = 720;
  const cx = Wd / 2, cy = Hd / 2;
  // obs = s*R*P + t with R = identity; pixel y = -obs.y.
  // px = S*x + t0, py = -(S*y + t1): the head centre lands at (cx, cy).
  const sim = { s: S, R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [cx - S * C[0], -cy - S * C[1], 0] };
  const hairlineY = 7.5;
  const skullR = rig.frame.a; // horizontal half width
  const mask = new Float32Array(Wd * Hd);
  for (let py = 0; py < Hd; py++) for (let px = 0; px < Wd; px++) {
    const x = (px - cx) / S + C[0], y = -(py - cy) / S + C[1];
    const inHead = Math.hypot((x - C[0]) / (skullR + 2.5), (y - C[1]) / (rig.frame.bUp + 2.5)) < 1;
    mask[py * Wd + px] = inHead && y > hairlineY ? 1 : 0;
  }
  const image = createImage(Wd, Hd, [60, 40, 30, 255]);
  const fit = fitHair(rig, [{ image, mask, sim }]);
  const W = N_LON + 1;
  const at = (thetaDeg: number, phiDeg: number) => Math.round((phiDeg / 180) * N_LAT) * W + Math.round(((thetaDeg + 180) / 360) * N_LON);

  it('finds hair on top of the head and none on the face', () => {
    expect(fit.presence[at(0, 40)]).toBeGreaterThan(0.8);   // front, upper forehead / hairline area: hair
    expect(fit.presence[at(0, 100)]).toBeLessThan(0.2);     // front, below the equator: face
    expect(fit.presenceConf[at(0, 40)]).toBeGreaterThan(0.3);
    expect(fit.presenceConf[at(0, 10)]).toBeLessThan(0.3); // the crown is grazing from the front: not trusted
  });

  it('measures volume at the silhouette and returns the hair colour', () => {
    const t = fit.thickness[at(90, 40)]; // side, upper: on the silhouette of the frontal view
    expect(t).toBeGreaterThan(1.2);
    expect(t).toBeLessThan(4.5);
    expect(fit.color).not.toBeNull();
    expect(fit.color![0]).toBeCloseTo(60, 0);
  });

  it('builds a "scan" hairstyle from the fit', () => {
    const r2 = buildHead(CANONICAL_POSITIONS, CANONICAL_TRIANGLES, 'scan', fit);
    expect(r2.style).toBe('scan');
    expect(r2.hairIndex.length).toBeGreaterThan(300);
    expect(buildHead(CANONICAL_POSITIONS, CANONICAL_TRIANGLES, 'scan', null).style).toBe('short');
  });
});

describe('hair volume uses the tightest view (visual hull)', () => {
  it('a view whose hair silhouette is smaller caps the thickness (regression: averaging made a spiky crest)', () => {
    const rig = buildHead(CANONICAL_POSITIONS, CANONICAL_TRIANGLES, 'short');
    const C = rig.frame.center;
    const S = 20, Wd = 640, Hd = 720, cx = Wd / 2, cy = Hd / 2;
    const sim = { s: S, R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [cx - S * C[0], -cy - S * C[1], 0] };
    const viewWith = (extra: number) => {
      const mask = new Float32Array(Wd * Hd);
      for (let py = 0; py < Hd; py++) for (let px = 0; px < Wd; px++) {
        const x = (px - cx) / S + C[0], y = -(py - cy) / S + C[1];
        mask[py * Wd + px] = Math.hypot((x - C[0]) / (rig.frame.a + extra), (y - C[1]) / (rig.frame.bUp + extra)) < 1 && y > 7.5 ? 1 : 0;
      }
      return { image: createImage(Wd, Hd, [50, 40, 30, 255]), mask, sim };
    };
    const W = N_LON + 1;
    const k = Math.round((40 / 180) * N_LAT) * W + Math.round(((90 + 180) / 360) * N_LON);
    const big = fitHair(rig, [viewWith(4)]).thickness[k];
    const both = fitHair(rig, [viewWith(4), viewWith(1.5)]).thickness[k];
    expect(big).toBeGreaterThan(both + 1);   // the tighter view wins, not an average
    expect(both).toBeLessThan(2.6);
  });
});
