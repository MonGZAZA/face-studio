/**
 * Projective displacement (docs/RESEARCH_NOTES.md, notes 75 and 78): a vertex that moves by e in the camera frame moves in the image by
 * [f ex + (u - cx) ez] / (Z - ez), with f / Z from the measured iris size. Against the true pinhole render it beats the affine scale x perspective
 * gain on phone and tablet cameras, and it is only used while the iris scale agrees with the pose fit's (a blink must not shrink the edit).
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { createEditEngine } from '../edit';
import { PRESETS } from '../edit/controls';
import { computeLiveWarp } from './liveWarp';
import { compare, projectModel, renderModel, renderWarp, type Cam } from './rasterOracle';

const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
const engine = createEditEngine({ positions: new Float32Array(CANONICAL_POSITIONS), uvs: new Float32Array(936), triangles: CANONICAL_TRIANGLES, texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) }, coverage: new Uint8Array(1), source: 'sample', stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 } } as never);
const f63 = (H: number) => H / 2 / Math.tan((63 * Math.PI) / 360);
const CAMS: (Cam & { name: string })[] = [
  { name: 'phone', W: 720, H: 1280, f: f63(1280), D: 35 },
  { name: 'tablet', W: 1280, H: 960, f: 960 / 2 / Math.tan((55 * Math.PI) / 360), D: 40 },
];

/** Landmarks as the tracker reports them; the iris sits at the eye plane, nearer the camera than the model origin. `irisScale` < 1 simulates a blink. */
function lms(c: Cam, yaw: number, pitch: number, irisScale = 1): Float32Array {
  const pb = projectModel(base, yaw, pitch, c); const lm = new Float32Array(478 * 3);
  for (let i = 0; i < 468; i++) { lm[i * 3] = pb.px[i] / c.W; lm[i * 3 + 1] = pb.py[i] / c.H; lm[i * 3 + 2] = (-(c.f / c.D) * pb.z[i]) / c.W; }
  const zEye = (pb.z[33] + pb.z[133] + pb.z[362] + pb.z[263]) / 4;
  const r = ((0.585 * c.f) / (c.D - zEye)) * irisScale;
  for (const [first, a1, a2] of [[468, 33, 133], [473, 362, 263]]) {
    const cx = (pb.px[a1] + pb.px[a2]) / 2, cy = (pb.py[a1] + pb.py[a2]) / 2;
    [[0, 0], [-r, 0], [0, -r], [r, 0], [0, r]].forEach(([dx, dy], k) => { lm[(first + k) * 3] = (cx + dx) / c.W; lm[(first + k) * 3 + 1] = (cy + dy) / c.H; lm[(first + k) * 3 + 2] = lm[a1 * 3 + 2]; });
  }
  return lm;
}
const meanShift = (w: { dstX: Float64Array; srcX: Float64Array; dstY: Float64Array; srcY: Float64Array }) => { let s = 0; for (let i = 0; i < 468; i++) s += Math.hypot(w.dstX[i] - w.srcX[i], w.dstY[i] - w.srcY[i]); return s / 468; };

describe('projective displacement', () => {
  it('is closer to the true edited render than the affine scale on phone and tablet cameras', () => {
    let aff = 0, proj = 0, n = 0;
    for (const id of ['soft-vline', 'thai-trend', 'refined-nose', 'balanced-profile']) {
      const edited = engine.apply(PRESETS.find((p) => p.id === id)!.params).positions;
      for (const c of CAMS) for (const [yaw, pitch] of [[0, 0], [25, 0], [-30, 10], [0, 15]]) {
        const S = renderModel(base, base, CANONICAL_TRIANGLES, yaw, pitch, c), G = renderModel(edited, base, CANONICAL_TRIANGLES, yaw, pitch, c);
        const lm = lms(c, yaw, pitch);
        aff += compare(renderWarp(S.img, computeLiveWarp(base, edited, lm, c.W, c.H, CANONICAL_TRIANGLES, { projective: false }), c), G.img, S.face, G.face).meanAbs;
        proj += compare(renderWarp(S.img, computeLiveWarp(base, edited, lm, c.W, c.H, CANONICAL_TRIANGLES), c), G.img, S.face, G.face).meanAbs; n++;
      }
    }
    expect(proj / n).toBeLessThan((aff / n) * 0.97); // measured -8% phone, -7% tablet
  }, 120_000);

  it('shows the planned displacement at its true size (applied / intended within 5%, face-on)', () => {
    const edited = engine.apply(PRESETS.find((p) => p.id === 'thai-trend')!.params).positions;
    for (const c of CAMS) {
      const pb = projectModel(base, 0, 0, c), pe = projectModel(edited, 0, 0, c);
      const w = computeLiveWarp(base, edited, lms(c, 0, 0), c.W, c.H, CANONICAL_TRIANGLES);
      let sxy = 0, sxx = 0;
      for (let k = 0; k < 468; k++) { const ix = pe.px[k] - pb.px[k], iy = pe.py[k] - pb.py[k]; if (Math.hypot(ix, iy) < 0.4) continue; sxy += (w.dstX[k] - w.srcX[k]) * ix + (w.dstY[k] - w.srcY[k]) * iy; sxx += ix * ix + iy * iy; }
      expect(sxy / sxx, c.name).toBeGreaterThan(0.95); expect(sxy / sxx, c.name).toBeLessThan(1.05);
    }
  });

  it('a collapsed iris (blink) falls back to the affine path instead of shrinking the edit', () => {
    const edited = engine.apply(PRESETS.find((p) => p.id === 'thai-trend')!.params).positions;
    const c = CAMS[0];
    const good = computeLiveWarp(base, edited, lms(c, 0, 0), c.W, c.H, CANONICAL_TRIANGLES);
    const blink = computeLiveWarp(base, edited, lms(c, 0, 0, 0.4), c.W, c.H, CANONICAL_TRIANGLES);
    const affine = computeLiveWarp(base, edited, lms(c, 0, 0, 0.4), c.W, c.H, CANONICAL_TRIANGLES, { projective: false });
    expect(meanShift(blink)).toBeCloseTo(meanShift(affine), 6);                       // the guard took the affine path
    expect(meanShift(blink) / meanShift(good)).toBeGreaterThan(0.8);                   // and the edit did not shrink with the iris to 40% (the affine path is ~12% lower face-on, note 75)
    expect(meanShift(good)).not.toBeCloseTo(meanShift(computeLiveWarp(base, edited, lms(c, 0, 0), c.W, c.H, CANONICAL_TRIANGLES, { projective: false })), 3); // with a good iris the projective path is active
  });
});
