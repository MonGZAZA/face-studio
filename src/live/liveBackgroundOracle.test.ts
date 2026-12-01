/**
 * Background-bending oracle (the first thing users reported: "the background looks squeezed and stretched"). A tile / door-frame grid sits
 * behind the face; the truth leaves it exactly as it is. Among the background pixels the warp touches, the plain warp drags the grid lines
 * (error ~170 grey levels: black-and-white lines displaced); the shader's person-mask rule (background onto background shows the untouched frame)
 * brings them back to 4-28 grey levels, the rest being the strip between the face outline and the grown person mask where bending is unavoidable.
 * The face area is untouched by the rule (identical error).
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { createEditEngine } from '../edit';
import { PRESETS } from '../edit/controls';
import { computeLiveWarp } from './liveWarp';
import { dilateMask, projectModel, renderModel, renderWarpWithBackgroundFreeze, type Cam } from './rasterOracle';

const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
const engine = createEditEngine({
  positions: new Float32Array(CANONICAL_POSITIONS), uvs: new Float32Array(936), triangles: CANONICAL_TRIANGLES,
  texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) }, coverage: new Uint8Array(1), source: 'sample',
  stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 },
} as never);
const CAMS: (Cam & { name: string })[] = [
  { name: 'phone 35 cm', W: 720, H: 1280, f: 1280 / 2 / Math.tan((63 * Math.PI) / 360), D: 35 },
  { name: 'laptop 55 cm', W: 1280, H: 720, f: 720 / 2 / Math.tan((42 * Math.PI) / 360), D: 55 },
];

describe('the background keeps still while the face is edited', () => {
  for (const id of ['soft-vline', 'thai-trend']) {
    it(`${id}: the grid behind the face is restored (error well under a quarter of the plain warp's)`, () => {
      const edited = engine.apply(PRESETS.find((p) => p.id === id)!.params).positions;
      for (const cam of CAMS) {
        const bg = new Float32Array(cam.W * cam.H);
        for (let y = 0; y < cam.H; y++) for (let x = 0; x < cam.W; x++) bg[y * cam.W + x] = x % 64 < 3 || y % 64 < 3 ? 230 : 60;
        const S = renderModel(base, base, CANONICAL_TRIANGLES, 0, 0, cam, undefined, bg), G = renderModel(edited, base, CANONICAL_TRIANGLES, 0, 0, cam, undefined, bg);
        const pb = projectModel(base, 0, 0, cam), lm = new Float32Array(478 * 3);
        for (let i = 0; i < 468; i++) { lm[i * 3] = pb.px[i] / cam.W; lm[i * 3 + 1] = pb.py[i] / cam.H; lm[i * 3 + 2] = (-(cam.f / cam.D) * pb.z[i]) / cam.W; }
        const r = (0.585 * cam.f) / cam.D;
        for (const [first, a1, a2] of [[468, 33, 133], [473, 362, 263]]) {
          const cx = (pb.px[a1] + pb.px[a2]) / 2, cy = (pb.py[a1] + pb.py[a2]) / 2;
          [[0, 0], [-r, 0], [0, -r], [r, 0], [0, r]].forEach(([dx, dy], q) => { lm[(first + q) * 3] = (cx + dx) / cam.W; lm[(first + q) * 3 + 1] = (cy + dy) / cam.H; lm[(first + q) * 3 + 2] = lm[a1 * 3 + 2]; });
        }
        const warp = computeLiveWarp(base, edited, lm, cam.W, cam.H, CANONICAL_TRIANGLES);
        const plain = renderWarpWithBackgroundFreeze(S.img, warp, cam, null);
        const frozen = renderWarpWithBackgroundFreeze(S.img, warp, cam, dilateMask(S.face, cam.W, cam.H, 5));
        let n = 0, ePlain = 0, eFrozen = 0, fPlain = 0, fFrozen = 0, nf = 0;
        for (let o = 0; o < S.img.length; o++) {
          if (S.face[o] || G.face[o]) {
            nf++; fPlain += Math.abs(plain[o] - G.img[o]); fFrozen += Math.abs(frozen[o] - G.img[o]);
          } else if (Math.abs(plain[o] - S.img[o]) >= 0.5 || Math.abs(frozen[o] - S.img[o]) >= 0.5) {
            n++; ePlain += Math.abs(plain[o] - G.img[o]); eFrozen += Math.abs(frozen[o] - G.img[o]);
          }
        }
        const label = `${cam.name} ${id}`;
        expect(n, label).toBeGreaterThan(200);                 // the warp really did touch background pixels
        expect(ePlain / n, label).toBeGreaterThan(100);        // and bent the grid badly
        expect(eFrozen / n, label).toBeLessThan(40);           // the rule restores it
        expect(eFrozen, label).toBeLessThan(ePlain * 0.25);
        expect(Math.abs(fFrozen - fPlain) / nf, label).toBeLessThan(0.01); // the face itself is untouched by the rule
      }
    }, 120_000);
  }
});
