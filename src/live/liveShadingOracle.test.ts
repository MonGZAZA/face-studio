/**
 * Shading oracle: the skin is lit by a room (ambient 0.55 + a Lambert light), the scanned face and the edited face are both rendered
 * lit, and the mirror's warped frame multiplied by its per-vertex shade ratio (light fitted from the frame's own brightness, edited
 * normals over scanned normals) is compared with the lit render of the edited face. Measured: the shading never makes the picture
 * worse and removes about 10-35% of the remaining error (e.g. balanced profile on a phone: 0.32 -> 0.21 grey levels); the ratio's
 * strength is close to optimal (scaling its deviation from 1 by 0.5 / 1 / 1.5 / 2 / 3 gives errors 0.258 / 0.214 / 0.208 / 0.249 / 0.374).
 * Natural edits change the shading by only 1-4% (max |ratio - 1| 0.013-0.039), which is why the gain is small in grey levels.
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { createEditEngine } from '../edit';
import { PRESETS } from '../edit/controls';
import { computeLiveWarp } from './liveWarp';
import { vertexNormals } from './shading';
import { compare, projectModel, renderLit, renderWarp, renderWarpShaded, type Cam } from './rasterOracle';

const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
const engine = createEditEngine({
  positions: new Float32Array(CANONICAL_POSITIONS), uvs: new Float32Array(936), triangles: CANONICAL_TRIANGLES,
  texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) }, coverage: new Uint8Array(1), source: 'sample',
  stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 },
} as never);
const CAMS: (Cam & { name: string })[] = [
  { name: 'laptop 55 cm', W: 1280, H: 720, f: 720 / 2 / Math.tan((42 * Math.PI) / 360), D: 55 },
  { name: 'phone 35 cm', W: 720, H: 1280, f: 1280 / 2 / Math.tan((63 * Math.PI) / 360), D: 35 },
];

describe('the shading ratio moves the picture towards the lit render of the edited face', () => {
  it('never worse than the plain warp, and clearly better on average', () => {
    let plain = 0, shaded = 0;
    for (const id of ['refined-nose', 'balanced-profile', 'thai-trend', 'fuller-lips']) {
      const edited = engine.apply(PRESETS.find((p) => p.id === id)!.params).positions;
      const nB = vertexNormals(base, CANONICAL_TRIANGLES, 468), nE = vertexNormals(edited, CANONICAL_TRIANGLES, 468);
      for (const c of CAMS) {
        for (const [yaw, pitch] of [[0, 0], [25, 0]]) {
          const S = renderLit(base, base, CANONICAL_TRIANGLES, yaw, pitch, c), G = renderLit(edited, base, CANONICAL_TRIANGLES, yaw, pitch, c);
          const pb = projectModel(base, yaw, pitch, c);
          const lm = new Float32Array(478 * 3);
          for (let i = 0; i < 468; i++) { lm[i * 3] = pb.px[i] / c.W; lm[i * 3 + 1] = pb.py[i] / c.H; lm[i * 3 + 2] = (-(c.f / c.D) * pb.z[i]) / c.W; }
          const r = (0.585 * c.f) / c.D;
          for (const [first, a1, a2] of [[468, 33, 133], [473, 362, 263]]) {
            const cx = (pb.px[a1] + pb.px[a2]) / 2, cy = (pb.py[a1] + pb.py[a2]) / 2;
            [[0, 0], [-r, 0], [0, -r], [r, 0], [0, r]].forEach(([dx, dy], k) => { lm[(first + k) * 3] = (cx + dx) / c.W; lm[(first + k) * 3 + 1] = (cy + dy) / c.H; lm[(first + k) * 3 + 2] = lm[a1 * 3 + 2]; });
          }
          // brightness of the frame at a pixel, as the mirror's small CPU copy would give it (0..1)
          const sampleLum = (x: number, y: number) => {
            let s = 0, n = 0;
            for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
              s += S.img[Math.min(c.H - 1, Math.max(0, Math.round(y) + dy * 4)) * c.W + Math.min(c.W - 1, Math.max(0, Math.round(x) + dx * 4))]; n++;
            }
            return s / n / 255;
          };
          const warp = computeLiveWarp(base, edited, lm, c.W, c.H, CANONICAL_TRIANGLES, { shading: { nBase: nB, nEdit: nE, sampleLum, prevLight: null } });
          const a = compare(renderWarp(S.img, warp, c), G.img, S.face, G.face).meanAbs;
          const b = compare(renderWarpShaded(S.img, warp, c), G.img, S.face, G.face).meanAbs;
          expect(b, `${id} ${c.name} yaw ${yaw}`).toBeLessThanOrEqual(a * 1.01);
          plain += a; shaded += b;
        }
      }
    }
    expect(shaded).toBeLessThan(plain * 0.95);
  }, 300_000);
});
