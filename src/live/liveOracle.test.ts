/**
 * Geometric oracle for the live warp: the scanned face is projected through a real pinhole camera (phone, laptop and webcam
 * presets, several head turns), once as scanned and once with the edit applied. The edited projection is the truth; the warp, given
 * only the tracker-style landmarks of the UNEDITED face (plus iris points, so the camera distance is estimated the way MediaPipe
 * output allows), must put every vertex the edit moves where the truth puts it. Measured: 0.1-0.5 px rms on average per preset, 1.5 px rms at worst.
 * The worst vertices are two steep triangles at the jaw/cheek corners in a frontal view, where the fold guard (`untangle`) holds the
 * silhouette edit back on purpose (the true projection folds there).
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { createEditEngine } from '../edit';
import { PRESETS } from '../edit/controls';
import { computeLiveWarp } from './liveWarp';

const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
const engine = createEditEngine({
  positions: new Float32Array(CANONICAL_POSITIONS), uvs: new Float32Array(936), triangles: CANONICAL_TRIANGLES,
  texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) }, coverage: new Uint8Array(1), source: 'sample',
  stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 },
} as never);

/** Pinhole projection of a model (cm) rotated by yaw / pitch, at distance D (cm) with focal length f (px). */
function project(pos: Float32Array, yawDeg: number, pitchDeg: number, D: number, f: number, W: number, H: number) {
  const a = (yawDeg * Math.PI) / 180, b = (pitchDeg * Math.PI) / 180;
  const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
  const out = new Float64Array(468 * 3);
  for (let i = 0; i < 468; i++) {
    const x0 = pos[i * 3], y0 = pos[i * 3 + 1], z0 = pos[i * 3 + 2];
    const x1 = ca * x0 + sa * z0, z1 = -sa * x0 + ca * z0;
    const y2 = cb * y0 - sb * z1, z2 = sb * y0 + cb * z1;
    const Z = D - z2;
    out[i * 3] = W / 2 + (f * x1) / Z; out[i * 3 + 1] = H / 2 - (f * y2) / Z; out[i * 3 + 2] = z2;
  }
  return out;
}

const CAMERAS = [
  { name: 'phone 35 cm', W: 720, H: 1280, vfov: 63, D: 35 },
  { name: 'laptop 55 cm', W: 1280, H: 720, vfov: 42, D: 55 },
  { name: 'webcam 65 cm', W: 1920, H: 1080, vfov: 40, D: 65 },
];

describe('the live warp matches the true perspective projection of the edited face', () => {
  for (const id of ['thai-trend', 'refined-nose', 'soft-vline']) {
    it(`${id}: within 1.6 px rms in every camera and head pose, 0.6 px on average`, () => {
      const edited = engine.apply(PRESETS.find((p) => p.id === id)!.params).positions;
      const rmsAll: number[] = [];
      for (const c of CAMERAS) {
        const f = (c.H / 2) / Math.tan((c.vfov * Math.PI) / 360);
        for (const [yaw, pitch] of [[0, 0], [20, 0], [40, 0], [0, 15]]) {
          const pb = project(base, yaw, pitch, c.D, f, c.W, c.H), pe = project(edited, yaw, pitch, c.D, f, c.W, c.H);
          const lm = new Float32Array(478 * 3);
          for (let i = 0; i < 468; i++) { lm[i * 3] = pb[i * 3] / c.W; lm[i * 3 + 1] = pb[i * 3 + 1] / c.H; lm[i * 3 + 2] = (-(f / c.D) * pb[i * 3 + 2]) / c.W; }
          const r = (0.585 * f) / c.D; // the iris is 1.17 cm wide
          for (const [first, a1, a2] of [[468, 33, 133], [473, 362, 263]]) {
            const cx = (pb[a1 * 3] + pb[a2 * 3]) / 2, cy = (pb[a1 * 3 + 1] + pb[a2 * 3 + 1]) / 2;
            [[0, 0], [-r, 0], [0, -r], [r, 0], [0, r]].forEach(([dx, dy], k) => { lm[(first + k) * 3] = (cx + dx) / c.W; lm[(first + k) * 3 + 1] = (cy + dy) / c.H; lm[(first + k) * 3 + 2] = lm[a1 * 3 + 2]; });
          }
          const w = computeLiveWarp(base, edited, lm, c.W, c.H, CANONICAL_TRIANGLES);
          let se = 0, n = 0;
          for (let i = 0; i < 468; i++) {
            if (Math.hypot(pe[i * 3] - pb[i * 3], pe[i * 3 + 1] - pb[i * 3 + 1]) < 0.5) continue; // only vertices the edit really moves
            se += (w.dstX[i] - pe[i * 3]) ** 2 + (w.dstY[i] - pe[i * 3 + 1]) ** 2; n++;
          }
          const rms = Math.sqrt(se / Math.max(1, n));
          expect(rms, `${c.name} yaw ${yaw} pitch ${pitch}`).toBeLessThan(1.6);
          rmsAll.push(rms);
        }
      }
      expect(rmsAll.reduce((x, y) => x + y, 0) / rmsAll.length).toBeLessThan(0.6); // measured 0.1-0.5 (the V-line preset is the hardest)
    });
  }
});