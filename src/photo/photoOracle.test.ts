/**
 * The studio's photo view scored against the live-warp truth (see liveImageOracle.test.ts): the scanned face and the edited face are rendered
 * through real pinhole cameras with a texture glued to the surface; the photo renderer, given the unedited render as 'the photo', must
 * reproduce the edited render. Measured (grey levels): 0.26-0.74 mean error (the live warp: 0.14-1.57; no edit: 0.34-5.2) and at most 0.11% of
 * pixels more than 40 levels off, in every camera and for a frontal photo or one turned by 15 degrees.
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES, CANONICAL_UVS } from '../data/canonicalFace';
import { createEditEngine } from '../edit';
import { PRESETS } from '../edit/controls';
import { createImage } from '../core/image';
import type { FaceModel } from '../core/types';
import { createPhotoRenderer } from './renderer';
import { compare, projectModel, renderModel, type Cam } from '../live/rasterOracle';

const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
const engine = createEditEngine({ positions: new Float32Array(CANONICAL_POSITIONS), uvs: new Float32Array(936), triangles: CANONICAL_TRIANGLES, texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) }, coverage: new Uint8Array(1), source: 'sample', stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 } } as never);
const cams: (Cam & { name: string })[] = [{ name: 'phone 35 cm', W: 720, H: 1280, f: (1280 / 2) / Math.tan(63 * Math.PI / 360), D: 35 }, { name: 'laptop 55 cm', W: 1280, H: 720, f: (720 / 2) / Math.tan(42 * Math.PI / 360), D: 55 }];

describe('the photo renderer reproduces the true edited picture', () => {
  for (const id of ['soft-vline', 'thai-trend', 'refined-nose', 'fuller-lips']) it(id + ': small error in every camera, frontal or turned', () => {
    const edited = engine.apply(PRESETS.find((p) => p.id === id)!.params).positions;
    for (const c of cams) for (const yaw of [0, 15]) {
      const S = renderModel(base, base, CANONICAL_TRIANGLES, yaw, 0, c), G = renderModel(edited, base, CANONICAL_TRIANGLES, yaw, 0, c);
      const pb = projectModel(base, yaw, 0, c); const lm = new Float32Array(478 * 3);
      for (let i = 0; i < 468; i++) { lm[i*3] = pb.px[i] / c.W; lm[i*3+1] = pb.py[i] / c.H; lm[i*3+2] = -(c.f / c.D) * pb.z[i] / c.W; }
      const r = 0.585 * c.f / c.D; for (const [first, a1, a2] of [[468, 33, 133], [473, 362, 263]]) { const cx = (pb.px[a1] + pb.px[a2]) / 2, cy = (pb.py[a1] + pb.py[a2]) / 2; [[0,0],[-r,0],[0,-r],[r,0],[0,r]].forEach(([dx, dy], q) => { lm[(first+q)*3] = (cx+dx)/c.W; lm[(first+q)*3+1] = (cy+dy)/c.H; lm[(first+q)*3+2] = lm[a1*3+2]; }); }
      const photo = createImage(c.W, c.H); for (let o = 0; o < c.W * c.H; o++) { const v = Math.round(S.img[o]); photo.data[o*4] = v; photo.data[o*4+1] = v; photo.data[o*4+2] = v; photo.data[o*4+3] = 255; }
      const tex = createImage(64, 64, [200, 160, 140, 255]);
      const model = { positions: new Float32Array(CANONICAL_POSITIONS), uvs: new Float32Array(CANONICAL_UVS), triangles: CANONICAL_TRIANGLES, texture: tex, coverage: new Uint8Array(64 * 64), source: 'photo', frontal: { image: photo, landmarks: lm }, stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 } } as unknown as FaceModel;
      const renderer = createPhotoRenderer(model); expect(renderer, 'a renderer for the synthetic model').not.toBeNull();
      const out = createImage(c.W, c.H); renderer!.render(new Float32Array(CANONICAL_POSITIONS.length).map((_, i) => (i < edited.length ? edited[i] : 0)), tex, out);
      const gray = new Float32Array(c.W * c.H); for (let o = 0; o < gray.length; o++) gray[o] = out.data[o * 4];
      const ePhoto = compare(gray, G.img, S.face, G.face), none = compare(S.img, G.img, S.face, G.face);
      const label = id + ' ' + c.name + ' yaw ' + yaw;
      expect(ePhoto.meanAbs, label).toBeLessThan(1.0);
      expect(ePhoto.badFraction, label).toBeLessThan(0.002);
      if (none.meanAbs > 2) expect(ePhoto.meanAbs, label).toBeLessThan(none.meanAbs * 0.25);
    }
  }, 300_000);
});
