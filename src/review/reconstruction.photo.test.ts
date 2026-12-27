/**
 * REVIEW: photo-view round trip and UV / orientation consistency across reconstruct -> skin -> photo.
 * A synthetic scan with a known UV dot pattern is reconstructed; then:
 *  - the photo renderer must reproduce the frontal photo exactly for the unedited shape;
 *  - an edit toward the subject's own left must move pixels toward the RIGHT of the unmirrored photo;
 *  - a retouch painted at the UV of a landmark must show up on that landmark in the photo
 *    (bake texture rows, skin texel convention and photo texel lookup agree);
 *  - a skin-engine heal at the UV of a dot must remove exactly that dot (HealSpot uv convention).
 */
import { beforeAll, describe, expect, it } from 'vitest';
import { cloneImage, createImage } from '../core/image';
import type { FaceModel } from '../core/types';
import { CANONICAL_UVS } from '../data/canonicalFace';
import { createPhotoRenderer } from '../photo';
import { reconstruct } from '../reconstruct/reconstruct';
import { createSkinEngine } from '../skin';
import { ARC_POSES, DOT_SPACING, makeScan, trueFace, trueIpd, with478, PHONE_CAM } from './reconstructionSynth';

const S = 1024;
const FACE = trueFace();
const F478 = with478(FACE);
let model: FaceModel;
let single: FaceModel;

beforeAll(async () => {
  model = await reconstruct(makeScan(F478, ARC_POSES.map(([yaw, pitch]) => ({ yaw, pitch })), 0), undefined, { textureSize: S });
  single = await reconstruct(makeScan(F478, [{ yaw: 4, pitch: -2 }], 0), undefined, { textureSize: S });
}, 120_000);

const texelOf = (u: number, v: number): [number, number] => [u * S - 0.5, (1 - v) * S - 0.5];

describe('review: photo view', () => {
  it('identity round trip: unedited positions + unretouched texture reproduce the frontal photo byte for byte', () => {
    for (const m of [model, single]) {
      const r = createPhotoRenderer(m)!;
      expect(r).not.toBeNull();
      const out = createImage(r.width, r.height);
      r.render(m.positions, m.texture, out);
      expect(Buffer.compare(Buffer.from(out.data), Buffer.from(m.frontal!.image.data))).toBe(0);
      // Full mesh rasterisation (no initial copy) must also be the identity warp.
      const full = createImage(r.width, r.height);
      (r as unknown as { render: (p: Float32Array, t: typeof m.texture, o: typeof full, opts: { full: boolean }) => void })
        .render(m.positions, m.texture, full, { full: true });
      let maxDiff = 0;
      for (let i = 0; i < full.data.length; i++) maxDiff = Math.max(maxDiff, Math.abs(full.data[i] - m.frontal!.image.data[i]));
      expect(maxDiff).toBeLessThanOrEqual(1);
    }
  });

  it('an edit toward the subject\'s own left (+X) moves the nose toward the RIGHT of the unmirrored photo, +Y moves it up', () => {
    const r = createPhotoRenderer(model)! as ReturnType<typeof createPhotoRenderer> & { projectEdited(p: Float32Array): Float64Array; landmarkPx: Float64Array };
    const moved = Float32Array.from(model.positions);
    moved[1 * 3] += 0.2;
    const px = r.projectEdited(moved);
    const dx = px[1 * 2] - r.landmarkPx[1 * 2];
    // True image motion of a 2 mm (model) nose-tip move: model cm = true cm * 6.3 / trueIPD.
    const trueCm = 0.2 * trueIpd(F478) / 6.3;
    const noseDepth = PHONE_CAM.distanceCm - FACE[1 * 3 + 2];
    const expectedPx = (PHONE_CAM.focalPx * trueCm) / noseDepth;
    expect(dx).toBeGreaterThan(0.5 * expectedPx);
    expect(dx).toBeLessThan(1.5 * expectedPx);
    const up = Float32Array.from(model.positions);
    up[1 * 3 + 1] += 0.2;
    const py = r.projectEdited(up);
    expect(py[1 * 2 + 1] - r.landmarkPx[1 * 2 + 1]).toBeLessThan(-0.5 * expectedPx);

    // And the rendered photo actually changes around the nose, not at the corners.
    const out = createImage(r.width, r.height);
    r.render(moved, model.texture, out);
    const photo = model.frontal!.image;
    const at = (x: number, y: number) => (Math.round(y) * photo.width + Math.round(x)) * 4;
    let changedNearNose = 0;
    for (let y = -6; y <= 6; y++) for (let x = -6; x <= 6; x++) {
      const i = at(r.landmarkPx[2] + x, r.landmarkPx[3] + y);
      if (Math.abs(out.data[i] - photo.data[i]) + Math.abs(out.data[i + 1] - photo.data[i + 1]) > 6) changedNearNose++;
    }
    expect(changedNearNose).toBeGreaterThan(5);
    expect(out.data.slice(0, 16)).toEqual(photo.data.slice(0, 16));
  });

  it('a retouch painted at the UV of a landmark appears on that landmark in the photo (not on its mirror)', () => {
    const r = createPhotoRenderer(model)! as ReturnType<typeof createPhotoRenderer> & { landmarkPx: Float64Array };
    const photo = model.frontal!.image;
    for (const lm of [50, 280, 151]) { // right cheek, left cheek, forehead
      const tex = cloneImage(model.texture);
      const [cx, cy] = texelOf(CANONICAL_UVS[lm * 2], CANONICAL_UVS[lm * 2 + 1]);
      for (let y = Math.floor(cy - 8); y <= Math.ceil(cy + 8); y++) for (let x = Math.floor(cx - 8); x <= Math.ceil(cx + 8); x++) {
        if (Math.hypot(x - cx, y - cy) > 8) continue;
        const i = (y * S + x) * 4;
        tex.data[i] = Math.min(255, tex.data[i] + 60); tex.data[i + 1] = Math.max(0, tex.data[i + 1] - 60);
      }
      const out = createImage(r.width, r.height);
      r.render(model.positions, tex, out);
      let sw = 0, sx = 0, sy = 0;
      for (let y = 0; y < photo.height; y++) for (let x = 0; x < photo.width; x++) {
        const i = (y * photo.width + x) * 4;
        const d = Math.max(0, out.data[i] - photo.data[i]);
        if (d > 5) { sw += d; sx += d * (x + 0.5); sy += d * (y + 0.5); }
      }
      expect(sw, `landmark ${lm}: retouch visible`).toBeGreaterThan(0);
      const err = Math.hypot(sx / sw - r.landmarkPx[lm * 2], sy / sw - r.landmarkPx[lm * 2 + 1]);
      expect(err, `landmark ${lm}: retouch centroid vs landmark (px)`).toBeLessThan(3);
    }
  });
});

describe('review: skin heal uses the same UV convention as the bake', () => {
  it('a HealSpot at the UV of a baked dot removes that dot and leaves a dot two grid steps away alone', () => {
    // Nearest grid dot to the right-cheek landmark 50, plus a control dot two steps toward the nose.
    const u0 = Math.round(CANONICAL_UVS[50 * 2] / DOT_SPACING) * DOT_SPACING;
    const v0 = Math.round(CANONICAL_UVS[50 * 2 + 1] / DOT_SPACING) * DOT_SPACING;
    const u1 = u0 + 2 * DOT_SPACING;
    const engine = createSkinEngine(model);
    const base = engine.render({ clearBlemishes: 0, smooth: 0, evenTone: 0, heals: [] });
    const healed = engine.render({ clearBlemishes: 0, smooth: 0, evenTone: 0, heals: [{ u: u0, v: v0, radius: 0.015 }] });
    const lum = (img: typeof base, u: number, v: number): number => {
      const [x, y] = texelOf(u, v);
      const i = (Math.round(y) * S + Math.round(x)) * 4;
      return img.data[i] + img.data[i + 1] + img.data[i + 2];
    };
    // The dot is dark in the base render and gets clearly lighter after healing at its UV.
    expect(lum(healed, u0, v0) - lum(base, u0, v0)).toBeGreaterThan(60);
    // The (v-flipped) location and the control dot are untouched.
    expect(Math.abs(lum(healed, u0, 1 - v0) - lum(base, u0, 1 - v0))).toBeLessThan(3);
    expect(Math.abs(lum(healed, u1, v0) - lum(base, u1, v0))).toBeLessThan(3);
  }, 60_000);
});
