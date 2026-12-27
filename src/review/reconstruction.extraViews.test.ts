/** REVIEW: shape-only extra views (thumbnails) go into the 3D shape but never into the texture, the hair or the profile views. */
import { describe, expect, it } from 'vitest';
import { reconstruct } from '../reconstruct/reconstruct';
import { createImage } from '../core/image';
import { ARC_POSES, makeScan, makeView, trueFace, with478, PHONE_CAM } from './reconstructionSynth';

describe('review: reconstruction with shape-only extra views', () => {
  it('uses full frames only for texture / hair / profile and still builds the model', async () => {
    const F478 = with478(trueFace());
    const scan = makeScan(F478, ARC_POSES.map(([yaw, pitch]) => ({ yaw, pitch })), 0);
    const fullCount = scan.views.length;
    for (const [k, yaw] of [-33, -21, -12, 4, 12, 21, 33].entries()) {
      const v = makeView(F478, { yaw, pitch: 0, noiseXY: 1 }, PHONE_CAM, 5000 + k, `x${k}`);
      scan.views.push({ ...v, image: createImage(8, 5), geometryOnly: true, frameWidth: PHONE_CAM.width, frameHeight: PHONE_CAM.height });
    }
    const model = await reconstruct(scan, undefined, { textureSize: 256, delight: false });
    expect(model.stats.viewsUsed).toBeLessThanOrEqual(fullCount);
    expect(model.frontal?.image.width).toBe(PHONE_CAM.width);
    // Hair and profile views may be crops of a frame, but never the 8 px thumbnails.
    for (const h of model.hairViews ?? []) expect(h.image.width).toBeGreaterThan(64);
    for (const p of model.profileViews ?? []) { const w = (p as { image?: { width: number } }).image?.width; if (w !== undefined) expect(w).toBeGreaterThan(64); }
    expect(Number.isFinite(model.positions[0])).toBe(true);
  }, 120_000);
});
