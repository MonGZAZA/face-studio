import { describe, expect, it } from 'vitest';
import { makeScan, trueFace, with478, type Camera } from '../review/reconstructionSynth';
import { reconstruct } from './reconstruct';

/**
 * Regression: a single portrait taken with a long lens from far away (studio / cropped photo) must keep
 * its vertical proportions. The selfie perspective correction used to estimate a phone-like camera
 * distance from the iris and stretch the face by ~30%.
 */
describe('single photo keeps its proportions', () => {
  it('middle/lower third ratio of the 3D face matches the photo', async () => {
    const face = with478(trueFace());
    // 1.2 m away with a long focal length (portrait photo): nearly orthographic, face fills the frame.
    const tele: Camera = { width: 1024, height: 1024, focalPx: 470 * 5, distanceCm: 120 };
    const scan = makeScan(face, [{ yaw: 0, pitch: 0 }], 0, tele);
    // Unknown camera (like an uploaded photo): no usable transform, so distance would be guessed from the iris.
    scan.views[0].transform = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const model = await reconstruct({ ...scan, source: 'photo' }, undefined, { textureSize: 256, delight: false });
    const lm = scan.views[0].landmarks;
    const photoRatio = (lm[2 * 3 + 1] - lm[9 * 3 + 1]) / (lm[152 * 3 + 1] - lm[2 * 3 + 1]);
    const p = model.positions;
    const modelRatio = (p[9 * 3 + 1] - p[2 * 3 + 1]) / (p[2 * 3 + 1] - p[152 * 3 + 1]);
    expect(Math.abs(modelRatio / photoRatio - 1)).toBeLessThan(0.02); // old behaviour: ~4% off
  });
});
