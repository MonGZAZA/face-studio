/**
 * REVIEW (exposes a bug): the fusion models every view as a weak-perspective similarity (s R p + t), but
 * MediaPipe image landmarks are PERSPECTIVE projections. At a selfie distance (30-40 cm, arm's length)
 * the reconstructed 3D face inherits the "selfie distortion": the far-away face sides are compressed and
 * the near nose is magnified, in every view, so multi-view fusion does not average it out.
 * The same scan from a near-orthographic camera is reconstructed almost exactly, so this is the camera
 * model, not noise. For an aesthetic tool that measures nose width / jaw width against the person's own
 * proportions, a 5-10% systematic bias is a correctness problem.
 *
 * Expected to FAIL until the fusion undoes perspective (e.g. per-view focal/distance from the facial
 * transformation matrix translation or the iris size, then lift landmarks with x_ortho = x * depth_i / D).
 */
import { describe, expect, it } from 'vitest';
import { reconstruct } from '../reconstruct/reconstruct';
import { ARC_POSES, makeScan, trueFace, with478, PHONE_CAM, type Camera } from './reconstructionSynth';

const d = (p: ArrayLike<number>, a: number, b: number): number =>
  Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1], p[a * 3 + 2] - p[b * 3 + 2]);

/** Scale-free proportions (relative to the outer eye-corner distance). */
function proportions(p: ArrayLike<number>): Record<string, number> {
  const eyes = d(p, 33, 263);
  return {
    faceWidth: d(p, 234, 454) / eyes,
    jawWidth: d(p, 172, 397) / eyes,
    noseWidth: d(p, 129, 358) / eyes,
    faceHeight: d(p, 10, 152) / eyes,
  };
}

async function proportionErrors(cam: Camera): Promise<Record<string, number>> {
  const face = trueFace();
  const scan = makeScan(with478(face), ARC_POSES.map(([yaw, pitch]) => ({ yaw, pitch })), 0, cam);
  const model = await reconstruct(scan, undefined, { textureSize: 128 });
  const t = proportions(face), m = proportions(model.positions);
  return Object.fromEntries(Object.keys(t).map((k) => [k, m[k] / t[k] - 1]));
}

describe('review: perspective (selfie distance) bias in the fused shape', () => {
  it('control: near-orthographic camera reproduces the face proportions within 1.5%', async () => {
    const e = await proportionErrors({ ...PHONE_CAM, focalPx: PHONE_CAM.focalPx * 10, distanceCm: PHONE_CAM.distanceCm * 10 });
    for (const [k, v] of Object.entries(e)) expect(Math.abs(v), k).toBeLessThan(0.015);
  }, 60_000);

  it('BUG: phone at 35 cm (arm\'s length) - face/jaw/nose width proportions are off by more than 3%', async () => {
    const e = await proportionErrors(PHONE_CAM);
    // Observed: faceWidth -9.5%, jawWidth -6.7%, noseWidth +5.1%, faceHeight +3.5%.
    for (const [k, v] of Object.entries(e)) expect(Math.abs(v), `${k} relative error ${(v * 100).toFixed(1)}%`).toBeLessThan(0.03);
  }, 60_000);
});
