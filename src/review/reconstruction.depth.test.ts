/**
 * Depth accuracy with a MediaPipe-like depth bias: the detector's z is regressed toward the average face,
 * so a nose that projects more than average is reported flatter in every view. Multi-view fusion must
 * recover the real depth from parallax (image positions in the side views), not just average the biased z.
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { ARC_POSES, PHONE_CAM, project, rng, similarityError, trueFace, with478 } from './reconstructionSynth';
import { fuseShape } from '../reconstruct/fusion';

function biasedViews(poses: [number, number][], noisePx: number) {
  const t478 = with478(trueFace()), c478 = with478(Float64Array.from(CANONICAL_POSITIONS));
  const R = rng(11);
  return poses.map(([yaw, pitch]) => {
    const pt = project(t478, yaw, pitch, PHONE_CAM), pc = project(c478, yaw, pitch, PHONE_CAM);
    const lm = Float32Array.from(pt.landmarks);
    for (let i = 0; i < 478; i++) {
      lm[i * 3 + 2] = pc.landmarks[i * 3 + 2]; // depth = the AVERAGE face's depth (worst case bias)
      lm[i * 3] += (R.g() * noisePx) / PHONE_CAM.width;
      lm[i * 3 + 1] += (R.g() * noisePx) / PHONE_CAM.height;
    }
    return { landmarks: lm, width: PHONE_CAM.width, height: PHONE_CAM.height, distanceCm: PHONE_CAM.distanceCm };
  });
}
const noseProj = (p: ArrayLike<number>) => p[4 * 3 + 2] - (p[234 * 3 + 2] + p[454 * 3 + 2]) / 2;

describe('depth from parallax (biased detector depth)', () => {
  const truth = trueFace();

  it('a full arc scan recovers most of the real extra nose projection and sub-mm mean error', () => {
    const f = fuseShape(biasedViews(ARC_POSES, 0.8));
    const e = similarityError(f.positions, truth);
    const est = noseProj(f.positions) * e.scale, tru = noseProj(truth), avg = noseProj(CANONICAL_POSITIONS);
    expect(e.mean * 10).toBeLessThan(0.6);              // was 0.85 mm with the old fixed depth trust
    // At least 60% of the difference from the average face is recovered (was ~51%).
    expect((est - avg) / (tru - avg)).toBeGreaterThan(0.6);
  });

  it('beats the old fixed depth trust on the same data', () => {
    const v = biasedViews(ARC_POSES, 0.8);
    const now = similarityError(fuseShape(v).positions, truth).mean;
    const old = similarityError(fuseShape(v, { depthWeight: 0.25, priorDepth: 0.35 }).positions, truth).mean;
    expect(now).toBeLessThan(old * 0.8);
  });
});
