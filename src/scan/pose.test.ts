import { describe, expect, it } from 'vitest';
import { estimatePose, isUsableTransform, poseFromLandmarks, poseFromMatrix, poseFromRotation, rotationFromPose } from './pose';
import { DEFAULT_CAMERA, synthesizeDetection } from './synthetic';
import { LM } from '../core/landmarks';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';

const { width: W, height: H } = DEFAULT_CAMERA;
const px = (lm: Float32Array, i: number) => [lm[i * 3] * W, lm[i * 3 + 1] * H] as const;

describe('sign conventions (grounded in image geometry, not in our own maths)', () => {
  it('frontal: subject left eye (263) appears on the RIGHT of the unmirrored image', () => {
    const { landmarks } = synthesizeDetection({ yawDeg: 0, pitchDeg: 0, rollDeg: 0 });
    expect(px(landmarks, LM.eyeOuterLeft)[0]).toBeGreaterThan(px(landmarks, LM.eyeOuterRight)[0]);
  });

  it('turning toward own left moves the nose toward the subject left, i.e. image right', () => {
    const R = rotationFromPose({ yawDeg: 30, pitchDeg: 0, rollDeg: 0 });
    // Canonical nose tip after rotation must swing toward +X (subject's left) - the physical meaning of yaw>0.
    const n = [CANONICAL_POSITIONS[3], CANONICAL_POSITIONS[4], CANONICAL_POSITIONS[5]];
    expect(R[0] * n[0] + R[1] * n[1] + R[2] * n[2]).toBeGreaterThan(2);
    const { landmarks } = synthesizeDetection({ yawDeg: 30, pitchDeg: 0, rollDeg: 0 });
    const eyeMidX = (px(landmarks, LM.eyeOuterLeft)[0] + px(landmarks, LM.eyeOuterRight)[0]) / 2;
    expect(px(landmarks, LM.noseTip)[0]).toBeGreaterThan(eyeMidX + 10);
  });

  it('chin up raises the nose tip toward the eye line in the image', () => {
    const gap = (pitch: number) => {
      const { landmarks } = synthesizeDetection({ yawDeg: 0, pitchDeg: pitch, rollDeg: 0 });
      const eyeY = (px(landmarks, LM.eyeOuterLeft)[1] + px(landmarks, LM.eyeOuterRight)[1]) / 2;
      return px(landmarks, LM.noseTip)[1] - eyeY; // image y grows downward
    };
    expect(gap(20)).toBeLessThan(gap(0) - 5);
    expect(gap(-20)).toBeGreaterThan(gap(0) + 5);
  });

  it('positive roll lifts the subject left eye', () => {
    const { landmarks } = synthesizeDetection({ yawDeg: 0, pitchDeg: 0, rollDeg: 15 });
    expect(px(landmarks, LM.eyeOuterLeft)[1]).toBeLessThan(px(landmarks, LM.eyeOuterRight)[1] - 10);
  });
});

describe('poseFromRotation / rotationFromPose', () => {
  it('round-trips', () => {
    for (const p of [{ yawDeg: 35, pitchDeg: -12, rollDeg: 8 }, { yawDeg: -44, pitchDeg: 20, rollDeg: -15 }]) {
      const back = poseFromRotation(rotationFromPose(p));
      expect(back.yawDeg).toBeCloseTo(p.yawDeg, 6);
      expect(back.pitchDeg).toBeCloseTo(p.pitchDeg, 6);
      expect(back.rollDeg).toBeCloseTo(p.rollDeg, 6);
    }
  });
});

describe('recovering pose from synthetic detections', () => {
  const cases = [
    { yawDeg: 0, pitchDeg: 0, rollDeg: 0 },
    { yawDeg: 40, pitchDeg: 0, rollDeg: 0 },
    { yawDeg: -40, pitchDeg: 0, rollDeg: 0 },
    { yawDeg: 20, pitchDeg: 0, rollDeg: 0 },
    { yawDeg: 0, pitchDeg: 18, rollDeg: 0 },
    { yawDeg: 0, pitchDeg: -18, rollDeg: 0 },
    { yawDeg: 25, pitchDeg: -10, rollDeg: 8 },
    { yawDeg: -30, pitchDeg: 12, rollDeg: -10 },
  ];

  it('from the transformation matrix (exact)', () => {
    for (const p of cases) {
      const { transform } = synthesizeDetection(p);
      const got = poseFromMatrix(transform)!;
      expect(got.yawDeg).toBeCloseTo(p.yawDeg, 3);
      expect(got.pitchDeg).toBeCloseTo(p.pitchDeg, 3);
      expect(got.rollDeg).toBeCloseTo(p.rollDeg, 3);
    }
  });

  it('matrix with uniform scale still decodes', () => {
    const { transform } = synthesizeDetection({ yawDeg: 22, pitchDeg: 9, rollDeg: -4 });
    for (let i = 0; i < 12; i++) if (i % 4 !== 3) transform[i] *= 1.7;
    const got = poseFromMatrix(transform)!;
    expect(got.yawDeg).toBeCloseTo(22, 3);
    expect(got.pitchDeg).toBeCloseTo(9, 3);
  });

  it('from landmarks alone (perspective camera, within 3 degrees)', () => {
    for (const p of cases) {
      const { landmarks } = synthesizeDetection(p);
      const got = poseFromLandmarks(landmarks, W, H)!;
      expect(Math.abs(got.yawDeg - p.yawDeg)).toBeLessThan(3);
      expect(Math.abs(got.pitchDeg - p.pitchDeg)).toBeLessThan(3);
      expect(Math.abs(got.rollDeg - p.rollDeg)).toBeLessThan(3);
    }
  });

  it('landmark fallback degrades gracefully when the face is off-centre', () => {
    // Off-axis, the camera genuinely sees the face from a different angle (line-of-sight yaw differs from
    // camera-axis yaw by atan(6/32) ~ 10.6 deg). The weak-perspective fit lands in between; it must keep
    // the sign and stay within that bracket.
    const yawAt = (dx: number) =>
      poseFromLandmarks(synthesizeDetection({ yawDeg: 30, pitchDeg: 0, rollDeg: 0 }, { ...DEFAULT_CAMERA, offsetCm: [dx, -4] }).landmarks, W, H)!.yawDeg;
    const centre = yawAt(0), right = yawAt(6), left = yawAt(-6);
    expect(right).toBeGreaterThan(centre);
    expect(left).toBeLessThan(centre);
    expect(Math.abs(right - centre)).toBeLessThan(11);
    expect(Math.abs(left - centre)).toBeLessThan(11);
  });

  it('estimatePose prefers the matrix and falls back when it is the identity placeholder', () => {
    const { landmarks, transform } = synthesizeDetection({ yawDeg: -25, pitchDeg: 5, rollDeg: 0 });
    expect(isUsableTransform(transform)).toBe(true);
    expect(estimatePose(landmarks, W, H, transform).yawDeg).toBeCloseTo(-25, 3);
    const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    expect(isUsableTransform(identity)).toBe(false);
    expect(Math.abs(estimatePose(landmarks, W, H, identity).yawDeg + 25)).toBeLessThan(3);
    expect(estimatePose(new Float32Array(10), W, H, null)).toEqual({ yawDeg: 0, pitchDeg: 0, rollDeg: 0 });
  });
});
