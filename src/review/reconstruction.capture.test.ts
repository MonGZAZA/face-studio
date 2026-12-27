/**
 * REVIEW: capture controller -> ScanResult -> reconstruct, driven by an independent perspective camera.
 * A cooperative simulated user follows the on-screen turn arrows; frames are rendered from a known face
 * and texture only when the controller grabs them. Checks that every yaw bin is reachable with the
 * documented sign convention (in actual image geometry, not only in pose.ts's own maths), that stored
 * pose angles match the truth with and without the transformation matrix, and that the captured result
 * reconstructs into a registered texture.
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_TRIANGLES, CANONICAL_UVS } from '../data/canonicalFace';
import type { ScanResult } from '../core/types';
import { reconstruct } from '../reconstruct/reconstruct';
import { fuseShape } from '../reconstruct/fusion';
import { getTexelRaster } from '../reconstruct/raster';
import { BINS, CaptureController, type ScanStatus } from '../scan/captureController';
import { poseFromLandmarks } from '../scan/pose';
import { measureRegistration, project, renderView, trueFace, with478, PHONE_CAM } from './reconstructionSynth';

const F478 = with478(trueFace());
const TICK = 55; // the live loop's DETECT_INTERVAL_MS

interface TruePose { yaw: number; pitch: number }

function simulate(withMatrix: boolean, speedDegPerS = 28): { st: ScanStatus; result: ScanResult | null; truth: Map<number, TruePose>; grabs: number } {
  const ctrl = new CaptureController();
  const pose: TruePose = { yaw: 0, pitch: 0 };
  const truth = new Map<number, TruePose>();
  let st: ScanStatus | null = null;
  let grabs = 0;
  for (let t = 0; t < 90_000; t += TICK) {
    const p = project(F478, pose.yaw, pose.pitch, PHONE_CAM);
    st = ctrl.update({
      timestamp: t, faceCount: 1, landmarks: p.landmarks, transform: withMatrix ? p.transform : null,
      frameWidth: PHONE_CAM.width, frameHeight: PHONE_CAM.height, quality: { sharpness: 150, brightness: 130 },
    }, () => { grabs++; truth.set(t, { ...pose }); return renderView(p); });
    if (st.done) break;
    const step = (speedDegPerS * TICK) / 1000;
    if (st.turn === 'left') pose.yaw = Math.min(64, pose.yaw + step);     // subject's own left = yaw > 0
    else if (st.turn === 'right') pose.yaw = Math.max(-64, pose.yaw - step);
    else if (st.turn === 'up') pose.pitch = Math.min(28, pose.pitch + step);
    else if (st.turn === 'down') pose.pitch = Math.max(-28, pose.pitch - step);
  }
  return { st: st!, result: ctrl.result(), truth, grabs };
}

describe('review: guided capture with a perspective camera', () => {
  for (const withMatrix of [true, false]) {
    it(`every bin fills and stored poses match the truth (${withMatrix ? 'facial transformation matrix' : 'landmark-only fallback'})`, () => {
      const { st, result, truth, grabs } = simulate(withMatrix);
      expect(st.done).toBe(true);
      expect(st.doneReason).toBe('complete');
      expect(st.elapsedMs).toBeLessThan(30_000);
      expect(grabs).toBeLessThan(60);
      expect(result!.views).toHaveLength(BINS.length);
      for (const v of result!.views) {
        const tp = truth.get(v.timestamp)!;
        expect(Math.abs(v.yawDeg - tp.yaw), `${v.id} yaw`).toBeLessThan(withMatrix ? 0.5 : 5);
        expect(Math.abs(v.pitchDeg - tp.pitch), `${v.id} pitch`).toBeLessThan(withMatrix ? 0.5 : 5);
        // Image geometry: yaw > 0 bins really show the nose right of the eye midpoint in the UNMIRRORED frame.
        const lm = v.landmarks;
        const noseOffset = lm[1 * 3] - (lm[33 * 3] + lm[263 * 3]) / 2;
        const bin = BINS.find((b) => v.id.startsWith(`${b.id}-`))!;
        if (bin.side === 'left') expect(noseOffset, v.id).toBeGreaterThan(0.01);
        if (bin.side === 'right') expect(noseOffset, v.id).toBeLessThan(-0.01);
        expect(v.image.width).toBe(PHONE_CAM.width);
      }
      const fv = result!.views[result!.frontalIndex];
      expect(Math.abs(fv.yawDeg)).toBeLessThan(5);
    });
  }

  it('landmark-only pose stays within 5 degrees of the truth across the capture range at 35 cm', () => {
    for (const yaw of [-50, -38, -20, -8, 0, 8, 20, 38, 50]) for (const pitch of [-20, 0, 20]) {
      const p = project(F478, yaw, pitch, PHONE_CAM);
      const est = poseFromLandmarks(p.landmarks, PHONE_CAM.width, PHONE_CAM.height)!;
      expect(Math.abs(est.yawDeg - yaw), `yaw ${yaw}/${pitch}`).toBeLessThan(5);
      expect(Math.abs(est.pitchDeg - pitch), `pitch ${yaw}/${pitch}`).toBeLessThan(5);
    }
  });

  it('the captured ScanResult reconstructs with consistent pose signs and a registered texture', async () => {
    const { result } = simulate(true);
    const fused = fuseShape(result!.views.map((v) => ({ landmarks: v.landmarks, width: v.image.width, height: v.image.height })));
    fused.alignments.forEach((a, k) => {
      const v = result!.views[k];
      expect(Math.abs(a.yawDeg - v.yawDeg), v.id).toBeLessThan(6);
      if (Math.abs(v.yawDeg) > 5) expect(Math.sign(a.yawDeg), v.id).toBe(Math.sign(v.yawDeg));
    });
    const model = await reconstruct(result!, undefined, { textureSize: 512 });
    expect(model.stats.yawRangeDeg[0]).toBeLessThan(-30);
    expect(model.stats.yawRangeDeg[1]).toBeGreaterThan(30);
    const reg = measureRegistration(model.texture, model.coverage, getTexelRaster(CANONICAL_UVS, CANONICAL_TRIANGLES, 512).kind);
    expect(reg.dotsMeasured).toBeGreaterThan(100);
    expect(reg.maxErrTexels).toBeLessThan(1.5);
  }, 60_000);
});
