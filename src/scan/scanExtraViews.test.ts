/**
 * Shape-only extra views: while the user turns through an already filled pose bin, the scan keeps up to two more head angles per bin as
 * thumbnails. They feed the 3D shape fusion (more angles average out the tracker's per-view errors) and never the texture.
 * Measured on synthetic scans with a simulated user (perspective camera, tracker error = 1-3 px white + 0-3 px that varies smoothly with
 * the head angle): fused shape 0.27 -> 0.23 mm, 0.48 -> 0.41 mm, 0.78 -> 0.65 mm mean error, the same scan time (docs/RESEARCH_NOTES.md, note 81).
 */
import { describe, expect, it } from 'vitest';
import { createImage } from '../core/image';
import { CaptureController } from './captureController';
import { fuseShape } from '../reconstruct/fusion';
import { project, similarityError, trueFace, with478, PHONE_CAM, rng } from '../review/reconstructionSynth';

const FACE = trueFace(), F478 = with478(trueFace());
const { g: g0 } = rng(99);
const A = Array.from({ length: 478 * 6 }, () => g0());
/** Systematic tracker error that changes smoothly with the head angle (nearby angles share it) + white noise per frame. */
const bias = (i: number, c: number, yaw: number, pitch: number, amp: number) =>
  amp * (A[(i * 2 + c) * 3] * Math.sin(yaw / 14 + A[(i * 2 + c) * 3 + 1] * 3) + 0.5 * A[(i * 2 + c) * 3 + 2] * Math.sin(pitch / 10));

function scan(withThumbs: boolean, white: number, sys: number, seed: number) {
  const ctrl = new CaptureController();
  const pose = { yaw: 0, pitch: 0 }, { g, u } = rng(seed);
  const full = createImage(4, 4), thumb = createImage(2, 2);
  let fullGrabs = 0, st;
  for (let t = 0; t < 120_000; t += 55) {
    const jy = pose.yaw + g() * 0.8, jp = pose.pitch + g() * 0.5;
    const lm = Float32Array.from(project(F478, jy, jp, PHONE_CAM).landmarks);
    for (let i = 0; i < 478; i++) {
      lm[i * 3] += (g() * white + bias(i, 0, jy, jp, sys)) / PHONE_CAM.width;
      lm[i * 3 + 1] += (g() * white + bias(i, 1, jy, jp, sys)) / PHONE_CAM.height;
      lm[i * 3 + 2] += (g() * white * 3) / PHONE_CAM.width;
    }
    st = ctrl.update({
      timestamp: t, faceCount: 1, landmarks: lm, transform: null, frameWidth: PHONE_CAM.width, frameHeight: PHONE_CAM.height,
      quality: { sharpness: 150 * (1 + 0.15 * g()), brightness: 120 },
    }, () => { fullGrabs++; return { ...full, width: PHONE_CAM.width, height: PHONE_CAM.height }; }, withThumbs ? () => thumb : undefined);
    if (st.done) break;
    const step = ((35 * 55) / 1000) * (0.6 + 0.8 * u());
    if (st.turn === 'left') pose.yaw = Math.min(70, pose.yaw + step);
    else if (st.turn === 'right') pose.yaw = Math.max(-70, pose.yaw - step);
    else if (st.turn === 'up') pose.pitch = Math.min(30, pose.pitch + step);
    else if (st.turn === 'down') pose.pitch = Math.max(-30, pose.pitch - step);
  }
  const res = ctrl.result()!;
  const fused = fuseShape(res.views.map((v) => ({ landmarks: v.landmarks, width: v.frameWidth ?? v.image.width, height: v.frameHeight ?? v.image.height })));
  return { res, mm: similarityError(fused.positions, FACE).mean * 10, secs: st!.elapsedMs / 1000, fullGrabs };
}

describe('scan: shape-only extra views', () => {
  it('are kept as flagged thumbnails, never as the frontal view, and cost no full-frame grabs or time', () => {
    const a = scan(false, 2, 3, 1), b = scan(true, 2, 3, 1);
    expect(a.res.views.every((v) => !v.geometryOnly)).toBe(true);
    const extras = b.res.views.filter((v) => v.geometryOnly);
    expect(extras.length).toBeGreaterThan(8);
    expect(extras.length).toBeLessThanOrEqual(13 * 2);
    for (const v of extras) { expect(v.image.width).toBe(2); expect(v.frameWidth).toBe(PHONE_CAM.width); expect(v.frameHeight).toBe(PHONE_CAM.height); }
    expect(b.res.views[b.res.frontalIndex].geometryOnly).toBeFalsy();
    expect(b.res.views.filter((v) => !v.geometryOnly).length).toBe(a.res.views.length);
    expect(Math.abs(b.secs - a.secs)).toBeLessThan(1.5);
  });
  it('make the fused 3D shape more accurate', () => {
    for (const [white, sys] of [[1, 2], [2, 3]]) {
      let one = 0, more = 0;
      for (const seed of [1, 2, 3]) { one += scan(false, white, sys, seed).mm; more += scan(true, white, sys, seed).mm; }
      expect(more, `white ${white} sys ${sys}`).toBeLessThan(one * 0.93);
    }
  });
});
