/**
 * Occluder oracle: a hand-shaped ellipse (its own bright texture) lies over the lower face in the camera frame and in the truth alike; the jaw
 * edit moves the face under it. The plain warp drags the hand pixels along with the face (error inside the hand 4.3-7.0 grey levels); the shader's
 * occlusion mix (the frame is shown untouched where the mask covers) brings that to 1.0-4.2, and a segmenter that cuts the outline 3 px too tight
 * still halves the error (2.1-4.6). A mask 3 px too wide shows the unedited frame in a thin strip of face next to the hand (+1.3-1.7 grey levels in
 * an 8 px ring). The rest of the face is untouched by the rule. Fundamental limit left: the face texture that belongs where the hand was hidden
 * is not in the frame, so the ring beside the hand keeps an error of 2-5 grey levels whatever the rule does.
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { createEditEngine } from '../edit';
import { PRESETS } from '../edit/controls';
import { computeLiveWarp } from './liveWarp';
import { dilateMask, erodeMask, projectModel, renderModel, renderWarpWithOccluder, type Cam } from './rasterOracle';

const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
const engine = createEditEngine({
  positions: new Float32Array(CANONICAL_POSITIONS), uvs: new Float32Array(936), triangles: CANONICAL_TRIANGLES,
  texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) }, coverage: new Uint8Array(1), source: 'sample',
  stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 },
} as never);
const cam: Cam = { W: 720, H: 1280, f: 1280 / 2 / Math.tan((63 * Math.PI) / 360), D: 35 };

describe('a hand in front of the lower face stays put while the jaw is edited', () => {
  for (const id of ['soft-vline', 'thai-trend']) {
    it(`${id}: the occlusion mix removes most of the hand's displacement, even with an imperfect mask`, () => {
      const edited = engine.apply(PRESETS.find((p) => p.id === id)!.params).positions;
      const pb = projectModel(base, 0, 0, cam), lm = new Float32Array(478 * 3);
      for (let i = 0; i < 468; i++) { lm[i * 3] = pb.px[i] / cam.W; lm[i * 3 + 1] = pb.py[i] / cam.H; lm[i * 3 + 2] = (-(cam.f / cam.D) * pb.z[i]) / cam.W; }
      const r = (0.585 * cam.f) / cam.D;
      for (const [first, a1, a2] of [[468, 33, 133], [473, 362, 263]]) {
        const cx = (pb.px[a1] + pb.px[a2]) / 2, cy = (pb.py[a1] + pb.py[a2]) / 2;
        [[0, 0], [-r, 0], [0, -r], [r, 0], [0, r]].forEach(([dx, dy], q) => { lm[(first + q) * 3] = (cx + dx) / cam.W; lm[(first + q) * 3 + 1] = (cy + dy) / cam.H; lm[(first + q) * 3 + 2] = lm[a1 * 3 + 2]; });
      }
      const faceW = Math.abs(pb.px[454] - pb.px[234]);
      const S0 = renderModel(base, base, CANONICAL_TRIANGLES, 0, 0, cam), G0 = renderModel(edited, base, CANONICAL_TRIANGLES, 0, 0, cam);
      const S = Float32Array.from(S0.img), G = Float32Array.from(G0.img), hand = new Uint8Array(cam.W * cam.H);
      const hcx = pb.px[152], hcy = pb.py[152] - 0.25 * faceW, hrx = 0.3 * faceW, hry = 0.2 * faceW;
      for (let y = 0; y < cam.H; y++) for (let x = 0; x < cam.W; x++) {
        if (((x - hcx) / hrx) ** 2 + ((y - hcy) / hry) ** 2 <= 1) { hand[y * cam.W + x] = 1; const v = 175 + 40 * Math.sin(x / 6) * Math.cos(y / 7); S[y * cam.W + x] = v; G[y * cam.W + x] = v; }
      }
      const warp = computeLiveWarp(base, edited, lm, cam.W, cam.H, CANONICAL_TRIANGLES);
      const near = dilateMask(hand, cam.W, cam.H, 8);
      const inside = (img: Float32Array) => { let s = 0, n = 0; for (let o = 0; o < img.length; o++) if (hand[o]) { s += Math.abs(img[o] - G[o]); n++; } return s / n; };
      const ring = (img: Float32Array) => { let s = 0, n = 0; for (let o = 0; o < img.length; o++) if (near[o] && !hand[o]) { s += Math.abs(img[o] - G[o]); n++; } return s / n; };
      const rest = (img: Float32Array) => { let s = 0, n = 0; for (let o = 0; o < img.length; o++) if (!near[o] && (S0.face[o] || G0.face[o])) { s += Math.abs(img[o] - G[o]); n++; } return s / n; };
      const plain = renderWarpWithOccluder(S, warp, cam, null);
      const exact = renderWarpWithOccluder(S, warp, cam, hand);
      const tight = renderWarpWithOccluder(S, warp, cam, erodeMask(hand, cam.W, cam.H, 3));
      const wide = renderWarpWithOccluder(S, warp, cam, dilateMask(hand, cam.W, cam.H, 3));
      expect(inside(plain), 'the plain warp drags the hand').toBeGreaterThan(3.5);
      expect(inside(exact)).toBeLessThan(inside(plain) * 0.35);
      expect(inside(tight)).toBeLessThan(inside(plain) * 0.65);
      expect(ring(wide) - ring(exact)).toBeLessThan(2.6); // 1.4x larger preset since note 91
      expect(Math.abs(rest(exact) - rest(plain))).toBeLessThan(0.01);
    }, 120_000);
  }
});
