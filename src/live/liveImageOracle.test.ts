/**
 * Whole-image oracle for the live warp (see rasterOracle.ts): the edited face with a texture glued to its surface, drawn through a real
 * pinhole camera, against the unedited frame re-drawn through the warp exactly as the mirror draws it. This catches what vertex
 * positions cannot: folded or mirrored triangles, vacated skin left behind, background dragged into the face.
 * Measured (grey levels, texture period ~30 px): warp 0.2-1.4 mean error against 0.5-5 with no warp; at most 0.15% of pixels more than
 * 40 grey levels off (0.4% before inside-out triangles were hidden instead of shrinking the jaw edit). Under expressions (mouth open
 * 2 / 4.5 cm, smile, raised brows) the error grows by at most ~0.5 grey levels (worst 1.8, 0.24% bad pixels).
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { createEditEngine } from '../edit';
import { PRESETS } from '../edit/controls';
import { computeLiveWarp } from './liveWarp';
import { browRaise, openMouth, smile } from './expressions';
import { compare, projectModel, renderModel, renderWarp, type Cam } from './rasterOracle';

const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
const engine = createEditEngine({
  positions: new Float32Array(CANONICAL_POSITIONS), uvs: new Float32Array(936), triangles: CANONICAL_TRIANGLES,
  texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) }, coverage: new Uint8Array(1), source: 'sample',
  stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 },
} as never);

const CAMS: (Cam & { name: string })[] = [
  { name: 'phone 35 cm', W: 720, H: 1280, f: 1280 / 2 / Math.tan((63 * Math.PI) / 360), D: 35 },
  { name: 'laptop 55 cm', W: 1280, H: 720, f: 720 / 2 / Math.tan((42 * Math.PI) / 360), D: 55 },
];

/** Landmarks as the tracker would report them for `face` seen through camera `c` (plus iris points, for the distance estimate). */
function landmarksSeen(c: Cam, yaw: number, pitch: number, face: Float32Array = base): Float32Array {
  const pb = projectModel(face, yaw, pitch, c);
  const lm = new Float32Array(478 * 3);
  for (let i = 0; i < 468; i++) { lm[i * 3] = pb.px[i] / c.W; lm[i * 3 + 1] = pb.py[i] / c.H; lm[i * 3 + 2] = (-(c.f / c.D) * pb.z[i]) / c.W; }
  // The iris sits at the eye plane, nearer the camera than the model origin: drawn at the origin's distance it was ~10% too small, which made the app's
  // distance estimate (from the iris) read the origin distance instead of the eye distance (note 75).
  const zEye = (pb.z[33] + pb.z[133] + pb.z[362] + pb.z[263]) / 4;
  const r = (0.585 * c.f) / (c.D - zEye); // the iris is 1.17 cm wide
  for (const [first, a1, a2] of [[468, 33, 133], [473, 362, 263]]) {
    const cx = (pb.px[a1] + pb.px[a2]) / 2, cy = (pb.py[a1] + pb.py[a2]) / 2;
    [[0, 0], [-r, 0], [0, -r], [r, 0], [0, r]].forEach(([dx, dy], k) => {
      lm[(first + k) * 3] = (cx + dx) / c.W; lm[(first + k) * 3 + 1] = (cy + dy) / c.H; lm[(first + k) * 3 + 2] = lm[a1 * 3 + 2];
    });
  }
  return lm;
}

describe('the warped frame matches the true edited render, as an image', () => {
  for (const id of ['soft-vline', 'thai-trend', 'refined-nose']) {
    it(`${id}: small error everywhere, no folded patches`, () => {
      const edited = engine.apply(PRESETS.find((p) => p.id === id)!.params).positions;
      for (const c of CAMS) {
        for (const [yaw, pitch] of [[0, 0], [25, 0], [0, 15]]) {
          const S = renderModel(base, base, CANONICAL_TRIANGLES, yaw, pitch, c);
          const G = renderModel(edited, base, CANONICAL_TRIANGLES, yaw, pitch, c);
          const warp = computeLiveWarp(base, edited, landmarksSeen(c, yaw, pitch), c.W, c.H, CANONICAL_TRIANGLES);
          const e = compare(renderWarp(S.img, warp, c), G.img, S.face, G.face);
          const none = compare(S.img, G.img, S.face, G.face);
          const label = `${c.name} yaw ${yaw} pitch ${pitch}`;
          expect(e.meanAbs, label).toBeLessThan(1.6);
          expect(e.badFraction, label).toBeLessThan(0.0035); // presets are 1.5x larger since note 91: a bigger edit has a few more steep-edge pixels // 0.0025 before the iris was drawn at the eye plane (note 75): the same warp, a more truthful distance
          if (none.meanAbs > 2) expect(e.meanAbs, label).toBeLessThan(none.meanAbs * 0.4); // a real edit must be mostly reproduced
        }
      }
    }, 120_000);
  }
});

describe('the warped frame stays right while the person makes an expression', () => {
  // The tracker sees the expressive face (mouth open, smile, raised brows); the edit, defined on the neutral scan, rides on top of it.
  const EXPRESSIONS: [string, (p: Float32Array) => Float32Array][] = [
    ['neutral', (p) => p], ['mouth open 2 cm', (p) => openMouth(p, 2)], ['mouth open 4.5 cm', (p) => openMouth(p, 4.5)],
    ['smile', smile], ['brows raised', browRaise],
  ];
  for (const id of ['soft-vline', 'thai-trend', 'fuller-lips']) {
    it(`${id}: error stays small under every expression`, () => {
      const edited = engine.apply(PRESETS.find((p) => p.id === id)!.params).positions;
      for (const c of CAMS) {
        for (const [name, express] of EXPRESSIONS) {
          const shown = express(base);
          const truth = new Float32Array(base.length);
          for (let i = 0; i < truth.length; i++) truth[i] = shown[i] + (edited[i] - base[i]);
          const S = renderModel(shown, base, CANONICAL_TRIANGLES, 0, 0, c);
          const G = renderModel(truth, base, CANONICAL_TRIANGLES, 0, 0, c);
          const warp = computeLiveWarp(base, edited, landmarksSeen(c, 0, 0, shown), c.W, c.H, CANONICAL_TRIANGLES);
          const e = compare(renderWarp(S.img, warp, c), G.img, S.face, G.face);
          expect(e.meanAbs, `${c.name} ${name}`).toBeLessThan(2.2);
          expect(e.badFraction, `${c.name} ${name}`).toBeLessThan(0.004);
        }
      }
    }, 120_000);
  }
});
