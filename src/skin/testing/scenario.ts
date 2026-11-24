/** Shared synthetic test scenario: canonical-UV face texture with injected spots, hairs, a mole. */
import { CANONICAL_UVS } from '../../data/canonicalFace';
import { LM } from '../../core/landmarks';
import { buildSkinMask, type SkinMask } from '../mask';
import { uvToTexel } from '../uv';
import type { RGBAImage } from '../../core/image';
import {
  addLine, addMole, addRedSpot, makeSkin, mulberry32, pickSkinPoints, toImage, type SkinFields, type Spot,
} from './synth';

export interface Scenario {
  size: number;
  clean: RGBAImage;
  image: RGBAImage;
  fields: SkinFields;
  mask: SkinMask;
  spots: Spot[];
  lines: { x0: number; y0: number; x1: number; y1: number }[];
  outside: Spot[];
  mole: Spot;
}

export const SPOT_RADII = [2.5, 3, 4, 5, 6, 7, 8, 10, 12, 3.5, 4.5, 5.5, 9, 3, 6.5, 11, 4, 7.5, 5, 14];

export function buildScenario(size = 1024, seed = 11): Scenario {
  const fields = makeSkin(size, seed);
  const clean = toImage(fields);
  const mask = buildSkinMask({ uvs: CANONICAL_UVS, coverage: null, width: size, height: size });
  const s = size / 1024;
  const lines = [
    { x0: 380 * s, y0: 205 * s, x1: 640 * s, y1: 165 * s, width: 1.4 * s, depth: 45 },  // stray hair on forehead
    { x0: 235 * s, y0: 610 * s, x1: 320 * s, y1: 720 * s, width: 2 * s, depth: 16 },    // fine wrinkle on cheek
  ];
  const exclude: { x: number; y: number; d: number }[] = [];
  for (const l of lines) for (let t = 0; t <= 1; t += 0.05) exclude.push({ x: l.x0 + (l.x1 - l.x0) * t, y: l.y0 + (l.y1 - l.y0) * t, d: 45 * s });
  const rng = mulberry32(seed * 31 + 5);
  const molePt = pickSkinPoints(mask.weight, size, 1, rng, 30 * s, 60 * s, exclude)[0];
  const mole: Spot = { x: molePt.x, y: molePt.y, r: 3 * s };
  exclude.push({ x: mole.x, y: mole.y, d: 50 * s });
  const pts = pickSkinPoints(mask.weight, size, SPOT_RADII.length, rng, 34 * s, 70 * s, exclude);
  const spots: Spot[] = pts.map((p, i) => ({ x: p.x, y: p.y, r: SPOT_RADII[i] * s }));
  for (const sp of spots) addRedSpot(fields, sp);
  for (const l of lines) addLine(fields, l.x0, l.y0, l.x1, l.y1, l.width, l.depth);
  addMole(fields, mole);
  // Red spots outside the skin mask (inside an eye and on the lips) must be ignored.
  const c = (i: number) => uvToTexel(CANONICAL_UVS[i * 2], CANONICAL_UVS[i * 2 + 1], size, size);
  const eyeR = c(LM.eyeOuterRight), eyeRi = c(LM.eyeInnerRight);
  const lipTop = c(LM.upperLipTop), lipBottom = c(LM.lowerLipBottom);
  const outside: Spot[] = [
    { x: (eyeR.x + eyeRi.x) / 2, y: (eyeR.y + eyeRi.y) / 2, r: 6 * s },
    { x: (lipTop.x + lipBottom.x) / 2 + 30 * s, y: (lipTop.y + lipBottom.y) / 2, r: 6 * s },
  ];
  for (const o of outside) addRedSpot(fields, o, 1.5);
  return { size, clean, image: toImage(fields), fields, mask, spots, lines, outside, mole };
}
