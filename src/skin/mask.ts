/**
 * Skin mask in UV texture space: face oval minus eyes, brows, lips and nostrils, feathered,
 * and weighted by reconstruction coverage so never-observed (inpainted) texels are left alone.
 * Pure data; all sizes scale with the inter-ocular distance measured in the texture, so the
 * mask is correct for any texture resolution and for non-canonical UVs.
 */
import { LM } from '../core/landmarks';
import { boundsOf, gaussianBlur, smoothstep, type Rect } from './filters';
import { convexHull, fillCapsule, fillPolygon } from './geometry';
import { uvToTexel } from './uv';

export interface SkinMask {
  width: number;
  height: number;
  /** Final retouch weight 0..1 = feathered geometry * coverage weight. */
  weight: Float32Array;
  /** Feathered geometric skin mask 0..1, ignoring coverage (used for manual healing). */
  geometry: Float32Array;
  /** Binary skin region before feathering (1 = skin). */
  hard: Uint8Array;
  /** Bounding box of geometry > 0 (x1/y1 exclusive). */
  bbox: Rect;
  /** Distance between the outer eye corners, in texels. All mask/feature sizes derive from it. */
  iod: number;
}

export interface SkinMaskOptions {
  /** Exclusion dilations and feather, as fractions of the inter-ocular distance. */
  eyeDilate?: number;
  browDilate?: number;
  lipDilate?: number;
  nostrilRadius?: number;
  feather?: number;
  /** Coverage values (0..255) mapped to weight 0 -> 1 with a smoothstep. */
  coverageLow?: number;
  coverageHigh?: number;
}

const DEFAULTS: Required<SkinMaskOptions> = {
  eyeDilate: 0.032,     // ~13 px at 1024 (+ the inner feather ramp): lids + lashes stay untouched
  browDilate: 0.022,
  lipDilate: 0.014,     // vermilion border must stay crisp (the feather ramp adds ~2 sigma more)
  nostrilRadius: 0.05,
  feather: 0.012,       // ~5 px sigma at 1024
  coverageLow: 40,
  coverageHigh: 150,
};

export interface MaskInput {
  uvs: Float32Array;
  coverage?: Uint8Array | null;
  width: number;
  height: number;
}

function landmarkPts(uvs: Float32Array, idx: readonly number[], w: number, h: number): number[] {
  const out: number[] = [];
  for (const i of idx) {
    const t = uvToTexel(uvs[i * 2], uvs[i * 2 + 1], w, h);
    out.push(t.x, t.y);
  }
  return out;
}

export function buildSkinMask(input: MaskInput, options: SkinMaskOptions = {}): SkinMask {
  const o = { ...DEFAULTS, ...options };
  const { uvs, width: w, height: h } = input;
  const pt = (i: number) => uvToTexel(uvs[i * 2], uvs[i * 2 + 1], w, h);
  const eR = pt(LM.eyeOuterRight), eL = pt(LM.eyeOuterLeft);
  const iod = Math.max(8, Math.hypot(eL.x - eR.x, eL.y - eR.y));

  const hard = new Uint8Array(w * h);
  fillPolygon(hard, w, h, landmarkPts(uvs, LM.faceOval, w, h), 1);
  fillPolygon(hard, w, h, landmarkPts(uvs, LM.eyeLeft, w, h), 0, o.eyeDilate * iod);
  fillPolygon(hard, w, h, landmarkPts(uvs, LM.eyeRight, w, h), 0, o.eyeDilate * iod);
  fillPolygon(hard, w, h, convexHull(landmarkPts(uvs, LM.browLeft, w, h)), 0, o.browDilate * iod);
  fillPolygon(hard, w, h, convexHull(landmarkPts(uvs, LM.browRight, w, h)), 0, o.browDilate * iod);
  fillPolygon(hard, w, h, landmarkPts(uvs, LM.lipsOuter, w, h), 0, o.lipDilate * iod);
  // Nostrils: a disk on each opening plus a capsule under the tip through the subnasale,
  // which covers the dark openings and the columella shadow.
  const nR = pt(LM.nostrilRight), nL = pt(LM.nostrilLeft), sn = pt(LM.subnasale), col = pt(LM.columella);
  const rN = o.nostrilRadius * iod;
  fillCapsule(hard, w, h, nR.x, nR.y, nR.x, nR.y, rN, 0);
  fillCapsule(hard, w, h, nL.x, nL.y, nL.x, nL.y, rN, 0);
  fillCapsule(hard, w, h, nR.x, nR.y, sn.x, sn.y, rN * 0.7, 0);
  fillCapsule(hard, w, h, nL.x, nL.y, sn.x, sn.y, rN * 0.7, 0);
  fillCapsule(hard, w, h, col.x, col.y, sn.x, sn.y, rN * 0.7, 0);

  // Feather: blur the binary mask, then remap g = clamp(2 * blur - 1). On a straight edge the blur
  // is 0.5 exactly at the boundary, so the remapped ramp runs from 0 at the boundary to 1 about
  // 2 sigma inside it: the feather lies entirely INSIDE the hard skin region and never leaks onto
  // a lid, lip, brow or nostril (a plain blur would put ~12% weight on e.g. the mouth corner,
  // where the excluded wedge is narrow).
  const sigma = Math.max(1.5, o.feather * iod);
  const f = new Float32Array(w * h);
  for (let i = 0; i < f.length; i++) f[i] = hard[i];
  const geometry = gaussianBlur(f, w, h, sigma);
  for (let i = 0; i < geometry.length; i++) {
    const g = 2 * geometry[i] - 1;
    geometry[i] = g <= 1 / 256 ? 0 : g >= 1 ? 1 : hard[i] ? g : 0;
  }

  const weight = new Float32Array(w * h);
  const cov = input.coverage;
  for (let i = 0; i < weight.length; i++) {
    const g = geometry[i];
    if (g === 0) continue;
    weight[i] = cov ? g * smoothstep(o.coverageLow, o.coverageHigh, cov[i]) : g;
  }
  const bbox = boundsOf(geometry, w, h, 0) ?? { x0: 0, y0: 0, x1: 0, y1: 0 };
  return { width: w, height: h, weight, geometry, hard, bbox, iod };
}
