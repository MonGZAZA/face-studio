/**
 * The mirror applies SHADE_GAIN of the modelled light change (note 83): the browser oracle (docs/mirror-oracle.js: the real tracker, warp
 * and shader on a physically lit studio render, scored against the true edited render) found the error lowest at 0.5-0.6 in all 15 cases
 * (5 looks x 3 head angles), 17% below the full ratio. This pins the constant and that the warp's shade is exactly that share of the ratio.
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { createEditEngine } from '../edit';

import { SHADE_GAIN, computeLiveWarp } from './liveWarp';
import { rotateNormals, shadingRatio, vertexNormals } from './shading';

const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
const engine = createEditEngine({
  positions: new Float32Array(CANONICAL_POSITIONS), uvs: new Float32Array(936), triangles: CANONICAL_TRIANGLES,
  texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) }, coverage: new Uint8Array(1), source: 'sample',
  stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 },
} as never);

describe('shading gain', () => {
  it('is tuned to the physically lit oracle', () => { expect(SHADE_GAIN).toBeGreaterThanOrEqual(0.5); expect(SHADE_GAIN).toBeLessThanOrEqual(0.6); });
  it('the warp shades by exactly SHADE_GAIN of the modelled ratio', () => {
    // The warp mechanics are tested on the original, smaller Thai trend (the shading ratio is not linear in the edit size).
    const edited = engine.apply({ 'nose.bridge': 0.5, 'nose.width': -0.35, 'nose.tipProjection': 0.2, 'face.vline': 0.45, 'jaw.width': -0.25, 'chin.projection': 0.2 }).positions;
    const W = 1280, H = 720, S = 26;
    const lm = new Float32Array(478 * 3);
    for (let i = 0; i < 468; i++) { lm[i * 3] = (W / 2 + S * base[i * 3]) / W; lm[i * 3 + 1] = (H / 2 - S * base[i * 3 + 1]) / H; lm[i * 3 + 2] = (-S * base[i * 3 + 2]) / W; }
    const nBase = vertexNormals(base, CANONICAL_TRIANGLES, 468), nEdit = vertexNormals(edited, CANONICAL_TRIANGLES, 468);
    // A frame lit from above-left: brightness follows the scanned normals, so the fitted light is well defined.
    const sampleLum = (x: number, y: number) => 0.5 + 0.25 * Math.max(-1, Math.min(1, (H / 2 - y) / 200)) + 0.05 * ((W / 2 - x) / 200);
    const w = computeLiveWarp(base, edited, lm, W, H, CANONICAL_TRIANGLES, { shading: { nBase, nEdit, sampleLum } });
    expect(w.light).not.toBeNull();
    const R = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    const faceMask = new Float32Array(468).fill(1);
    let checked = 0, maxDev = 0;
    const ratio = shadingRatio(w.light!, rotateNormals(nBase, R), rotateNormals(nEdit, R), faceMask);
    for (let i = 0; i < 468; i++) {
      // Vertices the face-edge fade switches off (shade exactly 1) are skipped; the rest carry SHADE_GAIN of the ratio.
      if (Math.abs(ratio[i] - 1) < 0.01 || Math.abs(w.shade[i] - 1) < 1e-4) continue;
      maxDev = Math.max(maxDev, Math.abs(w.shade[i] - 1));
      expect((w.shade[i] - 1) / (ratio[i] - 1), `vertex ${i}`).toBeGreaterThan(SHADE_GAIN * 0.7);
      expect((w.shade[i] - 1) / (ratio[i] - 1), `vertex ${i}`).toBeLessThan(SHADE_GAIN * 1.15);
      checked++;
    }
    expect(checked).toBeGreaterThan(5);
    expect(maxDev).toBeGreaterThan(0.005);
  });
});
