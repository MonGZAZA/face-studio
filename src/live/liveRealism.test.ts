/**
 * Live mirror realism: One Euro smoothing, expression-proof pose fit, shading from the 3D model, and
 * the occlusion (hands / hair) mask mapping.
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { OneEuroVector } from './oneEuro';
import { fitLight, rotateNormals, shadingRatio, vertexNormals, type Light } from './shading';
import { computeLiveWarp, skinWeights } from './liveWarp';
import { occluderMask } from './occlusion';

const W = 1280, H = 720;
const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));

function liveLandmarks(positions: Float32Array = base, s = 22): Float32Array {
  const lm = new Float32Array(478 * 3);
  for (let i = 0; i < 468; i++) {
    lm[i * 3] = (W / 2 + s * positions[i * 3]) / W;
    lm[i * 3 + 1] = (H / 2 - s * positions[i * 3 + 1]) / H;
    lm[i * 3 + 2] = (-s * positions[i * 3 + 2]) / W;
  }
  return lm;
}

describe('One Euro smoothing', () => {
  it('removes jitter when still and follows real motion with little lag', () => {
    const f = new OneEuroVector(1.2, 0.02);
    let seed = 1;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 - 0.5; };
    // Still: +-2 px noise around 500 px.
    let maxDev = 0;
    for (let k = 0; k < 120; k++) {
      const out = f.filter([500 + 4 * rnd()], k * 33);
      if (k > 30) maxDev = Math.max(maxDev, Math.abs(out[0] - 500));
    }
    expect(maxDev).toBeLessThan(1.2);
    // Fast move: 600 px/s for half a second. The filtered value should be close behind.
    let out = 0;
    for (let k = 0; k < 15; k++) out = f.filter([500 + 20 * (k + 1)], (120 + k) * 33)[0];
    expect(800 - out).toBeLessThan(40); // < 2 frames of lag
  });

  it('resets cleanly', () => {
    const f = new OneEuroVector();
    f.filter([0], 0); f.filter([0], 33);
    f.reset();
    expect(f.filter([100], 66)[0]).toBe(100);
  });
});

describe('expression-proof pose fit', () => {
  it('keeps nose edits in place when the mouth opens (rigid points only)', () => {
    const tip = LM.noseTip;
    const edited = new Float32Array(base);
    edited[tip * 3 + 1] -= 0.2;
    // Open mouth: lower face drops 8 mm.
    const talking = new Float32Array(base);
    for (let i = 0; i < 468; i++) if (base[i * 3 + 1] < base[LM.mouthCornerLeft * 3 + 1]) talking[i * 3 + 1] -= 0.8;
    const lm = liveLandmarks(talking);
    const rigid = computeLiveWarp(base, edited, lm, W, H, CANONICAL_TRIANGLES);
    const all = computeLiveWarp(base, edited, lm, W, H, CANONICAL_TRIANGLES, { rigidFit: false });
    const want = 0.2 * 22;
    const errRigid = Math.abs(rigid.dstY[tip] - rigid.srcY[tip] - want);
    const errAll = Math.abs(all.dstY[tip] - all.srcY[tip] - want);
    expect(errRigid).toBeLessThan(0.15 * want);
    expect(errRigid).toBeLessThanOrEqual(errAll + 1e-6);
    expect(rigid.rmsPx).toBeLessThan(0.5); // rigid points still fit perfectly
  });
});

describe('shading from the 3D model', () => {
  const nBase = vertexNormals(base, CANONICAL_TRIANGLES, 468);

  it('normals face the camera on the face front', () => {
    expect(nBase[LM.noseTip * 3 + 2]).toBeGreaterThan(0.5);
    expect(nBase[LM.forehead * 3 + 2]).toBeGreaterThan(0.5);
  });

  it('recovers the room light from skin brightness despite albedo outliers', () => {
    const L: Light = [0.55, 0.25, 0.15, 0.2];
    const w = skinWeights(base);
    const lum = new Float32Array(468);
    for (let i = 0; i < 468; i++) {
      lum[i] = L[0] + L[1] * nBase[i * 3] + L[2] * nBase[i * 3 + 1] + L[3] * nBase[i * 3 + 2];
      if (i % 37 === 0) lum[i] *= 0.4; // moles / makeup
    }
    const fit = fitLight(nBase, lum, w)!;
    expect(fit).not.toBeNull();
    for (let k = 0; k < 4; k++) expect(Math.abs(fit[k] - L[k])).toBeLessThan(0.05);
    // Eyes, brows and lips are excluded from the fit.
    expect(w[LM.eyeOuterLeft]).toBe(0);
    expect(w[LM.upperLipTop]).toBe(0);
    expect(w[LM.forehead]).toBe(1);
  });

  it('is exactly neutral without an edit and darkens surfaces turned away from the light', () => {
    const L: Light = [0.4, 0.4, 0, 0.3]; // light from +x
    const fade = new Float32Array(468).fill(1);
    const same = shadingRatio(L, nBase, nBase, fade);
    for (const r of same) expect(r).toBeCloseTo(1, 9);
    // Turn every normal toward -x (away from the light): darker.
    const turned = rotateNormals(nBase, [Math.cos(0.3), 0, -Math.sin(0.3), 0, 1, 0, Math.sin(0.3), 0, Math.cos(0.3)]);
    const r = shadingRatio(L, nBase, turned, fade);
    expect(r[LM.forehead]).toBeLessThan(0.97);
    // Fade 0 (face edge) keeps the frame untouched.
    expect(shadingRatio(L, nBase, turned, new Float32Array(468))[LM.forehead]).toBe(1);
  });

  it('a raised, narrower bridge changes the light on the nose sides in the live warp', () => {
    const edited = new Float32Array(base);
    for (const i of [168, 6, 197, 195, 5]) edited[i * 3 + 2] += 0.25;
    const nEdit = vertexNormals(edited, CANONICAL_TRIANGLES, 468);
    const L: Light = [0.5, 0.3, 0.2, 0.25];
    const lm = liveLandmarks();
    // Synthetic frame brightness = the light on the original face.
    const sampleLum = (x: number, y: number) => {
      let best = 0, bd = Infinity;
      for (let i = 0; i < 468; i++) { const d = (lm[i * 3] * W - x) ** 2 + (lm[i * 3 + 1] * H - y) ** 2; if (d < bd) { bd = d; best = i; } }
      return L[0] + L[1] * nBase[best * 3] + L[2] * nBase[best * 3 + 1] + L[3] * nBase[best * 3 + 2];
    };
    const w = computeLiveWarp(base, edited, lm, W, H, CANONICAL_TRIANGLES, { shading: { nBase, nEdit, sampleLum } });
    expect(w.light).not.toBeNull();
    let changed = 0;
    for (let i = 0; i < 468; i++) if (Math.abs(w.shade[i] - 1) > 0.01) changed++;
    expect(changed).toBeGreaterThan(3);
    // Untouched regions keep their light.
    expect(Math.abs(w.shade[LM.chin] - 1)).toBeLessThan(0.005);
    // The band (outside the face) is never shaded.
    for (let i = 468; i < w.vertexCount; i++) expect(w.shade[i]).toBe(1);
  });
});

describe('occlusion mask', () => {
  it('counts hair, body skin (hands) and accessories as covering the face, not face skin or clothes', () => {
    const n = 4;
    const classes = Array.from({ length: 6 }, () => new Float32Array(n));
    classes[3][0] = 1;          // face skin
    classes[2][1] = 1;          // a hand
    classes[1][2] = 0.6; classes[3][2] = 0.4; // hair edge over the forehead
    classes[4][3] = 1;          // clothes
    const m = occluderMask(classes);
    expect([...m]).toEqual([0, 255, 153, 0]);
  });
});
