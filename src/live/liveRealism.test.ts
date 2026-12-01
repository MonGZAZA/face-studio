/**
 * Live mirror realism: One Euro smoothing, expression-proof pose fit, shading from the 3D model, and
 * the occlusion (hands / hair) mask mapping.
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { OneEuroVector } from './oneEuro';
import { fitLight, rotateNormals, shadingRatio, vertexNormals, type Light } from './shading';
import { liveSkinAmounts, skinRadiusPx } from './liveSkin';
import { makeRunGuard } from '../runGuard';
import { LIVE_RINGS, computeLiveWarp, skinWeights, trackingQuality } from './liveWarp';
import { RING_FRACTIONS, buildWarpMesh } from '../photo/mesh';
import { makeMaskGuard, occluderFromCategories, occluderMask, personFromCategories, segmentInterval } from './occlusion';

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

describe('occlusion from the category mask', () => {
  it('marks hair (1), body skin / hands (2) and accessories (5) as covering; background, face skin and clothes not', () => {
    const cat = Uint8Array.from([0, 1, 2, 3, 4, 5]);
    expect([...occluderFromCategories(cat)]).toEqual([0, 255, 255, 0, 0, 255]);
    const reuse = new Uint8Array(6);
    expect(occluderFromCategories(cat, reuse)).toBe(reuse);
  });
});

describe('segmentation budget', () => {
  it('spaces slow passes out so they cost at most a quarter of the time, within 2..12 frames', () => {
    expect(segmentInterval(0, 33)).toBe(2);        // not measured yet
    expect(segmentInterval(10, 33)).toBe(2);       // fast: every other frame at most
    expect(segmentInterval(35, 33)).toBe(5);
    expect(segmentInterval(85, 33)).toBe(11);
    expect(segmentInterval(400, 33)).toBe(12);     // capped
    expect(segmentInterval(85, 66)).toBe(6);       // slower camera frames: fewer frames between passes
  });
});

describe('tracking quality and sharpening inputs', () => {
  it('shows the full edit on a good fit and fades to nothing on a bad one', () => {
    expect(trackingQuality(0.01)).toBe(1);
    expect(trackingQuality(0.045)).toBe(1);
    expect(trackingQuality(0.07)).toBeGreaterThan(0.3);
    expect(trackingQuality(0.07)).toBeLessThan(0.7);
    expect(trackingQuality(0.2)).toBe(0);
    for (let e = 0; e < 0.2; e += 0.01) expect(trackingQuality(e + 0.01)).toBeLessThanOrEqual(trackingQuality(e) + 1e-12);
  });

  it('reports a tiny fit error for the scanned face and a large one for a different face', () => {
    const lm = liveLandmarks();
    const same = computeLiveWarp(base, base, lm, W, H, CANONICAL_TRIANGLES);
    expect(same.fitError).toBeLessThan(0.01);
    // A different face: noisy, much narrower jaw and a shifted nose.
    const other = new Float32Array(base);
    for (let i = 0; i < 468; i++) { other[i * 3] *= 0.8; other[i * 3 + 1] += 0.6 * Math.sin(i); other[i * 3 + 2] += 0.5 * Math.cos(i * 1.7); }
    const diff = computeLiveWarp(base, base, liveLandmarks(other), W, H, CANONICAL_TRIANGLES);
    expect(diff.fitError).toBeGreaterThan(same.fitError * 5);
  });

  it('gives each vertex a displacement for the sharpening, zero where nothing moved', () => {
    const edited = new Float32Array(base);
    edited[LM.noseTip * 3 + 2] += 0.3;
    const w = computeLiveWarp(base, edited, liveLandmarks(), W, H, CANONICAL_TRIANGLES);
    expect(w.shift.length).toBe(w.vertexCount);
    expect(Math.max(...w.shift)).toBeCloseTo(w.maxShiftPx, 4);
    expect(w.shift[LM.chin]).toBeLessThan(0.5);
    expect(w.shift[w.vertexCount - 1]).toBe(0); // fixed border
  });
});

describe('background bending', () => {
  /** Steepest slope of the displacement falloff (share of the jaw edit per face radius): sets how much a straight line bends. */
  function steepest(fractions: readonly number[], falloff: 'quadratic' | 'smooth'): { slope: number; weights: number[] } {
    const lm = new Float64Array(468 * 2);
    for (let i = 0; i < 468; i++) { lm[i * 2] = 640 + 24 * base[i * 3]; lm[i * 2 + 1] = 360 - 24 * base[i * 3 + 1]; }
    const mesh = buildWarpMesh(lm, 1280, 720, CANONICAL_TRIANGLES, undefined, { skipBackground: true, ringFractions: fractions, falloff });
    const w = mesh.rings.map((r) => r.weight);
    let slope = 0, prevW = 1, prevF = 0;
    mesh.rings.forEach((r, k) => { slope = Math.max(slope, (prevW - r.weight) / (fractions[k] - prevF)); prevW = r.weight; prevF = fractions[k]; });
    return { slope, weights: w };
  }

  it('the live warp fades the background movement out about twice as gently as the photo view', () => {
    const photo = steepest(RING_FRACTIONS, 'quadratic');
    const live = steepest(LIVE_RINGS, 'smooth');
    expect(live.slope).toBeLessThan(photo.slope * 0.6);
    expect(live.weights[live.weights.length - 1]).toBe(0);                       // frame fully still at the outer ring
    for (let i = 1; i < live.weights.length; i++) expect(live.weights[i]).toBeLessThanOrEqual(live.weights[i - 1]); // monotone
    expect(live.weights[0]).toBeGreaterThan(0.9); // right next to the jaw the background moves with the jaw edge
  });
});

describe('mask crash guard', () => {
  const memory = () => { const m = new Map<string, string>(); return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) }; };

  it('runs the mask on a first visit and after a clean run', () => {
    const st = memory();
    expect(makeMaskGuard(st).allowed()).toBe(true);
    const g = makeMaskGuard(st);
    g.begin(); g.ok();
    expect(makeMaskGuard(st).allowed()).toBe(true);
  });

  it('skips the mask next time when the last run never finished (freeze / crash)', () => {
    const st = memory();
    makeMaskGuard(st).begin(); // ... the tab froze here, nothing else was written
    expect(makeMaskGuard(st).allowed()).toBe(false);
    // The user can force it, and a clean run afterwards restores it.
    expect(makeMaskGuard(st, '?mask=1').allowed()).toBe(true);
    const g = makeMaskGuard(st, '?mask=1');
    g.begin(); g.ok();
    expect(makeMaskGuard(st).allowed()).toBe(true);
  });

  it('stays off after switching itself off for speed, and ?mask=0 always disables', () => {
    const st = memory();
    makeMaskGuard(st).off();
    expect(makeMaskGuard(st).allowed()).toBe(false);
    expect(makeMaskGuard(memory(), '?mask=0').allowed()).toBe(false);
    // ok() must not undo an 'off' verdict.
    const g = makeMaskGuard(st); g.ok();
    expect(makeMaskGuard(st).allowed()).toBe(false);
  });

  it('a skip expires after a day so a one-off does not disable the mask for good', () => {
    const st = memory();
    let t = 1_000_000;
    const clock = () => t;
    makeMaskGuard(st, '', clock).begin();
    expect(makeMaskGuard(st, '', clock).allowed()).toBe(false);
    t += 23 * 3600 * 1000;
    expect(makeMaskGuard(st, '', clock).allowed()).toBe(false);
    t += 2 * 3600 * 1000;
    expect(makeMaskGuard(st, '', clock).allowed()).toBe(true);
    // A confirmed-ok state never expires into a skip.
    const g = makeMaskGuard(st, '', clock); g.begin(); g.ok();
    t += 100 * 24 * 3600 * 1000;
    expect(makeMaskGuard(st, '', clock).allowed()).toBe(true);
  });

  it('the same guard protects other optional work under its own key and query parameter', () => {
    const st = memory();
    makeRunGuard('chom.profileFit', 'profileFit', st).begin();                 // the profile fit never finished
    expect(makeRunGuard('chom.profileFit', 'profileFit', st).allowed()).toBe(false);
    expect(makeMaskGuard(st).allowed()).toBe(true);                             // the mask has its own memory
    expect(makeRunGuard('chom.profileFit', 'profileFit', st, '?profileFit=1').allowed()).toBe(true);
    expect(makeRunGuard('chom.profileFit', 'profileFit', memory(), '?profileFit=0').allowed()).toBe(false);
  });

  it('works without usable storage', () => {
    expect(makeMaskGuard(null).allowed()).toBe(true);
    const broken = { getItem: () => { throw new Error('denied'); }, setItem: () => { throw new Error('denied'); } };
    const g = makeMaskGuard(broken);
    expect(g.allowed()).toBe(true);
    expect(() => { g.begin(); g.ok(); g.off(); }).not.toThrow();
  });
});

describe('live skin retouch', () => {
  it('maps the sliders to capped amounts and fades with the compare strength', () => {
    expect(liveSkinAmounts(undefined)).toEqual({ smooth: 0, tone: 0 });
    expect(liveSkinAmounts({ smooth: 0, evenTone: 0 })).toEqual({ smooth: 0, tone: 0 });
    const full = liveSkinAmounts({ smooth: 1, evenTone: 1 });
    expect(full.smooth).toBeLessThan(0.8); expect(full.smooth).toBeGreaterThan(0.6); // never fully plastic
    expect(full.tone).toBeLessThan(0.75);
    const half = liveSkinAmounts({ smooth: 1, evenTone: 1 }, 0.5);
    expect(half.smooth).toBeCloseTo(full.smooth / 2, 9);
    expect(liveSkinAmounts({ smooth: 1, evenTone: 1 }, 0)).toEqual({ smooth: 0, tone: 0 }); // "hold to see before"
    expect(liveSkinAmounts({ smooth: 7, evenTone: -3 })).toEqual({ smooth: full.smooth, tone: 0 }); // clamped
    expect(liveSkinAmounts({ smooth: NaN })).toEqual({ smooth: 0, tone: 0 });
  });

  it('scales the filter radius with the face size', () => {
    expect(skinRadiusPx(100)).toBe(1.5);
    expect(skinRadiusPx(400)).toBeCloseTo(4.8, 6);
    expect(skinRadiusPx(800)).toBeGreaterThan(skinRadiusPx(400));
  });

  it('marks skin vertices only: eyes, brows and lips and the band are 0, cheeks and forehead are 1-ish', () => {
    const w = computeLiveWarp(base, base, liveLandmarks(), W, H, CANONICAL_TRIANGLES);
    expect(w.skin.length).toBe(w.vertexCount);
    expect(w.skin[LM.upperLipTop]).toBe(0);
    expect(w.skin[LM.eyeOuterLeft]).toBe(0);
    expect(w.skin[LM.cheekLeft]).toBeGreaterThan(0.4);   // near the face edge: eased out on purpose
    expect(w.skin[LM.noseBridge]).toBeGreaterThan(0.95);  // central skin: full
    for (let i = 468; i < w.vertexCount; i++) expect(w.skin[i]).toBe(0);
    expect(w.faceWidthPx).toBeGreaterThan(100);
  });
});

describe('person mask (the background keeps still)', () => {
  it('marks every non-background class as person and grows it a little past the outline', () => {
    // 9x1 strip: background everywhere except hair (1) at x=4 and clothes (4) at x=5.
    const cat = [0, 0, 0, 0, 1, 4, 0, 0, 0];
    const m = [...personFromCategories(cat, 9, 1, 1)];
    expect(m).toEqual([0, 0, 0, 255, 255, 255, 255, 0, 0]); // grown by one cell each way
    expect([...personFromCategories(cat, 9, 1, 0)]).toEqual([0, 0, 0, 0, 255, 255, 0, 0, 0]);
  });

  it('grows vertically too, reuses its buffer, and an all-background frame stays empty', () => {
    const cat = new Uint8Array(5 * 5); cat[12] = 3; // one face-skin cell in the middle
    const m = personFromCategories(cat, 5, 5, 1);
    expect(m.filter((v) => v === 255).length).toBe(9);
    expect(personFromCategories(cat, 5, 5, 1, m)).toBe(m);
    expect(personFromCategories(new Uint8Array(25), 5, 5, 2).every((v) => v === 0)).toBe(true);
  });
});
