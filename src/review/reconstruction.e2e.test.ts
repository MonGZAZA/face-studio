/**
 * REVIEW: end-to-end scan -> reconstruct correctness on independent perspective-camera synthetic scans
 * (see reconstructionSynth.ts). Known true shape + known UV texture (ramps + dot grid) are rendered into
 * unmirrored frames, landmarks are produced in MediaPipe format, and the reconstruction is compared with
 * the truth: fused shape, metric scale, pose signs, texture registration (in texels), holes / seams,
 * robustness to a blink and to one outlier view, and the single-photo path.
 */
import { beforeAll, describe, expect, it } from 'vitest';
import type { FaceModel, ScanResult } from '../core/types';
import { CANONICAL_TRIANGLES, CANONICAL_UVS } from '../data/canonicalFace';
import { reconstruct } from '../reconstruct/reconstruct';
import { fuseShape } from '../reconstruct/fusion';
import { getTexelRaster } from '../reconstruct/raster';
import {
  ARC_POSES, groundTruthTexture, makeScan, measureRegistration, project, similarityError, trueFace, trueIpd, with478,
  silhouetteDistance, PHONE_CAM, type Camera, type SynthViewSpec,
} from './reconstructionSynth';

const S = 512;
const raster = getTexelRaster(CANONICAL_UVS, CANONICAL_TRIANGLES, S);
const FACE = trueFace();
const F478 = with478(FACE);
const ARC: SynthViewSpec[] = ARC_POSES.map(([yaw, pitch]) => ({ yaw, pitch }));
/** Near-orthographic camera (same image scale, 10x farther): isolates the fusion maths from perspective. */
const FAR_CAM: Camera = { ...PHONE_CAM, focalPx: PHONE_CAM.focalPx * 10, distanceCm: PHONE_CAM.distanceCm * 10 };

const dist = (p: ArrayLike<number>, a: number, b: number): number =>
  Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1], p[a * 3 + 2] - p[b * 3 + 2]);
const eyeOpening = (p: ArrayLike<number>): number => dist(p, 159, 145) + dist(p, 386, 374);

/** Simulated blink: upper lids (and upper iris contour) onto the lower lids. */
const closeEyes = (p: Float64Array): void => {
  const pairs = [[159, 145], [160, 144], [158, 153], [161, 163], [157, 154], [386, 374], [385, 380], [387, 373], [388, 390], [384, 381]];
  for (const [up, lo] of pairs) { p[up * 3 + 1] = p[lo * 3 + 1]; p[up * 3 + 2] = p[lo * 3 + 2]; }
};

// Registration is measured against the exact synthetic texture, so delighting is off here.
const run = (scan: ScanResult): Promise<FaceModel> => reconstruct(scan, undefined, { textureSize: S, delight: false });

let arcScan: ScanResult;
let arcModel: FaceModel;
let farModel: FaceModel;

beforeAll(async () => {
  arcScan = makeScan(F478, ARC, 0);
  arcModel = await run(arcScan);
  farModel = await run(makeScan(F478, ARC, 0, FAR_CAM));
}, 120_000);

describe('review: synthetic ground truth is self-consistent with the documented conventions', () => {
  it('yaw > 0 (turned toward own left) puts the nose on the RIGHT of the unmirrored image, pitch > 0 moves it up', () => {
    const f = project(F478, 0, 0, PHONE_CAM), l = project(F478, 25, 0, PHONE_CAM), u = project(F478, 0, 15, PHONE_CAM);
    const eyeMidX = (p: typeof f) => (p.X[33] + p.X[263]) / 2;
    expect(f.X[263]).toBeGreaterThan(f.X[33]); // subject's left eye (canonical +X) on image right
    expect(l.X[1] - eyeMidX(l)).toBeGreaterThan(f.X[1] - eyeMidX(f) + 10);
    expect(u.Y[1]).toBeLessThan(f.Y[1] - 5);
  });
});

describe('review: multi-view arc scan (phone at 35 cm)', () => {
  it('pose signs: fusion yaw/pitch agree with the capture convention for every view', () => {
    const fused = fuseShape(arcScan.views.map((v) => ({ landmarks: v.landmarks, width: v.image.width, height: v.image.height })));
    fused.alignments.forEach((a, k) => {
      const v = arcScan.views[k];
      expect(Math.abs(a.yawDeg - v.yawDeg), `yaw view ${k}`).toBeLessThan(6);
      expect(Math.abs(a.pitchDeg - v.pitchDeg), `pitch view ${k}`).toBeLessThan(4);
      if (Math.abs(v.yawDeg) > 5) expect(Math.sign(a.yawDeg)).toBe(Math.sign(v.yawDeg));
    });
    expect(fused.scaleSource).toBe('iris');
  });

  it('metric scale comes out at DEFAULT_IPD_CM / true IPD (within 3%)', () => {
    const expected = 6.3 / trueIpd(F478); // the true face's iris distance is mapped onto 6.3 cm
    const ratio = dist(arcModel.positions, 33, 263) / dist(FACE, 33, 263);
    expect(Math.abs(ratio / expected - 1)).toBeLessThan(0.03);
  });

  it('fusion maths (near-orthographic camera): fused shape within 0.6 mm mean / 2.5 mm max of the truth', () => {
    const e = similarityError(farModel.positions, FACE);
    expect(e.mean).toBeLessThan(0.06);
    expect(e.max).toBeLessThan(0.25);
  });

  it('texture registration: baked dots land within 0.5 texel (mean) / 1.5 texel (max) of their UV at 512^2', () => {
    const reg = measureRegistration(arcModel.texture, arcModel.coverage, raster.kind);
    expect(reg.dotsMeasured).toBeGreaterThan(100);
    expect(reg.meanErrTexels).toBeLessThan(0.5);
    expect(reg.maxErrTexels).toBeLessThan(1.5);
    expect(reg.meanColourErr).toBeLessThan(3);
  });

  it('no holes: every texel opaque and finite, almost every interior texel observed, filled texels look like skin', () => {
    const t = arcModel.texture.data;
    let interior = 0, unobserved = 0, crazy = 0;
    for (let i = 0; i < S * S; i++) {
      expect(t[i * 4 + 3]).toBe(255);
      if (raster.kind[i] !== 1) continue;
      interior++;
      if (arcModel.coverage[i] === 0) {
        unobserved++;
        // Push-pull fill must stay inside the colour range of the true texture (no black / white holes).
        if (t[i * 4] < 40 || t[i * 4] > 235 || t[i * 4 + 1] < 30 || t[i * 4 + 1] > 200) crazy++;
      }
    }
    expect(unobserved / interior).toBeLessThan(0.005);
    expect(crazy).toBe(0);
  });

  it('no seams between views: the residual (baked - truth) has no step between neighbouring interior texels', () => {
    const t = arcModel.texture.data, cov = arcModel.coverage;
    const sil = silhouetteDistance(S);
    const res = new Float32Array(S * S * 3);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const i = y * S + x;
      const c = groundTruthTexture((x + 0.5) / S, 1 - (y + 0.5) / S);
      for (let k = 0; k < 3; k++) res[i * 3 + k] = t[i * 4 + k] - c[k];
    }
    const steps: number[] = [];
    for (let y = 0; y < S - 1; y++) for (let x = 0; x < S - 1; x++) {
      const i = y * S + x;
      // The outermost silhouette ring is covered by the separate rim test below.
      if (raster.kind[i] !== 1 || cov[i] < 60 || sil[i] < 2) continue;
      for (const j of [i + 1, i + S]) {
        if (raster.kind[j] !== 1 || cov[j] < 60 || sil[j] < 2) continue;
        let m = 0;
        for (let k = 0; k < 3; k++) m = Math.max(m, Math.abs(res[i * 3 + k] - res[j * 3 + k]));
        steps.push(m);
      }
    }
    steps.sort((a, b) => a - b);
    expect(steps.length).toBeGreaterThan(50_000);
    expect(steps[Math.floor(steps.length * 0.999)]).toBeLessThan(8);
  });

  it('background bleed at the UV silhouette stays confined to the outermost texel ring (hidden by the viewer edge fade)', () => {
    // Known, accepted: inside-triangle texels lying ON the mesh outline sample the image right on the face
    // contour, so ~half the bilinear footprint is background/hair (~60% of that ring is > 15 levels too dark
    // at 512^2). FaceViewer fades alpha to 0 at the silhouette and the photo/skin masks feather to 0 there,
    // so it is invisible today. Guard: it must not spread further inward.
    const sil = silhouetteDistance(S);
    let inner = 0, darkInner = 0;
    for (let i = 0; i < S * S; i++) {
      if (raster.kind[i] !== 1 || arcModel.coverage[i] < 60 || sil[i] < 2) continue;
      const x = i % S, y = (i / S) | 0;
      const c = groundTruthTexture((x + 0.5) / S, 1 - (y + 0.5) / S);
      const d = arcModel.texture.data;
      const r = (d[i * 4] + d[i * 4 + 1] + d[i * 4 + 2] - c[0] - c[1] - c[2]) / 3;
      inner++;
      if (r < -15) darkInner++;
    }
    expect(inner).toBeGreaterThan(50_000);
    expect(darkInner / inner).toBeLessThan(0.001);
  });

  it('auto-exposure drift between views (side views up to +25% / -20%) leaves no seams or colour cast', async () => {
    const gains: [number, number, number][] = [[1, 1, 1], [1.25, 1.2, 1.15], [1.2, 1.15, 1.1], [1.1, 1.08, 1.05], [1.05, 1.03, 1], [0.95, 0.97, 1], [0.9, 0.9, 0.92], [0.85, 0.85, 0.88], [0.8, 0.82, 0.85], [1.1, 1.1, 1.1], [0.9, 0.9, 0.9]];
    const m = await run(makeScan(F478, ARC.map((s, k) => ({ ...s, gain: gains[k] })), 0));
    const sil = silhouetteDistance(S);
    const res = (i: number, k: number): number => {
      const x = i % S, y = (i / S) | 0;
      return m.texture.data[i * 4 + k] - groundTruthTexture((x + 0.5) / S, 1 - (y + 0.5) / S)[k];
    };
    const steps: number[] = [];
    for (let i = 0; i < S * (S - 1); i++) {
      if (raster.kind[i] !== 1 || m.coverage[i] < 60 || sil[i] < 2) continue;
      for (const j of [i + 1, i + S]) {
        if (raster.kind[j] !== 1 || m.coverage[j] < 60 || sil[j] < 2) continue;
        let mm = 0;
        for (let k = 0; k < 3; k++) mm = Math.max(mm, Math.abs(res(i, k) - res(j, k)));
        steps.push(mm);
      }
    }
    steps.sort((a, b) => a - b);
    expect(steps[Math.floor(steps.length * 0.999)]).toBeLessThan(8);
    expect(measureRegistration(m.texture, m.coverage, raster.kind).meanColourErr).toBeLessThan(3);
  }, 60_000);
});

describe('review: robustness', () => {
  it('a blinking side view does not close the eyes of the fused face or smear the texture', async () => {
    const specs = ARC.map((s, k) => (k === 3 ? { ...s, shapeEdit: closeEyes } : s));
    const m = await run(makeScan(F478, specs, 0));
    expect(eyeOpening(m.positions)).toBeGreaterThan(0.9 * eyeOpening(arcModel.positions));
    const reg = measureRegistration(m.texture, m.coverage, raster.kind);
    expect(reg.maxErrTexels).toBeLessThan(1.5);
  }, 60_000);

  it('a blinking FRONTAL (reference) view still keeps the eyes open', async () => {
    const specs = ARC.map((s, k) => (k === 0 ? { ...s, shapeEdit: closeEyes } : s));
    const m = await run(makeScan(F478, specs, 0));
    expect(eyeOpening(m.positions)).toBeGreaterThan(0.85 * eyeOpening(arcModel.positions));
  }, 60_000);

  it('one outlier view (landmarks badly mis-tracked: 6 px / 20 px noise) barely changes shape or texture', async () => {
    const specs = ARC.map((s, k) => (k === 6 ? { ...s, noiseXY: 6, noiseZ: 20 } : s));
    const m = await run(makeScan(F478, specs, 0));
    const e0 = similarityError(arcModel.positions, FACE).mean, e1 = similarityError(m.positions, FACE).mean;
    // CORRECTED: the 15% bound was set against a baseline dominated by the (now fixed) 1.67 mm perspective error.
    // With the baseline at ~0.3 mm, allow the same 15% OR 0.1 mm absolute, whichever is larger.
    expect(e1).toBeLessThan(Math.max(e0 * 1.15, e0 + 0.01));
    const reg = measureRegistration(m.texture, m.coverage, raster.kind);
    expect(reg.meanErrTexels).toBeLessThan(0.6);
    expect(reg.maxErrTexels).toBeLessThan(2);
  }, 60_000);

  it('one outlier view whose landmarks lag the image by 10 px (tracker latency) keeps texture registration within ~1 texel', async () => {
    const specs = ARC.map((s, k) => (k === 6 ? { ...s, landmarkEdit: (p: Float64Array) => { for (let i = 0; i < p.length; i += 3) p[i] += 0.8; } } : s));
    const m = await run(makeScan(F478, specs, 0));
    const reg = measureRegistration(m.texture, m.coverage, raster.kind);
    expect(reg.maxErrTexels).toBeLessThan(1.5);
    expect(reg.meanColourErr).toBeLessThan(4);
  }, 60_000);
});

describe('review: single-photo path', () => {
  it('one frontal photo gives a complete, registered, metric model', async () => {
    const scan = makeScan(F478, [{ yaw: 2, pitch: 1 }], 0);
    expect(scan.source).toBe('photo');
    const m = await run(scan);
    expect(m.source).toBe('photo');
    expect(m.stats.viewsUsed).toBe(1);
    for (const v of m.positions) expect(Number.isFinite(v)).toBe(true);
    // Depth comes mostly from the prior: allow a couple of mm, but no gross failure. This synthetic face has a nose 4.5 mm MORE projecting than
    // the generic one and landmarks with correct depth, the opposite of the real tracker (same depth for everyone), so the Thai profile prior (less
    // projecting nose, weight 1) costs about 1.4 mm here (was 1.1 with the generic prior).
    const far = await run(makeScan(F478, [{ yaw: 2, pitch: 1 }], 0, FAR_CAM));
    expect(similarityError(far.positions, FACE).mean).toBeLessThan(0.16);
    expect(far.stats.profilePrior).toBe('thai');
    const reg = measureRegistration(m.texture, m.coverage, raster.kind);
    expect(reg.dotsMeasured).toBeGreaterThan(60);
    expect(reg.maxErrTexels).toBeLessThan(1.5);
    for (let i = 0; i < S * S; i++) expect(m.texture.data[i * 4 + 3]).toBe(255);
  }, 60_000);
});
