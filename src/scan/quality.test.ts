import { describe, expect, it } from 'vitest';
import { blurChannel, createImage, type RGBAImage } from '../core/image';
import {
  cropResize, ellipseMask, eyeAspectRatio, eyeOpenness, faceRect, faceSizeRatio, landmarkMotion,
  laplacianVariance, luma, measureFace, mouthOpenRatio,
} from './quality';
import { closeEyes, DEFAULT_CAMERA, openMouth, synthesizeDetection } from './synthetic';

const { width: W, height: H } = DEFAULT_CAMERA;
const front = { yawDeg: 0, pitchDeg: 0, rollDeg: 0 };

function grayImage(w: number, h: number, f: (x: number, y: number) => number): RGBAImage {
  const img = createImage(w, h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = f(x, y), i = (y * w + x) * 4;
    img.data[i] = img.data[i + 1] = img.data[i + 2] = v; img.data[i + 3] = 255;
  }
  return img;
}

describe('sharpness / brightness', () => {
  it('variance of Laplacian drops sharply when the image is blurred', () => {
    const w = 96, h = 96;
    const sharp = grayImage(w, h, (x, y) => ((x >> 2) + (y >> 2)) % 2 ? 200 : 60);
    const g = luma(sharp);
    const blurred = blurChannel(g, w, h, 2);
    const vs = laplacianVariance(g, w, h), vb = laplacianVariance(blurred, w, h);
    expect(vs).toBeGreaterThan(vb * 5);
    expect(laplacianVariance(new Float32Array(w * h).fill(90), w, h)).toBe(0);
  });

  it('measureFace reports mean luma over the inner ellipse and zero sharpness for flat skin', () => {
    const flat = measureFace(createImage(64, 80, [100, 100, 100, 255]));
    expect(flat.brightness).toBeCloseTo(100, 3);
    expect(flat.sharpness).toBe(0);
    // Bright corners (background) are outside the ellipse and must not count.
    const img = grayImage(64, 64, (x, y) => (Math.hypot(x - 31.5, y - 31.5) > 31 ? 255 : 80));
    expect(measureFace(img).brightness).toBeCloseTo(80, 0);
  });

  it('ellipse mask covers roughly pi/4 * scale^2 of the box', () => {
    const m = ellipseMask(100, 120, 0.9);
    const frac = m.reduce((s, v) => s + v, 0) / m.length;
    expect(frac).toBeGreaterThan(0.6);
    expect(frac).toBeLessThan(0.66);
  });

  it('cropResize box-averages and never upscales', () => {
    const img = grayImage(8, 8, (x) => (x % 2 ? 200 : 0));
    const out = cropResize(img, { x: 0, y: 0, w: 8, h: 8 }, 4);
    expect(out.width).toBe(4);
    for (let i = 0; i < 16; i++) expect(out.data[i * 4]).toBe(100);
    const same = cropResize(img, { x: 2, y: 2, w: 4, h: 4 }, 64);
    expect([same.width, same.height]).toEqual([4, 4]);
    expect(same.data[0]).toBe(0);
    expect(same.data[4]).toBe(200);
  });
});

describe('landmark measures', () => {
  it('eye aspect ratio separates open from closed eyes, at any yaw', () => {
    for (const yawDeg of [0, 30, -35]) {
      const open = synthesizeDetection({ ...front, yawDeg }).landmarks;
      const shut = synthesizeDetection({ ...front, yawDeg }, DEFAULT_CAMERA, closeEyes).landmarks;
      expect(eyeOpenness(open, W, H, yawDeg)).toBeGreaterThan(0.2);
      expect(eyeOpenness(shut, W, H, yawDeg)).toBeLessThan(0.05);
    }
    const lm = synthesizeDetection(front).landmarks;
    expect(eyeAspectRatio(lm, W, H, 'left')).toBeCloseTo(eyeAspectRatio(lm, W, H, 'right'), 2);
  });

  it('mouth ratio flags an open mouth', () => {
    expect(mouthOpenRatio(synthesizeDetection(front).landmarks, W, H)).toBeLessThan(0.2);
    expect(mouthOpenRatio(synthesizeDetection(front, DEFAULT_CAMERA, (p) => openMouth(p)).landmarks, W, H)).toBeGreaterThan(0.35);
  });

  it('face size shrinks with distance and faceRect stays in the frame', () => {
    const near = synthesizeDetection(front, { ...DEFAULT_CAMERA, distanceCm: 25 }).landmarks;
    const far = synthesizeDetection(front, { ...DEFAULT_CAMERA, distanceCm: 60 }).landmarks;
    expect(faceSizeRatio(near, W, H)).toBeGreaterThan(faceSizeRatio(far, W, H) * 2);
    const r = faceRect(near, W, H, 2);
    expect(r.x).toBeGreaterThanOrEqual(0);
    expect(r.x + r.w).toBeLessThanOrEqual(W);
  });

  it('landmark motion is zero when still and scales with turn speed', () => {
    const a = synthesizeDetection({ ...front, yawDeg: 10 }).landmarks;
    expect(landmarkMotion(a, a, 60, W, H)).toBe(0);
    const at = (deg: number) => synthesizeDetection({ ...front, yawDeg: 10 + deg }).landmarks;
    const slow = landmarkMotion(a, at(30 * 0.06), 60, W, H);   // 30 deg/s
    const fast = landmarkMotion(a, at(120 * 0.06), 60, W, H);  // 120 deg/s
    expect(slow).toBeGreaterThan(0.08);
    expect(slow).toBeLessThan(0.25);
    expect(fast / slow).toBeGreaterThan(3.5);
  });

  it('tracker jitter on a still head does not read as motion (the scan used to stall on noisy tracking)', () => {
    const a = synthesizeDetection({ ...front, yawDeg: 10 }).landmarks;
    let s = 7;
    const g = () => { s = (s * 16807) % 2147483647; const u1 = s / 2147483647; s = (s * 16807) % 2147483647; return Math.sqrt(-2 * Math.log(Math.max(1e-9, u1))) * Math.cos(2 * Math.PI * (s / 2147483647)); };
    const noisy = (lm: ArrayLike<number>, px: number) => Float32Array.from(lm, (v, i) => v + (i % 3 === 2 ? 0 : (g() * px) / (i % 3 === 0 ? W : H)));
    // 3 px of independent landmark noise per frame, 55 ms apart: the per-point RMS read ~0.36 face-heights/s (above the 0.32 limit).
    const still = landmarkMotion(noisy(a, 3), noisy(a, 3), 55, W, H);
    expect(still).toBeLessThan(0.12);
    // A real 30 deg/s turn under the same noise still reads as motion, well above the still head.
    const turned = synthesizeDetection({ ...front, yawDeg: 10 + 30 * 0.055 }).landmarks;
    expect(landmarkMotion(noisy(a, 3), noisy(turned, 3), 55, W, H)).toBeGreaterThan(still * 1.5);
  });
});
