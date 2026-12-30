import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  GLR_EXPANSION_FACTOR,
  GLR_OUTER_FACE_LANDMARKS,
  GLR_ROI_SIZE,
  checkGlrBorderMargin,
  computeGlrRoiTransform,
  cropGlrRoiRgbaToRgbUint8,
  unmapGlrOutputs,
} from './glrLiteRtBrowser';

interface FixtureSample {
  subject: string;
  view: number;
  mp_xy_px: number[];
  expected_origin: [number, number];
  expected_step: number;
  xy_roi: number[];
  var_roi: number[];
  expected_xy_px: number[];
  expected_var_px2: number[];
}

interface ParityFixture {
  roi_size: number;
  expansion_factor: number;
  count_outer_face: number;
  samples: FixtureSample[];
}

const FIXTURE_PATH = resolve(
  dirname(fileURLToPath(import.meta.url)),
  '../../artifacts/agent1_landmarker_showdown/glr_browser_parity_fixture.json',
);

describe('glrLiteRtBrowser ROI & unmapping parity', () => {
  it('matches Python ai-edge-litert ROI transform and inverse mapping within 1e-4 px across 5 samples', () => {
    const fixture = JSON.parse(readFileSync(FIXTURE_PATH, 'utf-8')) as ParityFixture;
    expect(fixture.roi_size).toBe(GLR_ROI_SIZE);
    expect(fixture.expansion_factor).toBe(GLR_EXPANSION_FACTOR);
    expect(fixture.count_outer_face).toBe(GLR_OUTER_FACE_LANDMARKS);
    expect(fixture.samples.length).toBe(5);

    let maxOriginErr = 0;
    let maxStepErr = 0;
    let maxXyErr = 0;
    let maxVarRelErr = 0;

    for (const s of fixture.samples) {
      const roi = computeGlrRoiTransform(s.mp_xy_px, GLR_ROI_SIZE, GLR_EXPANSION_FACTOR);
      maxOriginErr = Math.max(
        maxOriginErr,
        Math.abs(roi.originX - s.expected_origin[0]),
        Math.abs(roi.originY - s.expected_origin[1]),
      );
      maxStepErr = Math.max(maxStepErr, Math.abs(roi.step - s.expected_step));

      const unmapped = unmapGlrOutputs(s.xy_roi, s.var_roi, roi);
      expect(unmapped.count).toBe(GLR_OUTER_FACE_LANDMARKS);
      for (let i = 0; i < s.expected_xy_px.length; i++) {
        maxXyErr = Math.max(maxXyErr, Math.abs(unmapped.xy[i]! - s.expected_xy_px[i]!));
      }
      for (let i = 0; i < s.expected_var_px2.length; i++) {
        const expV = s.expected_var_px2[i]!;
        const rel = Math.abs(unmapped.variances[i]! - expV) / Math.max(Math.abs(expV), 1e-12);
        maxVarRelErr = Math.max(maxVarRelErr, rel);
      }
    }

    expect(maxOriginErr).toBeLessThan(1e-9);
    expect(maxStepErr).toBeLessThan(1e-9);
    expect(maxXyErr).toBeLessThan(1e-4);
    expect(maxVarRelErr).toBeLessThan(1e-9);
  });

  it('crops RGBA with constant zero padding outside image bounds and preserves RGB channels', () => {
    const w = 16;
    const h = 16;
    const rgba = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      rgba[i * 4] = 120;
      rgba[i * 4 + 1] = 180;
      rgba[i * 4 + 2] = 240;
      rgba[i * 4 + 3] = 255;
    }
    const roi = {
      originX: -4,
      originY: -4,
      side: 16,
      step: 1,
      roiSize: 16,
      expansionFactor: 0.2,
    };
    const crop = cropGlrRoiRgbaToRgbUint8(rgba, w, h, roi);
    expect(crop.length).toBe(16 * 16 * 3);
    // Top-left pixel (-4, -4) is out of bounds -> constant zero padding
    expect(crop[0]).toBe(0);
    expect(crop[1]).toBe(0);
    expect(crop[2]).toBe(0);
    // Pixel (8, 8) maps to source (4, 4) -> exact RGB (120, 180, 240)
    const idx = (8 * 16 + 8) * 3;
    expect(crop[idx]).toBe(120);
    expect(crop[idx + 1]).toBe(180);
    expect(crop[idx + 2]).toBe(240);
  });

  it('filters non-tongue landmarks via keepMask', () => {
    const roi = { originX: 10, originY: 20, side: 448, step: 1, roiSize: 448, expansionFactor: 0.2 };
    const out = unmapGlrOutputs([1, 2, 3, 4, 5, 6], [10, 20, 30], roi, [true, false, true]);
    expect(out.count).toBe(2);
    expect(Array.from(out.xy)).toEqual([11, 22, 15, 26]);
    expect(Array.from(out.variances)).toEqual([10, 30]);
  });

  it('preserves unpremultiplied RGB values when alpha < 255 (Failure-Mode B)', () => {
    const w = 4;
    const h = 4;
    const rgba = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      rgba[i * 4] = 200;
      rgba[i * 4 + 1] = 100;
      rgba[i * 4 + 2] = 50;
      rgba[i * 4 + 3] = 64; // low alpha must NOT darken RGB channels
    }
    const roi = { originX: 0, originY: 0, side: 4, step: 1, roiSize: 4, expansionFactor: 0.2 };
    const crop = cropGlrRoiRgbaToRgbUint8(rgba, w, h, roi);
    expect(crop[0]).toBe(200);
    expect(crop[1]).toBe(100);
    expect(crop[2]).toBe(50);
  });

  it('blocks auto-snap when chin or forehead is within 3% of image border (Failure-Mode C)', () => {
    const safePts = [100, 100, 300, 300];
    expect(checkGlrBorderMargin(safePts, 640, 480, 0.03).safe).toBe(true);

    const chinClipped = [100, 100, 300, 472]; // 8/480 = 1.67% < 3%
    const rChin = checkGlrBorderMargin(chinClipped, 640, 480, 0.03);
    expect(rChin.safe).toBe(false);
    expect(rChin.clippedSides).toContain('bottom');

    const foreheadClipped = [100, 5, 300, 300]; // 5/480 = 1.04% < 3%
    const rHead = checkGlrBorderMargin(foreheadClipped, 640, 480, 0.03);
    expect(rHead.safe).toBe(false);
    expect(rHead.clippedSides).toContain('top');
  });
});
