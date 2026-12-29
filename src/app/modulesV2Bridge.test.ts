import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { AutoCaptureGate, sampleCaptureFrame } from '../modules_v2/autoCapture';
import {
  compareScansUpperCranium,
  exportWatertightGlbBytes,
  exportWatertightObjText,
} from './modulesV2Bridge';

describe('modulesV2Bridge', () => {
  it('exports valid watertight GLB bytes within 50 ms', () => {
    const { buffer, elapsedMs } = exportWatertightGlbBytes(CANONICAL_POSITIONS, CANONICAL_TRIANGLES);
    expect(buffer.byteLength).toBeGreaterThan(1000);
    expect(elapsedMs).toBeLessThan(50);
    const view = new DataView(buffer);
    // glTF binary magic header "glTF" (0x46546C67 little-endian)
    expect(view.getUint32(0, true)).toBe(0x46546c67);
    expect(view.getUint32(4, true)).toBe(2);
    expect(view.getUint32(8, true)).toBe(buffer.byteLength);
  });

  it('exports valid watertight OBJ text within 50 ms', () => {
    const { text, elapsedMs } = exportWatertightObjText(CANONICAL_POSITIONS, CANONICAL_TRIANGLES);
    expect(text.length).toBeGreaterThan(1000);
    expect(elapsedMs).toBeLessThan(50);
    expect(text).toContain('\nv ');
    expect(text).toContain('\nf ');
  });

  it('recovers exact 0.000 mm self-comparison and +2.0 mm nasal tip shift via upper-cranium ICP', () => {
    const self = compareScansUpperCranium(
      CANONICAL_POSITIONS,
      CANONICAL_POSITIONS,
      CANONICAL_TRIANGLES,
    );
    expect(self.rmsMm).toBeCloseTo(0, 3);
    expect(self.meanAbsMm).toBeCloseTo(0, 3);
    expect(self.tipDeltaMm).toBeCloseTo(0, 2);

    const shifted = new Float32Array(CANONICAL_POSITIONS);
    // Canonical positions are in cm, so +0.2 cm = +2.0 mm on nose tip (landmark 1) along +Z.
    shifted[1 * 3 + 2] += 0.2;
    const diff = compareScansUpperCranium(CANONICAL_POSITIONS, shifted, CANONICAL_TRIANGLES);
    expect(diff.rmsMm).toBeLessThan(0.05);
    expect(diff.tipDeltaMm).toBeGreaterThan(1.5);
    expect(diff.tipDeltaMm).toBeLessThan(2.5);
  });

  it('smoke-tests AutoCaptureGate + sampleCaptureFrame end-to-end', () => {
    const lm = new Float32Array(468 * 3);
    for (let i = 0; i < 468; i++) {
      lm[i * 3] = 0.5 + CANONICAL_POSITIONS[i * 3] * 0.025;
      lm[i * 3 + 1] = 0.5 - CANONICAL_POSITIONS[i * 3 + 1] * 0.025;
      lm[i * 3 + 2] = -CANONICAL_POSITIONS[i * 3 + 2] * 0.025;
    }
    const sample = sampleCaptureFrame({
      timeMs: 100,
      width: 640,
      height: 480,
      landmarks: lm,
    });
    expect(Number.isFinite(sample.yaw)).toBe(true);
    expect(Number.isFinite(sample.pitch)).toBe(true);
    expect(Number.isFinite(sample.faceWidthPx)).toBe(true);

    const gate = new AutoCaptureGate({
      stableMs: 60,
      minSharpness: 0.2,
      minExposureScore: 0.0,
      minFaceWidthPx: 40,
      minEyeOpen: 0.2,
      maxMouthOpen: 0.8,
      maxSmile: 0.8,
    });
    let fired = null;
    for (let t = 0; t <= 240; t += 30) {
      const evt = gate.update({
        timeMs: t,
        yaw: 0,
        pitch: 0,
        roll: 0,
        sharpness: 0.8,
        exposureScore: 0.8,
        faceWidthPx: 200,
        leftEyeOpen: 0.9,
        rightEyeOpen: 0.9,
        mouthOpen: 0.05,
        smiling: 0.05,
      });
      if (evt) {
        fired = evt;
        break;
      }
    }
    expect(fired).not.toBeNull();
    expect(fired?.target).toBe('front');
  });
});
