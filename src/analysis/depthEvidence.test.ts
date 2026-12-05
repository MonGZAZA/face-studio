import { describe, expect, it } from 'vitest';
import { depthEvidence, depthEvidenceText } from './depthEvidence';

const m = (source: 'scan' | 'photo' | 'sample', viewsUsed: number, yaw: [number, number], profileFit?: { views: number; maxCorrectionMm: number }) =>
  ({ source, stats: { viewsUsed, yawRangeDeg: yaw, meanResidualCm: 0.1, profileFit } });

describe('depthEvidence', () => {
  it('a photo or a front-only scan has only the average-face prior for depth', () => {
    expect(depthEvidence(m('photo', 1, [0, 0]))).toBe('prior');
    expect(depthEvidence(m('scan', 8, [-8, 10]))).toBe('prior');
  });
  it('a turned scan is partial until the side outline has checked it', () => {
    expect(depthEvidence(m('scan', 9, [-40, 40]))).toBe('partial');
    expect(depthEvidence(m('scan', 9, [-55, 55]))).toBe('partial');
    expect(depthEvidence(m('scan', 9, [-55, 55], { views: 3, maxCorrectionMm: 1 }))).toBe('good');
  });
  it('has wording in both languages, and none for the sample face', () => {
    for (const e of ['prior', 'partial', 'good'] as const) {
      expect(depthEvidenceText(e, false)).toMatch(/[A-Za-z]/);
      expect(depthEvidenceText(e, true)).toMatch(/[ก-๙]/);
    }
    expect(depthEvidenceText('sample', false)).toBeNull();
    // The width caution rides on every non-sample variant (the tracker pulls widths toward an average face).
    for (const e of ['prior', 'partial', 'good'] as const) expect(depthEvidenceText(e, false)).toMatch(/Width proportions/);
  });
});
