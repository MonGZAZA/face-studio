import { describe, expect, it } from 'vitest';
import {
  balanceScalePercent,
  caliperForTab,
  cameraForTab,
  extractPortraitMetrics,
  MEASUREMENT_PINS,
} from '../app/measurements';
import { MESH_VERTEX_COUNT, type FaceModel } from '../core/types';

function makeDummyModel(withClinical = true): FaceModel {
  const positions = new Float32Array(MESH_VERTEX_COUNT * 3);
  // Alar points (129, 358): 3.4 cm apart -> 34 mm
  positions[129 * 3] = -1.7;
  positions[358 * 3] = 1.7;
  // Inner eyes (133, 362): 3.2 cm apart -> 32 mm
  positions[133 * 3] = -1.6;
  positions[362 * 3] = 1.6;
  // Nasal bridge (168 -> 4): 4.5 cm -> 45 mm
  positions[168 * 3 + 1] = 3.0;
  positions[4 * 3 + 1] = -1.5;
  // Tip projection (4 -> 2): 2.1 cm -> 21 mm
  positions[4 * 3 + 2] = 2.1;
  positions[2 * 3 + 2] = 0.0;

  return {
    positions,
    uvs: new Float32Array(MESH_VERTEX_COUNT * 2),
    triangles: new Uint16Array([0, 1, 2]),
    texture: { width: 2, height: 2, data: new Uint8ClampedArray(16) },
    coverage: new Uint8Array(4),
    source: 'scan',
    stats: {
      viewsUsed: 5,
      yawRangeDeg: [-35, 35],
      meanResidualCm: 0.1,
      reliability: 'high',
      ...(withClinical
        ? {
            clinicalMetrics: {
              alarWidthMm: 34.2,
              icdMm: 31.8,
              alarIcdRatio: 1.075,
              baryRatio: 1.06,
              pnCurvedRatio: 1.22,
              nasalLengthMm: 45.4,
              tipProjectionMm: 21.3,
              conformalQ90Mm: 6.8,
              cleanViewsUsed: 5,
              usedRgbDistiller: false,
              alphaNull: 0.99,
              latencyMs: 36.4,
            },
          }
        : {}),
    },
  };
}

describe('Gallery Portrait measurements helper (`src/app/measurements.ts`)', () => {
  it('defines 3 interactive on-model pins with valid vertex indices and zero ML jargon', () => {
    expect(MEASUREMENT_PINS).toHaveLength(3);
    for (const p of MEASUREMENT_PINS) {
      expect(p.vertexIndex).toBeGreaterThanOrEqual(0);
      expect(p.vertexIndex).toBeLessThan(MESH_VERTEX_COUNT);
      expect(p.labelEn).not.toMatch(/CGF-Net|baryRef|PN-Curved|LTS|PI90/i);
    }
  });

  it('uses CGF-Net clinicalMetrics when available and falls back to exact 3D mesh distances', () => {
    const neural = extractPortraitMetrics(makeDummyModel(true));
    expect(neural.fromNeuralEngine).toBe(true);
    expect(neural.balanceRatio).toBeCloseTo(1.06, 2);
    expect(neural.noseWidthMm).toBeCloseTo(34.2, 1);
    expect(neural.rangeMm).toBeCloseTo(6.8, 1);

    const meshOnly = extractPortraitMetrics(makeDummyModel(false));
    expect(meshOnly.fromNeuralEngine).toBe(false);
    expect(meshOnly.noseWidthMm).toBeCloseTo(34.0, 1);
    expect(meshOnly.innerEyeMm).toBeCloseTo(32.0, 1);
    expect(meshOnly.bridgeLengthMm).toBeCloseTo(Math.hypot(4.5, 2.1) * 10, 1);
    expect(meshOnly.tipProjectionMm).toBeCloseTo(Math.hypot(1.5, 2.1) * 10, 1);
  });

  it('returns correct camera presets, calipers, and clamped scale percentages', () => {
    const m = extractPortraitMetrics(makeDummyModel(true));
    expect(cameraForTab('profile')).toBe('profile');
    expect(cameraForTab('width')).toBe('front');
    expect(caliperForTab('balance', m)?.secondary).toBeDefined();
    expect(caliperForTab('quality', m)).toBeNull();
    expect(balanceScalePercent(0.5)).toBe(4);
    expect(balanceScalePercent(2.0)).toBe(96);
    expect(balanceScalePercent(1.05)).toBeCloseTo(50, 0);
  });
});
