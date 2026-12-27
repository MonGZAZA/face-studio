import { describe, expect, it } from 'vitest';
import {
  buildClaritySummary,
  buildPlainMeasurements,
  CLINICAL_MEASUREMENT_DEFS,
} from './AnalysisPanel';
import { MESH_VERTEX_COUNT } from '../core/types';

const BANNED_JARGON = /CGF-Net|baryRef|PN-Curved|LTS|alpha_null|conformal|Procrustes|PI90/i;

describe('AnalysisPanel plain-language helpers', () => {
  it('defines 5 measurements with valid 468-vertex indices and zero ML jargon', () => {
    expect(CLINICAL_MEASUREMENT_DEFS).toHaveLength(5);
    for (const d of CLINICAL_MEASUREMENT_DEFS) {
      expect(d.nameEn).not.toMatch(BANNED_JARGON);
      expect(d.descEn).not.toMatch(BANNED_JARGON);
      expect(d.nameTh).not.toMatch(BANNED_JARGON);
      expect(d.descTh).not.toMatch(BANNED_JARGON);
      expect(d.vertices.length).toBeGreaterThanOrEqual(2);
      for (const v of d.vertices) {
        expect(v).toBeGreaterThanOrEqual(0);
        expect(v).toBeLessThan(MESH_VERTEX_COUNT);
      }
    }
  });

  it('formats plain-language measurement values and precision ranges cleanly', () => {
    const rows = buildPlainMeasurements({
      alarWidthMm: 34.26,
      icdMm: 31.81,
      alarIcdRatio: 1.077,
      baryRatio: 1.062,
      pnCurvedRatio: 1.24,
      nasalLengthMm: 45.4,
      tipProjectionMm: 21.3,
      conformalQ90Mm: 6.78,
      cleanViewsUsed: 5,
      usedRgbDistiller: true,
      alphaNull: 0.99,
      latencyMs: 38.2,
    });
    expect(rows.find((r) => r.id === 'balance')?.value).toBe('1.06');
    expect(rows.find((r) => r.id === 'baseWidth')?.value).toBe('34.3 mm');
    expect(rows.find((r) => r.id === 'baseWidth')?.precision).toBe('± 6.8 mm');
    expect(rows.find((r) => r.id === 'eyeSpacing')?.value).toBe('31.8 mm');
    expect(rows.find((r) => r.id === 'bridgeLength')?.value).toBe('45.4 mm');
    expect(rows.find((r) => r.id === 'tipProjection')?.value).toBe('21.3 mm');
  });

  it('builds calm plain-English clarity banners for high, moderate, and caution scans', () => {
    const baseStats = {
      viewsUsed: 5,
      yawRangeDeg: [-35, 35] as [number, number],
      meanResidualCm: 0.12,
      clinicalMetrics: {
        alarWidthMm: 34, icdMm: 32, alarIcdRatio: 1.06, pnCurvedRatio: 1.2,
        nasalLengthMm: 45, tipProjectionMm: 21, conformalQ90Mm: 6.8,
        cleanViewsUsed: 5, usedRgbDistiller: false, alphaNull: 1, latencyMs: 30,
      },
    };
    const hi = buildClaritySummary({ ...baseStats, reliability: 'high' }, false);
    expect(hi?.level).toBe('high');
    expect(hi?.title).toContain('High');
    expect(hi?.title).not.toMatch(BANNED_JARGON);

    const mod = buildClaritySummary({ ...baseStats, reliability: 'moderate' }, false);
    expect(mod?.level).toBe('moderate');
    expect(mod?.title).toContain('Moderate');

    const low = buildClaritySummary({ ...baseStats, reliability: 'caution' }, false);
    expect(low?.level).toBe('caution');
    expect(low?.sub).toContain('Retake');

    expect(buildClaritySummary({ viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 }, false)).toBeNull();
  });
});
