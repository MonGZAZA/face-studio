/**
 * Downtime figures shown next to a plan (note 97): at least the typical return-to-work time of the medical references. Chin augmentation was
 * 4 days; MedlinePlus says 7-10 days, the Aesthetic Society about a week.
 */
import { describe, expect, it } from 'vitest';
import { PROCEDURES } from './procedures';

describe('procedure downtime', () => {
  it('chin augmentation is not shown shorter than a week', () => { expect(PROCEDURES['chin-implant'].downtimeDays).toBeGreaterThanOrEqual(7); });
  it('every figure is a plausible number of days', () => {
    for (const p of Object.values(PROCEDURES)) { expect(Number.isInteger(p.downtimeDays), p.id).toBe(true); expect(p.downtimeDays, p.id).toBeGreaterThanOrEqual(0); expect(p.downtimeDays, p.id).toBeLessThanOrEqual(30); }
  });
});
