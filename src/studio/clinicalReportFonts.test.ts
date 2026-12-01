/** The report is drawn on a canvas, which neither triggers nor awaits a font load: every face it draws with must be requested first (note 66). */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { REPORT_FONTS } from './clinicalReport';

const src = readFileSync(join(__dirname, 'clinicalReport.ts'), 'utf8');

describe('clinical report fonts', () => {
  it('requests Mitr 600 and Noto Sans Thai 400 and 600', () => {
    for (const want of ['600 38px Mitr', '400 20px "Noto Sans Thai"', '600 16px "Noto Sans Thai"']) expect(REPORT_FONTS).toContain(want);
  });
  it('every weight the body() / head() helpers are called with has a matching face in the list', () => {
    const bodyWeights = new Set<number>([400]);
    for (const m of src.matchAll(/body\(\d+,\s*(\d+)\)/g)) bodyWeights.add(Number(m[1]));
    for (const w of bodyWeights) expect(REPORT_FONTS.some((f) => f.startsWith(`${w} `) && f.includes('Noto Sans Thai')), `Noto Sans Thai ${w}`).toBe(true);
    expect(src).toContain("600 ${s}px Mitr"); // head() is Mitr 600
    expect(REPORT_FONTS.some((f) => f.startsWith('600 ') && f.includes('Mitr'))).toBe(true);
  });
  it('awaits the loads before drawing', () => {
    const load = src.indexOf('ensureCanvasFonts(REPORT_FONTS)'), draw = src.indexOf('fillText(');
    expect(load).toBeGreaterThan(0); expect(load).toBeLessThan(draw);
  });
});
