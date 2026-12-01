/** Every module that draws text on a canvas waits for the faces it uses (notes 66, 67): a source check, since a canvas never waits by itself. */
import { readFileSync, readdirSync } from 'node:fs';
import { join, relative } from 'node:path';
import { describe, expect, it } from 'vitest';
import { SHARE_REPORT_FONTS } from './studio/report';
import { REPORT_FONTS } from './studio/clinicalReport';

const ROOT = __dirname;
const walk = (d: string): string[] => readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(join(d, e.name)) : [join(d, e.name)]));
const drawers = walk(ROOT).filter((f) => /\.tsx?$/.test(f) && !/\.test\./.test(f) && readFileSync(f, 'utf8').includes('fillText('));

describe('canvas text', () => {
  it('every file that calls fillText also calls ensureCanvasFonts', () => {
    expect(drawers.length).toBeGreaterThanOrEqual(4);
    const bad = drawers.filter((f) => !readFileSync(f, 'utf8').includes('ensureCanvasFonts(')).map((f) => relative(ROOT, f));
    expect(bad).toEqual([]);
  });
  it('the share report asks for the weights its body() uses (400 and 500) and Mitr 600', () => {
    expect(SHARE_REPORT_FONTS.some((f) => f.startsWith('500 ') && f.includes('Noto Sans Thai'))).toBe(true);
    expect(SHARE_REPORT_FONTS.some((f) => f.startsWith('400 ') && f.includes('Noto Sans Thai'))).toBe(true);
    expect(SHARE_REPORT_FONTS.some((f) => f.startsWith('600 ') && f.includes('Mitr'))).toBe(true);
    expect(REPORT_FONTS.length).toBeGreaterThanOrEqual(3);
  });
});
