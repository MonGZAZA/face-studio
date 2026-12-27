/** Stylesheet guards (docs/RESEARCH_NOTES.md, note 70): a visible keyboard focus ring, reduced-motion respected, no stray !important. */
import { readFileSync, readdirSync } from 'node:fs';
import { join, relative, sep } from 'node:path';
import { describe, expect, it } from 'vitest';

const ROOT = __dirname;
const walk = (d: string): string[] => readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(join(d, e.name)) : [join(d, e.name)]));
const sheets = walk(ROOT).filter((f) => f.endsWith('.css'));
const read = (f: string) => readFileSync(f, 'utf8');
const rel = (f: string) => relative(ROOT, f).split(sep).join('/');
const main = read(join(ROOT, 'styles.css'));

describe('stylesheets', () => {
  it('has a global :focus-visible ring and a reduced-motion override that covers every element', () => {
    expect(main).toContain(':focus-visible { outline:');
    const at = main.indexOf('@media (prefers-reduced-motion: reduce) {');
    expect(at).toBeGreaterThan(0);
    const block = main.slice(at, at + 400);
    expect(block).toContain('*, *::before, *::after');
    expect(block).toContain('animation-duration: 0.01ms');
    expect(block).toContain('transition-duration: 0.01ms');
  });
  it('removes outlines only through the global :focus rule (which :focus-visible then restores)', () => {
    const bad: string[] = [];
    for (const f of sheets) read(f).split(String.fromCharCode(10)).forEach((l, i) => {
      const t = l.replace(' ', '');
      if ((t.includes('outline:none') || t.includes('outline:0')) && !l.trim().startsWith(':focus {')) bad.push(`${rel(f)}:${i + 1}`);
    });
    expect(bad).toEqual([]);
  });
  it('uses !important only inside reduced-motion overrides', () => {
    const bad: string[] = [];
    for (const f of sheets) {
      const lines = read(f).split(String.fromCharCode(10));
      lines.forEach((l, i) => {
        if (!l.includes('!important')) return;
        const before = lines.slice(Math.max(0, i - 8), i + 1).join(' ');
        if (!before.includes('prefers-reduced-motion')) bad.push(`${rel(f)}:${i + 1}`);
      });
    }
    expect(bad).toEqual([]);
  });
  it('declares the light daylight colour scheme so native controls (select, scrollbars) match', () => {
    expect(main).toContain('color-scheme: light;');
  });
  it('has a forced-colors (high contrast) block that gives the custom controls borders and keeps the slider and meter marks visible', () => {
    const at = main.indexOf('@media (forced-colors: active) {');
    expect(at).toBeGreaterThan(0);
    const block = main.slice(at);
    for (const cls of ['.tab', '.pill-btn', '.icon-btn', '.slider-thumb', '.slider-fill', '.meter-fg', '.switch-knob', '.segmented-opt']) expect(block, cls).toContain(cls);
    expect(block).toContain('forced-color-adjust: none');
    expect(block).toContain('Highlight');
  });
});
