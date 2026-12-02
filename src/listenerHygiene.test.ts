/**
 * Source hygiene for things that leak or throw quietly (docs/RESEARCH_NOTES.md, note 68):
 *  - a file that adds event listeners removes as many (module-level singletons are listed by name),
 *  - setInterval needs a clearInterval, requestAnimationFrame a cancelAnimationFrame,
 *  - every localStorage / sessionStorage access and every JSON.parse sits in a try block (private windows and blocked storage throw; stored data can be malformed),
 *  - no type escapes (as any / ts-ignore / ts-expect-error) in the app code.
 */
import { readFileSync, readdirSync } from 'node:fs';
import { join, relative, sep } from 'node:path';
import { describe, expect, it } from 'vitest';

const ROOT = __dirname;
const walk = (d: string): string[] => readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(join(d, e.name)) : [join(d, e.name)]));
const files = walk(ROOT).filter((f) => /\.tsx?$/.test(f) && !/\.test\./.test(f));
const count = (t: string, s: string) => t.split(s).length - 1;
const rel = (f: string) => relative(ROOT, f).split(sep).join('/');

/** Listeners that live as long as the page on purpose, or die with the object they are on. */
const LISTENER_SINGLETONS = new Set([
  'main.tsx',          // boot: service worker registration on load
  'chunkReload.ts',    // one page-lifetime hook: reload once when a release removed a lazy file (note 99)
  'live/occlusion.ts', // one visibilitychange hook for the shared segmenter (note 44)
  'ui/Slider.tsx',     // one capture-phase scroll listener shared by every slider
  'live/LiveMirror.tsx', // 'ended' on the camera tracks: the tracks are stopped and dropped with the session
]);

describe('listeners and timers', () => {
  it('every addEventListener has a removeEventListener in its file (except the listed singletons)', () => {
    const bad = files.filter((f) => !LISTENER_SINGLETONS.has(rel(f))).filter((f) => { const t = readFileSync(f, 'utf8'); return count(t, 'addEventListener(') > count(t, 'removeEventListener('); }).map(rel);
    expect(bad).toEqual([]);
  });
  it('the singleton list has no stale entries', () => {
    for (const name of LISTENER_SINGLETONS) expect(files.map(rel)).toContain(name);
  });
  it('setInterval is cleared and requestAnimationFrame is cancelled somewhere in the same file', () => {
    const bad: string[] = [];
    for (const f of files) {
      const t = readFileSync(f, 'utf8');
      if (t.split('setInterval(').slice(1).some((rest) => !rest.startsWith('ms:')) && !t.includes('clearInterval(')) bad.push(`${rel(f)}: setInterval`); // `setInterval(ms: number)` is a declaration, not a call
      if (t.includes('requestAnimationFrame(') && !t.includes('cancelAnimationFrame(') && !['App.tsx'].includes(rel(f))) bad.push(`${rel(f)}: requestAnimationFrame`);
    }
    expect(bad).toEqual([]);
  });
  it('every localStorage / sessionStorage access is inside a try (blocked storage throws)', () => {
    const bad: string[] = [];
    for (const f of files) {
      const lines = readFileSync(f, 'utf8').split('\n');
      lines.forEach((l, i) => {
        if (!/(localStorage|sessionStorage)\.(getItem|setItem|removeItem)\(/.test(l)) return;
        const near = lines.slice(Math.max(0, i - 4), i + 1).join('\n');
        if (!/\btry\b/.test(near)) bad.push(`${rel(f)}:${i + 1}`);
      });
    }
    expect(bad).toEqual([]);
  });
  it('every JSON.parse sits inside a try (stored or received data can be malformed)', () => {
    const bad: string[] = [];
    for (const f of files) {
      const lines = readFileSync(f, 'utf8').split('\n');
      lines.forEach((l, i) => {
        if (!l.includes('JSON.parse(')) return;
        if (!lines.slice(Math.max(0, i - 4), i + 1).join(' ').split(/[^a-z]/i).includes('try')) bad.push(rel(f) + ':' + (i + 1));
      });
    }
    expect(bad).toEqual([]);
  });
  it('the app code has no type escapes (as any, ts-ignore, ts-expect-error, : any)', () => {
    const marks = ['as any', '@ts-ignore', '@ts-expect-error', ': any'];
    const bad = files.filter((f) => { const s = readFileSync(f, 'utf8'); return marks.some((m) => s.includes(m)); }).map(rel);
    expect(bad).toEqual([]);
  });
});
