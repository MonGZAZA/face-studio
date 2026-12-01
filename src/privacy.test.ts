/**
 * What may leave the device (docs/RESEARCH_NOTES.md, note 59): analytics carry only coarse properties, the dev-only upload endpoints do not exist
 * in a production build, and nothing in the app's own code beacons data out.
 */
import { readFileSync, readdirSync } from 'node:fs';
import { join, relative } from 'node:path';
import { describe, expect, it } from 'vitest';
import { build } from 'vite';

const ROOT = __dirname;
const walk = (d: string): string[] => readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(join(d, e.name)) : [join(d, e.name)]));
const sources = walk(ROOT).filter((f) => /\.tsx?$/.test(f) && !/\.test\./.test(f));

/** Property names an analytics event may carry: coarse choices and counts, never content. */
const ALLOWED_KEYS = new Set(['standalone', 'accepted', 'control', 'limited', 'tab', 'views', 'compare', 'look', 'fixed', 'technique', 'naturalness', 'to', 'procedure', 'from', 'source', 'ms', 'kind', 'feature', 'controls', 'mode']);
const FORBIDDEN = /image|landmark|thumbnail|photo|mesh|vertex|vertices|pixel|data|name|email|phone|note|text/i;

describe('analytics', () => {
  it('every track() call passes only allow-listed, non-content property names', () => {
    const bad: string[] = [];
    let calls = 0;
    for (const f of sources) {
      const t = readFileSync(f, 'utf8');
      for (const m of t.matchAll(/\btrack\(\s*'([a-z_]+)'\s*,\s*\{([^}]*)\}/g)) {
        calls++;
        for (const k of m[2].matchAll(/(?:^|,)\s*([A-Za-z_]+)\s*(?::|,|$)/g)) {
          if (!ALLOWED_KEYS.has(k[1]) || FORBIDDEN.test(k[1])) bad.push(`${m[1]}.${k[1]} (${relative(ROOT, f)})`);
        }
      }
    }
    expect(calls).toBeGreaterThan(10); // the scan itself found the calls
    expect(bad).toEqual([]);
  });
  it('no analytics sink is attached by the app itself (events stay in memory)', () => {
    const attached = sources.filter((f) => { const s = readFileSync(f, 'utf8'); return !f.endsWith('analytics.ts') && s.includes('setAnalyticsSink(') && !s.includes('setAnalyticsSink(null'); });
    expect(attached.map((f) => relative(ROOT, f))).toEqual([]);
  });
});

describe('production bundle', () => {
  it('has no dev upload endpoints and no beacons', async () => {
    const prev = process.env.NODE_ENV; process.env.NODE_ENV = 'production'; // vitest sets 'test', which would keep import.meta.env.DEV true
    const out = (await build({ root: join(ROOT, '..'), logLevel: 'silent', mode: 'production', build: { write: false, reportCompressedSize: false } })) as unknown as { output: { type: string; code?: string; fileName: string }[] } | { output: { type: string; code?: string; fileName: string }[] }[];
    process.env.NODE_ENV = prev;
    const chunks = (Array.isArray(out) ? out.flatMap((o) => o.output) : out.output).filter((c) => c.type === 'chunk');
    expect(chunks.length).toBeGreaterThan(3);
    const offenders: string[] = [];
    for (const c of chunks) {
      if (c.code?.includes('/__dev/')) offenders.push(`${c.fileName}: /__dev/`);
      if (!/three|detector/.test(c.fileName) && c.code?.includes('sendBeacon')) offenders.push(`${c.fileName}: sendBeacon`);
    }
    expect(offenders).toEqual([]);
  }, 120_000);
});
