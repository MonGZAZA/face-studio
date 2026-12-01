import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

describe('index.html', () => {
  const html = readFileSync(join(__dirname, '..', 'index.html'), 'utf8');
  it('has no render-blocking third-party stylesheet (fonts load with media="print" and swap in)', () => {
    const live = html.split('<noscript>').map((p, k) => (k ? p.slice(p.indexOf('</noscript>') + 11) : p)).join('');
    const links = [...live.matchAll(/<link\b[^>]*rel="stylesheet"[^>]*>/g)].map((m) => m[0]);
    const external = links.filter((l) => /href="https?:\/\//.test(l));
    expect(external.length).toBeGreaterThan(0);
    for (const l of external) { expect(l).toMatch(/media="print"/); expect(l).toMatch(/onload="this\.media='all'"/); }
  });
  it('keeps a noscript fallback for the fonts', () => {
    expect(html).toMatch(/<noscript>\s*<link[^>]*fonts\.googleapis\.com[^>]*>\s*<\/noscript>/);
  });
});
