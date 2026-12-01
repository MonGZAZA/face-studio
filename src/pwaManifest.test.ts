/** Install metadata: the pieces Android (WebAPK), iOS (home-screen icon) and desktop installs need (docs/RESEARCH_NOTES.md, note 58). */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

const root = join(__dirname, '..');
const pub = (p: string) => join(root, 'public', p.replace(/^\//, ''));
const manifest = JSON.parse(readFileSync(pub('manifest.webmanifest'), 'utf8')) as { id: string; start_url: string; scope: string; display: string; theme_color: string; background_color: string; icons: { src: string; sizes: string; type: string; purpose: string }[] };
const html = readFileSync(join(root, 'index.html'), 'utf8');
const pngSize = (p: string) => { const b = readFileSync(p); return { sig: b.slice(1, 4).toString(), w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; };

describe('web manifest', () => {
  it('has the identity fields and a standalone display', () => {
    // Relative to the manifest, so the app installs from a root host or a sub-path (GitHub Pages).
    expect(manifest.id).toBe('./'); expect(manifest.start_url).toBe('./'); expect(manifest.scope).toBe('./'); expect(manifest.display).toBe('standalone');
  });
  it('declares real PNG icons at 192 and 512 (any) and a separate 512 maskable, each file the size it claims', () => {
    for (const [purpose, size] of [['any', 192], ['any', 512], ['maskable', 512]] as const) {
      const icon = manifest.icons.find((i) => i.type === 'image/png' && i.purpose === purpose && i.sizes === `${size}x${size}`);
      expect(icon, `${purpose} ${size}`).toBeDefined();
      expect(existsSync(pub(icon!.src))).toBe(true);
      expect(pngSize(pub(icon!.src))).toEqual({ sig: 'PNG', w: size, h: size });
    }
    expect(manifest.icons.filter((i) => i.purpose.includes('maskable')).every((i) => i.type === 'image/png')).toBe(true); // no rounded-corner SVG posing as maskable
  });
  it('colours match the page theme colour', () => {
    expect(html).toContain(`<meta name="theme-color" content="${manifest.theme_color}"`);
  });
});

describe('index.html install meta', () => {
  it('uses a PNG apple-touch-icon (iOS ignores SVG) of 180 px', () => {
    const href = /<link rel="apple-touch-icon" href="([^"]+)"/.exec(html)?.[1];
    expect(href).toMatch(/\.png$/);
    expect(pngSize(pub(href!))).toEqual({ sig: 'PNG', w: 180, h: 180 });
  });
  it('has the standalone capability metas and a home-screen title', () => {
    for (const m of ['apple-mobile-web-app-capable', 'mobile-web-app-capable', 'apple-mobile-web-app-title', 'apple-mobile-web-app-status-bar-style']) expect(html).toContain(`name="${m}"`);
  });
  it('the service worker pre-caches every icon the manifest names', () => {
    const sw = readFileSync(pub('sw.js'), 'utf8');
    for (const i of manifest.icons) expect(sw).toContain(`'${i.src}'`);
  });
});
