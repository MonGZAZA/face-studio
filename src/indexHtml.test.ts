import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

describe('index.html', () => {
  const html = readFileSync(join(__dirname, '..', 'index.html'), 'utf8');
  it('loads nothing from a third-party host (no stylesheet, script, preconnect or font link; note 106)', () => {
    const tags = [...html.matchAll(/<(?:link|script|img|iframe)\b[^>]*>/g)].map((m) => m[0]);
    for (const t of tags) expect(t, t).not.toMatch(/(?:href|src)="https?:\/\//);
    expect(html).not.toMatch(/fonts\.(?:googleapis|gstatic)\.com/);
  });
  it('the fonts are bundled with the app: Mitr and Noto Sans Thai, Thai and Latin subsets, weights 400 / 500 / 600', () => {
    const fonts = readFileSync(join(__dirname, 'fonts.ts'), 'utf8');
    for (const f of ['mitr', 'noto-sans-thai']) for (const u of ['thai', 'latin']) for (const w of ['400', '500', '600']) expect(fonts).toContain(`@fontsource/${f}/${u}-${w}.css`);
    expect(readFileSync(join(__dirname, 'main.tsx'), 'utf8')).toContain("import './fonts'");
  });
});
