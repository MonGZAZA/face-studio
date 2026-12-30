/** Messages shown through a prop (not tr('...')) are invisible to the tr() coverage check in sourceHygiene.test.ts: check the MSG_* constants too. */
import { readFileSync, readdirSync } from 'node:fs';
import { join, relative } from 'node:path';
import { describe, expect, it } from 'vitest';
import { isI18nKey } from './testHelpers/isI18nKey';

const ROOT = __dirname;
const walk = (d: string): string[] => readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(join(d, e.name)) : [join(d, e.name)]));
const files = walk(ROOT).filter((f) => /\.tsx?$/.test(f) && !/\.test\./.test(f) && !/i18n\.ts$/.test(f));

describe('MSG_* message constants', () => {
  it('each has a Thai entry in i18n.ts', () => {
    const i18n = readFileSync(join(ROOT, 'i18n.ts'), 'utf8');
    const missing: string[] = [];
    for (const f of files) {
      for (const m of readFileSync(f, 'utf8').matchAll(/\bMSG_[A-Z_]+\s*=\s*(['"])((?:\.|(?!\1).)+)\1/g)) {
        const s = m[2].replace(/\'/g, "'");
        if (!isI18nKey(i18n, s)) missing.push(`${s.slice(0, 70)} (${relative(ROOT, f)})`);
      }
    }
    expect(missing, 'MSG_ strings without a Thai entry').toEqual([]);
  });
  it('the current welcome view exposes its error banner to assistive technology', () => {
    const welcome = readFileSync(join(ROOT, 'app', 'WelcomeView.tsx'), 'utf8');
    expect(welcome).toMatch(/<div className="inline-notice" role="alert">[\s\S]*?<span>\{error\}<\/span>/);
  });
});
