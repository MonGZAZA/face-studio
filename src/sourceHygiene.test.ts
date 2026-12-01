/**
 * Source hygiene checks that caught real defects:
 *  - Mojibake: Windows PowerShell 5.1's Get-Content / Set-Content re-encoded LiveMirror.tsx early in a working session (UTF-8 read as Windows-1252,
 *    written back as UTF-8), turning every "…", "·" and Thai character in it into "â€¦", "Â·", "à¸..." - the live mirror's loading text and its
 *    Thai lookups were broken until a review found it (docs/RESEARCH_NOTES.md, note 42).
 *  - Thai coverage: every literal passed to tr('...') must appear in i18n.ts (the translation table is keyed by the English text).
 */
import { readFileSync, readdirSync } from 'node:fs';
import { join, relative } from 'node:path';
import { describe, expect, it } from 'vitest';
import { isI18nKey } from './testHelpers/isI18nKey';
const isKey = isI18nKey;

const ROOT = join(__dirname);
function walk(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(join(dir, e.name)) : [join(dir, e.name)]));
}
const sources = walk(ROOT).filter((f) => /\.(tsx?|css)$/.test(f));

describe('source files', () => {
  it('contain no double-encoded (mojibake) text', () => {
    const bad: string[] = [];
    for (const f of sources) {
      const t = readFileSync(f, 'utf8');
      if (/â€[\u0080-\u00BF\u2018-\u203A]|Â[·\u00A0-\u00BF]|à¸[\u0080-\u00BF]|Ã[\u0080-\u00BF]/.test(t) && !/sourceHygiene\.test/.test(f)) bad.push(relative(ROOT, f));
    }
    expect(bad, 'files with double-encoded characters').toEqual([]);
  });

  it('every tr("...") literal has an entry in the translation table', () => {
    const i18n = readFileSync(join(ROOT, 'i18n.ts'), 'utf8');
    const missing = new Set<string>();
    const re = /\btr\(\s*(['"`])((?:\.|(?!\1).)+?)\1\s*\)/g;
    for (const f of sources.filter((x) => /\.tsx?$/.test(x) && !/\.test\./.test(x) && !/i18n\.ts$/.test(x))) {
      for (const m of readFileSync(f, 'utf8').matchAll(re)) {
        const s = m[2].replace(/\'/g, "'");
        if (s.includes('${')) continue;
        if (!isKey(i18n, s)) missing.add(`${s}  (${relative(ROOT, f)})`);
      }
    }
    expect([...missing], 'tr() strings without a Thai entry').toEqual([]);
  });
});
