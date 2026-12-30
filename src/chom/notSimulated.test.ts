/**
 * The list of procedures the editor cannot show is displayed in the plan panel (note 98) and every entry has a Thai translation.
 */
import { readFileSync } from 'node:fs';
import { afterAll, describe, expect, it } from 'vitest';
import { setLang, tr } from '../i18n';
import { NOT_SIMULATED } from './procedures';

afterAll(() => setLang('en'));

describe('procedures the editor cannot show', () => {
  it('are listed in the procedures panel', () => {
    const tsx = readFileSync(new URL('../app/StudioWorkspace.tsx', import.meta.url), 'utf8');
    expect(tsx).toContain('NOT_SIMULATED.map');
  });
  it('every name and reason has a Thai translation', () => {
    setLang('th');
    for (const n of NOT_SIMULATED) { expect(tr(n.name), n.name).not.toBe(n.name); expect(tr(n.reason), n.reason).not.toBe(n.reason); }
    expect(tr("What this simulation can't show")).not.toBe("What this simulation can't show");
  });
});

describe('reports say what is not simulated', () => {
  it('both consultation exports name it, in English and Thai (note 105)', () => {
    for (const f of ['../studio/clinicalReport.ts', '../studio/report.ts']) {
      const src = readFileSync(new URL(f, import.meta.url), 'utf8');
      expect(src, f).toContain('septoplasty');
      expect(src, f).toMatch(/ผนังกั้นช่องจมูก/);
    }
  });
});
