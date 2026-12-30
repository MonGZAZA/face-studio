import { describe, expect, it } from 'vitest';
import { CONSULT_QUESTIONS } from './consultQuestions';
import { readFileSync } from 'node:fs';

describe('consultation questions', () => {
  it('has a short, complete checklist in both languages', () => {
    expect(CONSULT_QUESTIONS.length).toBeGreaterThanOrEqual(6);
    expect(CONSULT_QUESTIONS.length).toBeLessThanOrEqual(10);
    for (const q of CONSULT_QUESTIONS) {
      expect(q.en.trim().length, q.en).toBeGreaterThan(20); expect(q.th.trim().length, q.en).toBeGreaterThan(10);
      expect(/[฀-๿]/.test(q.th), q.en).toBe(true); expect(/[฀-๿]/.test(q.en), q.en).toBe(false);
    }
  });
  it('covers the topics the societies list: credentials, facility, experience, goals, risks, anaesthesia, recovery, cost and revisions', () => {
    const all = CONSULT_QUESTIONS.map((q) => q.en.toLowerCase()).join(' ');
    for (const w of ['licensed', 'facility', 'photos', 'realistic', 'risks', 'anaesthesia', 'recovery', 'cost', 'revision']) expect(all, w).toContain(w);
  });
  it('is shown in the procedures panel', () => {
    expect(readFileSync(new URL('../app/StudioWorkspace.tsx', import.meta.url), 'utf8')).toContain('CONSULT_QUESTIONS.map');
  });
});
