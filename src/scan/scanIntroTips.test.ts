/**
 * The scan intro lists the four things that most often make a scan fail or take long (note 104): even light, no glasses, hair off the forehead,
 * and a relaxed neutral face with lips closed (a smile or an open mouth is rejected by the capture checks, `RejectReason` 'mouth').
 */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const src = readFileSync(new URL('./ScanScreen.tsx', import.meta.url), 'utf8');
const cap = readFileSync(new URL('./captureController.ts', import.meta.url), 'utf8');

describe('scan intro tips', () => {
  it('lists light, glasses, hair and a neutral face, each with a Thai line', () => {
    for (const t of ['Find soft, even light', 'Take off your glasses', 'Keep hair off your forehead', 'Relax your face, lips closed']) {
      expect(src, t).toContain(`title="${t}"`);
    }
    expect((src.match(/<Tip icon=/g) ?? []).length).toBe(4);
    expect(src).toMatch(/title="Relax your face, lips closed" th="[฀-๿ ]+/);
  });
  it('the neutral-face tip matches a real capture check', () => { expect(cap).toContain("'mouth'"); });
});
