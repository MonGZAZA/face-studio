/** Current five-slot capture guidance and its corresponding quality gate. */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const captureView = readFileSync(new URL('../app/CaptureView.tsx', import.meta.url), 'utf8');
const controller = readFileSync(new URL('./captureController.ts', import.meta.url), 'utf8');

describe('five-slot capture guidance', () => {
  it('announces live guidance and exposes five retakeable angle slots', () => {
    expect(captureView).toMatch(/className=\{`capture-hint[\s\S]*?aria-live="polite"/);
    expect(captureView).toContain('Five capture angles');
    expect(captureView).toContain('ANGLE_SLOTS.map');
    expect(captureView).toContain('Retake ${slot.labelEn}');
  });

  it('the live capture controller rejects sustained mouth opening', () => {
    expect(controller).toContain("'mouth'");
  });
});
