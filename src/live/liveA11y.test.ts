/**
 * The live mirror's option chips use toggle buttons (aria-pressed) in groups, not role="radio": an ARIA radio group needs roving focus and arrow
 * keys, which plain buttons do not give (note 92). Touch targets are at least 40 px.
 */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const tsx = readFileSync(new URL('./LiveMirror.tsx', import.meta.url), 'utf8');
const css = readFileSync(new URL('./live.css', import.meta.url), 'utf8');

describe('live mirror options accessibility', () => {
  it('no radio role without keyboard support; chips are labelled toggle buttons', () => {
    expect(tsx).not.toMatch(/role="radio/);
    expect(tsx).toMatch(/aria-pressed=\{intensity === k\}/);
    expect(tsx).toMatch(/aria-label=\{tr\('How strongly to show the change'\)\}/);
  });
  it('chips are at least 40 px tall', () => {
    const m = css.match(/\.live-chip \{[^}]*min-height: (\d+)px/);
    expect(Number(m?.[1])).toBeGreaterThanOrEqual(40);
  });
});

describe('expandable notes', () => {
  it('the "what this simulation cannot show" summary is a 44 px row (note 100)', () => {
    const styles = readFileSync(new URL('../styles.css', import.meta.url), 'utf8');
    expect(styles).toMatch(/details\.chom-note > summary \{[^}]*min-height: 44px/);
  });
});

describe('studio headings', () => {
  it('the studio has a page heading for screen-reader heading navigation (note 102)', () => {
    const studio = readFileSync(new URL('../studio/StudioScreen.tsx', import.meta.url), 'utf8');
    expect(studio).toMatch(/<h1 className="sr-only">\{tr\('Face studio'\)\}<\/h1>/);
  });
});

describe('bottom sheet handle', () => {
  it('is at least 24 px tall at every width (WCAG 2.2 target size, note 107)', () => {
    const styles = readFileSync(new URL('../styles.css', import.meta.url), 'utf8');
    const m = styles.match(/\.sheet-grip \{[^}]*height: (\d+)px/);
    expect(Number(m?.[1])).toBeGreaterThanOrEqual(24);
  });
});
