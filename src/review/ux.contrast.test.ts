/**
 * UX review: WCAG 2.x contrast of the actual text / background colour pairs used in styles.css and
 * scan.css. Translucent colours are alpha-composited over the surface they sit on, exactly as the
 * browser does. AA requires 4.5:1 for normal text (< 18.66 px bold / < 24 px regular) and 3:1 for
 * large text and essential UI graphics. Tests named "BUG:" fail today.
 */
import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';

type RGB = [number, number, number];
type RGBA = [number, number, number, number];

const hex = (h: string): RGB => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)) as RGB;
const over = ([r, g, b, a]: RGBA, [R, G, B]: RGB): RGB => [r * a + R * (1 - a), g * a + G * (1 - a), b * a + B * (1 - a)];
const lin = (c: number) => { const s = c / 255; return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4; };
const lum = ([r, g, b]: RGB) => 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
export const contrast = (a: RGB, b: RGB) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };

// Tokens (styles.css :root)
const D900 = hex('#0F1218'), D800 = hex('#171B24'), D700 = hex('#222734');
const TEXT: RGB = hex('#F4EFEB');
const TEXT2: RGBA = [...TEXT, 0.72] as RGBA;
// --text-3 is read from styles.css so this test tracks the real token (it was 0.48 when reviewed).
const CSS = readFileSync(new URL('../styles.css', import.meta.url), 'utf8');
const TEXT3_ALPHA = Number(/--text-3:\s*rgba\(\s*244,\s*239,\s*235,\s*([0-9.]+)\s*\)/.exec(CSS)?.[1] ?? NaN);
const TEXT3: RGBA = [...TEXT, TEXT3_ALPHA] as RGBA;
const ROSE300 = hex('#E4BAB5');
const GOOD = hex('#86D3A4'), GOLD400 = hex('#E1BC73');
const GLASS: RGBA = [23, 27, 36, 0.62];

/** .tool-auto background: linear-gradient(rgba(210,146,138,.26) -> .08) over --dark-800; take the lighter (worst) end. */
const TOOL_AUTO_BG = over([210, 146, 138, 0.26], D800);
/** .tab.is-on background top: rgba(210,146,138,.22) over --dark-700 */
const TAB_ON_BG = over([210, 146, 138, 0.22], D700);

interface Pair { where: string; px: number; fg: RGB; bg: RGB }
const pairs: Pair[] = [
  { where: '.slider-hint (12px, text-3 on dark-800)', px: 12, fg: over(TEXT3, D800), bg: D800 },
  { where: '.slider-detail "+1.2 mm" (12px, text-3 on dark-800)', px: 12, fg: over(TEXT3, D800), bg: D800 },
  { where: '.slider-desc.is-neutral "Natural" (14px, text-3 on dark-800)', px: 14, fg: over(TEXT3, D800), bg: D800 },
  { where: '.panel-title span Thai label (13px, text-3 on dark-800)', px: 13, fg: over(TEXT3, D800), bg: D800 },
  { where: '.tool-btn small "Tap to heal spots" (12px, text-3 on dark-700)', px: 12, fg: over(TEXT3, D700), bg: D700 },
  { where: '.tool-auto small "11 spots found" (12px, text-3 on rose-tinted card)', px: 12, fg: over(TEXT3, TOOL_AUTO_BG), bg: TOOL_AUTO_BG },
  { where: '.meter-pop-row small (12px, text-3 on rgba(23,27,36,.94))', px: 12, fg: over(TEXT3, D800), bg: D800 },
];
const passing: Pair[] = [
  { where: '.privacy-note / .processing-cancel (13px, passes narrowly, text-3 on dark-900)', px: 13, fg: over(TEXT3, D900), bg: D900 },
  { where: '.welcome-steps small (12px, text-3 on dark-900)', px: 12, fg: over(TEXT3, D900), bg: D900 },
  { where: '.tab label inactive (12.5px, text-2 on dark-700)', px: 12.5, fg: over(TEXT2, D700), bg: D700 },
  { where: '.tab.is-on label (rose-300 on tinted)', px: 12.5, fg: ROSE300, bg: TAB_ON_BG },
  { where: '.slider-desc (rose-300 on dark-800)', px: 14, fg: ROSE300, bg: D800 },
  { where: '.meter-label good (11px, --good on glass/dark viewer)', px: 11, fg: GOOD, bg: over(GLASS, hex('#2B303E')) },
  { where: '.meter-label caution (gold-400 on glass)', px: 11, fg: GOLD400, bg: over(GLASS, hex('#2B303E')) },
  { where: '.btn-danger (white on rose-600)', px: 16, fg: [255, 255, 255], bg: hex('#AB534A') },
  { where: '.btn-primary dark text on rose-500 end', px: 16, fg: hex('#24120F'), bg: hex('#C06E64') },
];

describe('review: text contrast (WCAG AA 4.5:1)', () => {
  it('reads the --text-3 token from styles.css', () => { expect(TEXT3_ALPHA).toBeGreaterThan(0); });
  for (const p of passing) {
    it(`ok: ${p.where}`, () => { expect(contrast(p.fg, p.bg)).toBeGreaterThanOrEqual(4.5); });
  }
  for (const p of pairs) {
    it(`BUG: ${p.where} is below 4.5:1`, () => {
      const c = contrast(p.fg, p.bg);
      console.info(`[review] ${c.toFixed(2)}:1  ${p.where}`);
      expect(c).toBeGreaterThanOrEqual(4.5);
    });
  }
  it('fix check: raising --text-3 alpha to 0.60 makes every failing pair pass', () => {
    const T: RGBA = [...TEXT, 0.6] as RGBA;
    for (const bg of [D900, D800, D700, TOOL_AUTO_BG]) expect(contrast(over(T, bg), bg)).toBeGreaterThanOrEqual(4.5);
  });
});
