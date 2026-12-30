/** WCAG AA contrast checks for text colors in the active light-theme app. */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

type RGB = [number, number, number];

const css = readFileSync(new URL('../app/app.css', import.meta.url), 'utf8');
const colorToken = (name: string): RGB => {
  const match = new RegExp(`${name}:\\s*(#[0-9a-fA-F]{6})\\s*;`).exec(css);
  if (!match) throw new Error(`Missing hex color token ${name} in app.css`);
  const hex = match[1];
  return [1, 3, 5].map((index) => Number.parseInt(hex.slice(index, index + 2), 16)) as RGB;
};

const linearize = (channel: number) => {
  const s = channel / 255;
  return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
};
const luminance = ([r, g, b]: RGB) => 0.2126 * linearize(r) + 0.7152 * linearize(g) + 0.0722 * linearize(b);
export const contrast = (a: RGB, b: RGB) => {
  const [light, dark] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (light + 0.05) / (dark + 0.05);
};

const canvas = colorToken('--fs-canvas');
const paper = colorToken('--fs-paper');
const ink = colorToken('--fs-ink');
const ink2 = colorToken('--fs-ink-2');
const ink3 = colorToken('--fs-ink-3');
const mineral = colorToken('--fs-mineral');

describe('active app text contrast (WCAG AA 4.5:1)', () => {
  const pairs: Array<{ label: string; foreground: RGB; background: RGB }> = [
    { label: 'primary text on canvas', foreground: ink, background: canvas },
    { label: 'secondary text on canvas', foreground: ink2, background: canvas },
    { label: 'tertiary small text on canvas', foreground: ink3, background: canvas },
    { label: 'tertiary small text on paper', foreground: ink3, background: paper },
    { label: 'mineral accent text on canvas', foreground: mineral, background: canvas },
  ];

  it.each(pairs)('$label passes AA contrast', ({ foreground, background }) => {
    expect(contrast(foreground, background)).toBeGreaterThanOrEqual(4.5);
  });
});
