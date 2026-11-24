/**
 * Turns a slider value in [-1, 1] into friendly words ("Slightly slimmer") and a physical
 * amount ("−1.2 mm") parsed from the control's rangeLabel. Pure, unit-tested.
 *
 * Control ids are owned by the edit engine (e.g. 'nose.width'); we only pattern-match the
 * last segment / label so new controls still get sensible words.
 */
import type { ControlDef } from '../core/types';

export interface WordPair { neg: string; pos: string }

/** Exact words for the edit engine's known controls (sign convention from each control's hint: "neg or pos"). */
const WORD_OVERRIDES: Record<string, WordPair> = {
  'face.width': { neg: 'Slimmer', pos: 'Broader' },
  'face.length': { neg: 'Shorter', pos: 'Longer' },
  'face.vline': { neg: 'Softer', pos: 'More tapered' },
  'face.cheekbones': { neg: 'Softer', pos: 'More defined' },
  'face.cheekFullness': { neg: 'Slimmer', pos: 'Fuller' },
  'jaw.width': { neg: 'Narrower', pos: 'Wider' },
  'jaw.angle': { neg: 'Sharper', pos: 'Softer' },
  'chin.projection': { neg: 'Set back', pos: 'Forward' },
  'chin.length': { neg: 'Shorter', pos: 'Longer' },
  'chin.width': { neg: 'Pointier', pos: 'Broader' },
  'nose.bridge': { neg: 'Lower', pos: 'Higher' },
  'nose.width': { neg: 'Narrower', pos: 'Wider' },
  'nose.tipProjection': { neg: 'Less projected', pos: 'More projected' },
  'nose.tipRotation': { neg: 'Downturned', pos: 'Upturned' },
  'nose.tipSize': { neg: 'More refined', pos: 'Rounder' },
  'nose.length': { neg: 'Shorter', pos: 'Longer' },
  'eyes.size': { neg: 'Smaller', pos: 'Larger' },
  'eyes.spacing': { neg: 'Closer', pos: 'Wider apart' },
  'eyes.height': { neg: 'Lower', pos: 'Higher' },
  'eyes.tilt': { neg: 'Downturned', pos: 'Lifted' },
  'brows.height': { neg: 'Lower', pos: 'Higher' },
  'brows.tilt': { neg: 'Flatter', pos: 'More arched' },
  'lips.upper': { neg: 'Thinner', pos: 'Fuller' },
  'lips.lower': { neg: 'Thinner', pos: 'Fuller' },
  'lips.width': { neg: 'Narrower', pos: 'Wider' },
  'lips.position': { neg: 'Lower', pos: 'Higher' },
  'lips.corners': { neg: 'Downturned', pos: 'Lifted' },
};

/** Fallback for unknown controls. Ordered: first match wins. Patterns are tested against `${id} ${label}` in lower case. */
const WORD_RULES: [RegExp, WordPair][] = [
  [/slim|v-?line|taper/, { neg: 'Softer', pos: 'Slimmer' }],
  [/spacing|distance|apart|separation/, { neg: 'Closer', pos: 'Wider apart' }],
  [/width|wide|breadth/, { neg: 'Narrower', pos: 'Wider' }],
  [/size|scale|volume/, { neg: 'Smaller', pos: 'Larger' }],
  [/fullness|full|plump|thick/, { neg: 'Thinner', pos: 'Fuller' }],
  [/length|long/, { neg: 'Shorter', pos: 'Longer' }],
  [/projection|project|prominence|forward|depth/, { neg: 'Softer', pos: 'More defined' }],
  [/hump|dorsum|bridge/, { neg: 'Smoother', pos: 'Stronger' }],
  [/tilt|rotation|rotate|angle|cant|lift|upturn/, { neg: 'Downturned', pos: 'Upturned' }],
  [/arch|curve/, { neg: 'Flatter', pos: 'More arched' }],
  [/height|vertical|position|raise|level|pos\b/, { neg: 'Lower', pos: 'Higher' }],
  [/definition|sharp|contour|angular/, { neg: 'Softer', pos: 'Sharper' }],
  [/round|soft/, { neg: 'Flatter', pos: 'Rounder' }],
  [/smile|corner/, { neg: 'Downturned', pos: 'Lifted' }],
];

export function wordsFor(control: Pick<ControlDef, 'id' | 'label'>): WordPair {
  const exact = WORD_OVERRIDES[control.id];
  if (exact) return exact;
  const key = `${control.id} ${control.label}`.toLowerCase();
  for (const [re, pair] of WORD_RULES) if (re.test(key)) return pair;
  return { neg: 'Less', pos: 'More' };
}

/** Values whose magnitude is below this read as "Natural" (the scanned face). */
export const NEUTRAL_EPS = 0.035;

export function describeValue(control: Pick<ControlDef, 'id' | 'label'>, value: number): string {
  const a = Math.abs(value);
  if (a < NEUTRAL_EPS) return 'Natural';
  const { neg, pos } = wordsFor(control);
  const word = value < 0 ? neg : pos;
  if (a < 0.42) return `Slightly ${lowerFirst(word)}`;
  if (a < 0.72) return word;
  return `${isComparative(word) ? 'Much' : 'Very'} ${lowerFirst(word)}`;
}

/** "Wider", "More defined", "Closer" take "Much"; plain adjectives ("Lifted") take "Very". */
function isComparative(word: string): boolean {
  const first = word.split(' ')[0].toLowerCase();
  return first === 'more' || first === 'less' || first === 'further' || /er$/.test(first);
}

function lowerFirst(s: string): string {
  // Keep proper multi-word phrases readable: "More defined" -> "more defined".
  return s.charAt(0).toLowerCase() + s.slice(1);
}

export interface ParsedRange { amount: number; unit: string }

/** Parse '±3 mm', '+/- 2.5mm', '15%', '±8°' -> { amount, unit }. Null if no number found. */
export function parseRangeLabel(label: string): ParsedRange | null {
  const m = /(\d+(?:[.,]\d+)?)\s*(mm|cm|%|°|deg|px)?/i.exec(label);
  if (!m) return null;
  const amount = parseFloat(m[1].replace(',', '.'));
  if (!isFinite(amount) || amount <= 0) return null;
  let unit = (m[2] ?? '').toLowerCase();
  if (unit === 'deg') unit = '°';
  return { amount, unit };
}

const MINUS = '−';

/** Physical amount for a value, e.g. value 0.4 with '±3 mm' -> '+1.2 mm'. Empty string at 0. */
export function formatAmount(control: Pick<ControlDef, 'rangeLabel'>, value: number): string {
  if (Math.abs(value) < NEUTRAL_EPS) return '';
  const sign = value < 0 ? MINUS : '+';
  const r = parseRangeLabel(control.rangeLabel);
  if (!r) return `${sign}${Math.round(Math.abs(value) * 100)}`;
  const v = Math.abs(value) * r.amount;
  const digits = r.unit === '%' || r.unit === '°' || v >= 10 ? 0 : 1;
  const num = v.toFixed(digits);
  if (r.unit === '%' || r.unit === '°') return `${sign}${num}${r.unit}`;
  return r.unit ? `${sign}${num} ${r.unit}` : `${sign}${num}`;
}

/** Full accessible value text, e.g. 'Slightly wider, +0.9 mm'. */
export function valueText(control: ControlDef, value: number): string {
  const d = describeValue(control, value);
  const amt = formatAmount(control, value);
  return amt ? `${d}, ${amt}` : d;
}

/** Unipolar 0..1 descriptor for skin sliders. */
export function describeStrength(value: number): string {
  if (value < 0.02) return 'Off';
  if (value < 0.3) return 'Light';
  if (value < 0.65) return 'Medium';
  return 'Strong';
}

/** Naturalness band for the meter colour. */
export function naturalnessBand(n: number): 'good' | 'caution' | 'warn' {
  if (n > 75) return 'good';
  if (n >= 55) return 'caution';
  return 'warn';
}
