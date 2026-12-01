/**
 * Canvas text never triggers or awaits a font load, and `document.fonts.ready` only covers faces that are already loading, so a face the page has not
 * used yet is drawn in the fallback font. Ask for every face a canvas is about to draw with, and wait (docs/RESEARCH_NOTES.md, notes 66 and 67).
 */
export const CANVAS_FONT_SAMPLE = 'รายงาน 3D CHOM Aa0';

/** `faces` are CSS font shorthands such as `600 38px Mitr`; the sample pulls the Thai and the Latin subset. Never throws (fonts are optional). */
export async function ensureCanvasFonts(faces: readonly string[], sample: string = CANVAS_FONT_SAMPLE): Promise<void> {
  try {
    await Promise.all(faces.map((f) => document.fonts?.load(f, sample)));
    await document.fonts?.ready;
  } catch { /* the fallback font is acceptable */ }
}
