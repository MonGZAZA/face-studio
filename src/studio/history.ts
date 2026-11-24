/**
 * Undo/redo history for the studio document (shape params + skin params).
 *
 * Model: `present` is the last committed document. While a slider is being dragged the UI
 * dispatches `preview` actions that only set `draft`, so a whole drag is ONE undo step.
 * `commit` pushes `present` onto `past` and makes the draft (or a given doc) the new present.
 * Pure reducer: no React, unit-tested in Node.
 */
import type { EditParams, SkinParams } from '../core/types';

export interface StudioDoc {
  params: EditParams;
  skin: SkinParams;
}

export interface HistoryState {
  past: StudioDoc[];
  present: StudioDoc;
  future: StudioDoc[];
  /** Uncommitted live document (during a drag / tween). */
  draft: StudioDoc | null;
}

export type HistoryAction =
  | { type: 'preview'; doc: StudioDoc }
  | { type: 'commit'; doc?: StudioDoc }
  | { type: 'cancel' }
  | { type: 'undo' }
  | { type: 'redo' }
  | { type: 'load'; doc: StudioDoc };

export const HISTORY_LIMIT = 60;

export const EMPTY_SKIN: SkinParams = { clearBlemishes: 0, smooth: 0, evenTone: 0, wrinkles: 0, pigment: 0, heals: [] };

export function emptyDoc(): StudioDoc {
  return { params: {}, skin: { ...EMPTY_SKIN, heals: [] } };
}

export function initHistory(doc: StudioDoc = emptyDoc()): HistoryState {
  return { past: [], present: doc, future: [], draft: null };
}

/** The document the UI should show right now. */
export function currentDoc(s: HistoryState): StudioDoc {
  return s.draft ?? s.present;
}

const EPS = 1e-4;

/** Params equality treating missing keys as 0. */
export function paramsEqual(a: EditParams, b: EditParams): boolean {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  for (const k of keys) if (Math.abs((a[k] ?? 0) - (b[k] ?? 0)) > EPS) return false;
  return true;
}

export function skinEqual(a: SkinParams, b: SkinParams): boolean {
  if (Math.abs(a.clearBlemishes - b.clearBlemishes) > EPS) return false;
  if (Math.abs(a.smooth - b.smooth) > EPS) return false;
  if (Math.abs(a.evenTone - b.evenTone) > EPS) return false;
  if (Math.abs((a.wrinkles ?? 0) - (b.wrinkles ?? 0)) > EPS) return false;
  if (Math.abs((a.pigment ?? 0) - (b.pigment ?? 0)) > EPS) return false;
  if (a.heals.length !== b.heals.length) return false;
  for (let i = 0; i < a.heals.length; i++) {
    const p = a.heals[i], q = b.heals[i];
    if (p.u !== q.u || p.v !== q.v || p.radius !== q.radius) return false;
  }
  return true;
}

export function docsEqual(a: StudioDoc, b: StudioDoc): boolean {
  return paramsEqual(a.params, b.params) && skinEqual(a.skin, b.skin);
}

/** True when the document has no edits at all. */
export function isPristine(doc: StudioDoc): boolean {
  return docsEqual(doc, emptyDoc());
}

/** Drop ~zero entries so stored params stay compact. */
export function cleanParams(p: EditParams): EditParams {
  const out: EditParams = {};
  for (const [k, v] of Object.entries(p)) if (Math.abs(v) > EPS) out[k] = v;
  return out;
}

export function historyReducer(s: HistoryState, a: HistoryAction): HistoryState {
  switch (a.type) {
    case 'preview':
      return { ...s, draft: a.doc };
    case 'cancel':
      return s.draft ? { ...s, draft: null } : s;
    case 'commit': {
      const next = a.doc ?? s.draft;
      if (!next) return s;
      const doc: StudioDoc = { params: cleanParams(next.params), skin: next.skin };
      if (docsEqual(doc, s.present)) return { ...s, draft: null };
      const past = [...s.past, s.present];
      if (past.length > HISTORY_LIMIT) past.splice(0, past.length - HISTORY_LIMIT);
      return { past, present: doc, future: [], draft: null };
    }
    case 'undo': {
      // An in-flight change (a Looks tween, a drag preview) is cancelled first: the user wants to abandon
      // THAT change, not also step back past the last committed one.
      if (s.draft) return { ...s, draft: null };
      if (s.past.length === 0) return s;
      const prev = s.past[s.past.length - 1];
      return { past: s.past.slice(0, -1), present: prev, future: [s.present, ...s.future], draft: null };
    }
    case 'redo': {
      if (s.future.length === 0) return s;
      const [next, ...rest] = s.future;
      return { past: [...s.past, s.present], present: next, future: rest, draft: null };
    }
    case 'load':
      return initHistory(a.doc);
  }
}

export function canUndo(s: HistoryState): boolean { return s.past.length > 0; }
export function canRedo(s: HistoryState): boolean { return s.future.length > 0; }
