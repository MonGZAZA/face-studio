/**
 * Slider drag maths (pure, unit-tested). A relative drag maps finger travel to value change from where the drag started. When natural
 * limits hold the edit back, the thumb shows the applied value (`shown`) while the finger keeps going; to make the thumb answer the
 * moment the finger turns around, the drag is re-anchored at the finger's current position and the shown value. That only happens
 * once the shown value has stayed put for STALL_MS while the finger asked for something else: the thumb is updated by a re-render,
 * so for a moment after each move it lags behind the finger, and that must not be taken for a limit.
 */
export interface RelativeDrag { v0: number; x0: number; last: number; shownPrev: number; stallSince: number; limited: boolean }

export const STALL_MS = 140;

export function relativeDragValue(d: RelativeDrag, clientX: number, trackWidth: number, shown: number, min: number, range: number, nowMs: number): number {
  const held = Math.abs(d.last - shown) > 0.02 && shown === d.shownPrev;
  if (shown !== d.shownPrev) d.limited = false;
  if (!held) d.stallSince = 0;
  else if (d.limited) { d.v0 = shown; d.x0 = clientX; d.last = shown; } // a limit is confirmed: stay pinned to the finger
  else if (d.stallSince === 0) d.stallSince = nowMs;
  else if (nowMs - d.stallSince >= STALL_MS) { d.v0 = shown; d.x0 = clientX; d.last = shown; d.stallSince = 0; d.limited = true; }
  d.shownPrev = shown;
  return Math.min(1, Math.max(min, d.v0 + ((clientX - d.x0) / Math.max(1, trackWidth)) * range));
}