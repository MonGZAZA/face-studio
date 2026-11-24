/**
 * Param tweening for "Looks" presets: animates every control from its current value to the
 * target (missing keys = 0) with an ease-in-out curve. Pure maths + a tiny rAF driver.
 */
import type { EditParams } from '../core/types';

/** Cubic ease-in-out, t in [0,1]. */
export function easeInOutCubic(t: number): number {
  const x = Math.min(1, Math.max(0, t));
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

/** Interpolate two param sets at eased progress e in [0,1]. Keys absent on one side count as 0. */
export function lerpParams(from: EditParams, to: EditParams, e: number): EditParams {
  const out: EditParams = {};
  const keys = new Set([...Object.keys(from), ...Object.keys(to)]);
  for (const k of keys) {
    const a = from[k] ?? 0, b = to[k] ?? 0;
    // Exact endpoints so a finished tween lands precisely on the preset values.
    const v = e >= 1 ? b : e <= 0 ? a : a + (b - a) * e;
    if (Math.abs(v) > 1e-5) out[k] = v;
  }
  return out;
}

/** Params at time `elapsedMs` of a tween lasting `durationMs`. */
export function tweenAt(from: EditParams, to: EditParams, elapsedMs: number, durationMs: number): EditParams {
  if (durationMs <= 0) return lerpParams(from, to, 1);
  return lerpParams(from, to, easeInOutCubic(elapsedMs / durationMs));
}

export interface TweenHandle { cancel(): void }

/**
 * Drive a tween with requestAnimationFrame (browser only). Calls onFrame each frame and
 * onDone(to) once at the end. Duration 0 (reduced motion) finishes synchronously.
 */
export function runParamTween(
  from: EditParams, to: EditParams, durationMs: number,
  onFrame: (p: EditParams) => void, onDone: (p: EditParams) => void,
): TweenHandle {
  let raf = 0;
  let cancelled = false;
  if (durationMs <= 0) {
    onDone(lerpParams(from, to, 1));
    return { cancel() { /* already finished */ } };
  }
  const t0 = performance.now();
  const step = (now: number) => {
    if (cancelled) return;
    const el = now - t0;
    if (el >= durationMs) { onDone(lerpParams(from, to, 1)); return; }
    onFrame(tweenAt(from, to, el, durationMs));
    raf = requestAnimationFrame(step);
  };
  raf = requestAnimationFrame(step);
  return { cancel() { cancelled = true; cancelAnimationFrame(raf); } };
}
