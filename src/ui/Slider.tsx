/**
 * Big, thumb-friendly slider. Bipolar mode is centred at 0 with the fill growing from the
 * centre (The Sims "Create a Sim" feel); unipolar mode runs 0..1.
 *
 * Touch model: dragging is RELATIVE (the thumb never jumps under the finger) and only starts
 * after a clear horizontal intent, so vertical scrolling of the sheet still works. A quick
 * tap on the track jumps there (on touch only for a short, deliberate tap that the browser turns
 * into a click and not within 350 ms of a scroll, so tapping to stop a fling over the slider list
 * never edits anything); a double-tap on the thumb resets to 0. Magnetic detent +
 * haptic tick at 0. Fully keyboard accessible (role=slider).
 */
import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import { relativeDragValue } from './sliderMath';

export type SliderPhase = 'start' | 'move' | 'end';

export interface SliderProps {
  id: string;
  label: string;
  hint?: string;
  value: number;
  bipolar?: boolean;
  /** |value| beyond this shows the amber "bold" zone. */
  softLimit?: number;
  descriptor: string;
  detail?: string;
  valueText?: string;
  /** Briefly flash (e.g. when natural limits snapped the value back). */
  flash?: number;
  disabled?: boolean;
  onChange(value: number, phase: SliderPhase): void;
}

const DETENT = 0.03;
const INTENT_PX = 6;

/** A touch tap on the track only jumps when it is this short (ms) and no scroll happened just before. */
const TAP_MAX_MS = 250;
const SCROLL_QUIET_MS = 350;

// Time of the most recent scroll anywhere in the page (capture phase sees element scrolls too).
let lastScrollAt = -Infinity;
if (typeof document !== 'undefined') {
  document.addEventListener('scroll', () => { lastScrollAt = performance.now(); }, { capture: true, passive: true });
}

function haptic(ms = 6): void {
  try { navigator.vibrate?.(ms); } catch { /* unsupported */ }
}

export function Slider(props: SliderProps) {
  const { id, label, hint, value, bipolar = true, softLimit = 1, descriptor, detail, valueText, flash, disabled, onChange } = props;
  const min = bipolar ? -1 : 0;
  const trackRef = useRef<HTMLDivElement>(null);
  const drag = useRef<{
    pointerId: number; x0: number; y0: number; v0: number; started: boolean; abandoned: boolean;
    onThumb: boolean; last: number; mouse: boolean; t0: number; shownPrev: number; stallSince: number; limited: boolean; absolute: boolean;
  } | null>(null);
  /** Touch track tap waiting for the browser's click (which is suppressed after a fling stop). */
  const pendingTap = useRef<{ v: number; at: number } | null>(null);
  const lastThumbTap = useRef(0);
  const kbTimer = useRef<number | null>(null);
  const kbValue = useRef<number | null>(null);
  const [active, setActive] = useState(false);
  const [jumping, setJumping] = useState(false);
  const [flashing, setFlashing] = useState(false);

  useEffect(() => {
    if (!flash) return;
    setFlashing(true);
    const t = window.setTimeout(() => setFlashing(false), 650);
    return () => window.clearTimeout(t);
  }, [flash]);

  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;
  const valueRef = useRef(value);
  valueRef.current = value;
  // Unmounting during a keyboard edit's grace period: still send the closing 'end' so the edit is committed to history.
  useEffect(() => () => {
    if (kbTimer.current) {
      window.clearTimeout(kbTimer.current);
      if (kbValue.current !== null) onChangeRef.current(kbValue.current, 'end');
    }
  }, []);

  const clampV = (v: number) => Math.min(1, Math.max(min, v));
  const detent = (v: number) => (bipolar && Math.abs(v) < DETENT ? 0 : v);
  const toPct = (v: number) => (bipolar ? ((v + 1) / 2) * 100 : v * 100);
  const range = 1 - min;

  /** Haptic tick when crossing or landing on 0 (bipolar) / hitting the ends. */
  const tickIfCrossed = (prev: number, next: number) => {
    if (bipolar && ((prev !== 0 && next === 0) || Math.sign(prev) * Math.sign(next) < 0)) haptic(8);
    else if ((next === 1 || next === min) && prev !== next) haptic(4);
  };

  const valueFromClientX = (clientX: number) => {
    const r = trackRef.current!.getBoundingClientRect();
    const t = Math.min(1, Math.max(0, (clientX - r.left) / r.width));
    return detent(clampV(min + t * range));
  };

  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (disabled || (e.pointerType === 'mouse' && e.button !== 0)) return;
    const onThumb = (e.target as HTMLElement).closest('.slider-thumb') !== null;
    drag.current = {
      pointerId: e.pointerId, x0: e.clientX, y0: e.clientY, v0: value, started: false, abandoned: false,
      onThumb, last: value, mouse: e.pointerType === 'mouse', t0: performance.now(), shownPrev: value, stallSince: 0, limited: false, absolute: false,
    };
    pendingTap.current = null;
    e.currentTarget.setPointerCapture(e.pointerId);
    // Mouse / pen pressed on the bar itself: like a native slider, the thumb goes straight under the pointer and
    // keeps following it (a relative drag from far away felt like the slider was fighting the user).
    if (!onThumb && e.pointerType !== 'touch') {
      const v = valueFromClientX(e.clientX);
      const d = drag.current;
      d.v0 = v; d.x0 = e.clientX; d.started = true; d.last = v; d.absolute = true;
      setActive(true);
      onChange(value, 'start');
      if (v !== value) onChange(v, 'move');
    }
  };

  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    if (!d || d.pointerId !== e.pointerId || d.abandoned) return;
    const dx = e.clientX - d.x0, dy = e.clientY - d.y0;
    if (!d.started) {
      // Touch waits for clear horizontal intent so the sheet can still scroll vertically.
      if (!d.mouse && Math.abs(dy) > INTENT_PX * 1.5 && Math.abs(dy) > Math.abs(dx)) { d.abandoned = true; return; }
      const threshold = d.mouse ? 2 : INTENT_PX;
      if (Math.abs(dx) < threshold) return;
      d.started = true;
      // Re-anchor by the intent threshold only, so the value doesn't jump when the drag
      // starts but a fast flick (few, far-apart move events) still keeps its full distance.
      d.x0 += Math.sign(dx) * threshold;
      setActive(true);
      onChange(d.v0, 'start');
    }
    const w = trackRef.current?.getBoundingClientRect().width || 1;
    // Natural limits may hold the edit back (the thumb shows what is really applied): see relativeDragValue.
    const next = d.absolute ? valueFromClientX(e.clientX) : detent(relativeDragValue(d, e.clientX, w, valueRef.current, min, range, performance.now()));
    if (next !== d.last) {
      tickIfCrossed(d.last, next);
      d.last = next;
      onChange(next, 'move');
    }
  };

  const finish = (e: PointerEvent<HTMLDivElement>, cancelled: boolean) => {
    const d = drag.current;
    if (!d || d.pointerId !== e.pointerId) return;
    drag.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    if (d.started) {
      setActive(false);
      onChange(d.last, 'end');
      return;
    }
    if (cancelled || d.abandoned) return;
    const moved = Math.hypot(e.clientX - d.x0, e.clientY - d.y0);
    if (moved > INTENT_PX) return;
    if (d.onThumb) {
      const now = performance.now();
      if (now - lastThumbTap.current < 340) {
        lastThumbTap.current = 0;
        if (value !== 0) { haptic(10); jumpTo(0); }
      } else {
        lastThumbTap.current = now;
      }
      return;
    }
    const v = valueFromClientX(e.clientX);
    if (!d.mouse) {
      const now = performance.now();
      if (now - d.t0 > TAP_MAX_MS || d.t0 - lastScrollAt < SCROLL_QUIET_MS) return;
      pendingTap.current = { v, at: now };
      return; // committed from onClick
    }
    tickIfCrossed(value, v);
    jumpTo(v);
  };

  const onClick = () => {
    const t = pendingTap.current;
    pendingTap.current = null;
    if (!t || performance.now() - t.at > 400) return;
    tickIfCrossed(value, t.v);
    jumpTo(t.v);
  };

  const jumpTo = (v: number) => {
    setJumping(true);
    window.setTimeout(() => setJumping(false), 220);
    onChange(v, 'start');
    onChange(v, 'end');
  };

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (disabled) return;
    const step = e.shiftKey ? 0.01 : 0.05;
    let next: number | null = null;
    const cur = kbValue.current ?? value;
    switch (e.key) {
      case 'ArrowRight': case 'ArrowUp': next = cur + step; break;
      case 'ArrowLeft': case 'ArrowDown': next = cur - step; break;
      case 'PageUp': next = cur + 0.2; break;
      case 'PageDown': next = cur - 0.2; break;
      case 'Home': next = min; break;
      case 'End': next = 1; break;
      case '0': case 'Delete': case 'Backspace': next = 0; break;
      default: return;
    }
    e.preventDefault();
    next = Math.round(clampV(next) * 100) / 100;
    if (kbValue.current === null) onChange(cur, 'start');
    kbValue.current = next;
    onChange(next, 'move');
    if (kbTimer.current) window.clearTimeout(kbTimer.current);
    kbTimer.current = window.setTimeout(() => {
      kbTimer.current = null;
      const v = kbValue.current;
      kbValue.current = null;
      if (v !== null) onChange(v, 'end');
    }, 450);
  };

  const pct = toPct(value);
  const zero = bipolar ? 50 : 0;
  const bold = Math.abs(value) > softLimit + 1e-3;
  const softPctLo = bipolar ? toPct(-softLimit) : 0;
  const softPctHi = toPct(softLimit);

  return (
    <div className={`slider${active ? ' is-active' : ''}${bold ? ' is-bold' : ''}${flashing ? ' is-flash' : ''}${disabled ? ' is-disabled' : ''}`}>
      <div className="slider-head">
        <div className="slider-label">
          <span id={`${id}-label`} className="slider-name">{label}</span>
          {bold && <span className="slider-pill">Bold</span>}
        </div>
        <div className="slider-value" aria-hidden="true">
          <span className={`slider-desc${value === 0 ? ' is-neutral' : ''}`}>{descriptor}</span>
          {detail && <span className="slider-detail">{detail}</span>}
        </div>
      </div>
      <div
        className={`slider-track-hit${jumping ? ' is-jumping' : ''}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={(e) => finish(e, false)}
        onPointerCancel={(e) => finish(e, true)}
        onClick={onClick}
        onLostPointerCapture={(e) => { if (drag.current?.pointerId === e.pointerId) finish(e, true); }}
      >
        <div className="slider-track" ref={trackRef}>
          {softLimit < 1 && (
            <>
              {bipolar && <div className="slider-zone" style={{ left: 0, width: `${softPctLo}%` }} />}
              <div className="slider-zone" style={{ left: `${softPctHi}%`, right: 0 }} />
            </>
          )}
          {bipolar && <div className="slider-center" />}
          <div className="slider-fill" style={{ left: `${Math.min(zero, pct)}%`, width: `${Math.abs(pct - zero)}%` }} />
          <div
            className="slider-thumb"
            style={{ left: `${pct}%` }}
            role="slider"
            tabIndex={disabled ? -1 : 0}
            aria-labelledby={`${id}-label`}
            aria-describedby={hint ? `${id}-hint` : undefined}
            aria-valuemin={min}
            aria-valuemax={1}
            aria-valuenow={Math.round(value * 100) / 100}
            aria-valuetext={valueText ?? descriptor}
            aria-disabled={disabled || undefined}
            onKeyDown={onKeyDown}
          />
        </div>
      </div>
      {hint && <div id={`${id}-hint`} className="slider-hint">{hint}</div>}
    </div>
  );
}
