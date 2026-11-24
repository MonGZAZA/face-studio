/**
 * First-run tour of the studio (4 short steps, shown once per device). Each step highlights a target
 * element with a ring and shows a small card; "Next" can also switch the tab the step talks about.
 */
import { useEffect, useLayoutEffect, useState } from 'react';
import { getLang } from '../i18n';

export interface TourStep { selector: string; en: string; th: string; enBody: string; thBody: string; onEnter?: () => void }

const KEY = 'chom.tour.v1';
export function tourDone(): boolean { try { return localStorage.getItem(KEY) === '1'; } catch { return true; } }
function markDone(): void { try { localStorage.setItem(KEY, '1'); } catch { /* ignore */ } }

export function Tour({ steps, onClose }: { steps: TourStep[]; onClose(): void }) {
  const [i, setI] = useState(0);
  const [rect, setRect] = useState<DOMRect | null>(null);
  const th = getLang() === 'th';
  const step = steps[i];

  useEffect(() => { step?.onEnter?.(); }, [i]); // eslint-disable-line react-hooks/exhaustive-deps
  useLayoutEffect(() => {
    let raf = 0;
    const update = () => {
      const el = document.querySelector(step.selector);
      setRect(el ? el.getBoundingClientRect() : null);
      raf = requestAnimationFrame(update);
    };
    const t = window.setTimeout(update, 60);
    return () => { window.clearTimeout(t); cancelAnimationFrame(raf); };
  }, [step]);

  const finish = () => { markDone(); onClose(); };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { markDone(); onClose(); } };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);
  if (!step) return null;
  const pad = 6;
  const below = rect ? rect.top < window.innerHeight * 0.5 : false;
  return (
    <div className="tour" role="dialog" aria-modal="false" aria-label={th ? 'แนะนำการใช้งาน' : 'Quick tour'}>
      {rect && (
        <span className="tour-ring" aria-hidden="true"
          style={{ left: rect.left - pad, top: rect.top - pad, width: rect.width + pad * 2, height: rect.height + pad * 2 }} />
      )}
      <div className={`tour-card${below ? ' is-below' : ''}`}
        style={rect ? (below ? { top: Math.min(window.innerHeight - 200, rect.bottom + 14) } : { bottom: Math.max(16, window.innerHeight - rect.top + 14) }) : { bottom: 24 }}>
        <span className="tour-count">{i + 1} / {steps.length}</span>
        <strong>{th ? step.th : step.en}</strong>
        <p>{th ? step.thBody : step.enBody}</p>
        <div className="tour-actions">
          <button type="button" className="btn-link" onClick={finish}>{th ? 'ข้าม' : 'Skip'}</button>
          <button type="button" className="chip-btn chip-btn-solid" onClick={() => (i + 1 < steps.length ? setI(i + 1) : finish())}>
            {i + 1 < steps.length ? (th ? 'ถัดไป' : 'Next') : (th ? 'เริ่มใช้งาน' : 'Start')}
          </button>
        </div>
      </div>
    </div>
  );
}
