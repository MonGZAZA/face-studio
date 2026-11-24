/** Lightweight toast queue: one visible at a time, auto-dismiss, de-duplicated. */
import { useCallback, useEffect, useRef, useState } from 'react';
import { tr } from '../i18n';

export interface ToastItem { id: number; text: string; tone: 'info' | 'limit' | 'success' }

export function useToasts(durationMs = 2600) {
  const [toast, setToast] = useState<ToastItem | null>(null);
  const timer = useRef<number | null>(null);
  const seq = useRef(0);

  const show = useCallback((text: string, tone: ToastItem['tone'] = 'info') => {
    setToast((cur) => (cur && cur.text === text ? cur : { id: ++seq.current, text, tone }));
    if (timer.current) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setToast(null), durationMs);
  }, [durationMs]);

  const hide = useCallback(() => {
    if (timer.current) window.clearTimeout(timer.current);
    setToast(null);
  }, []);

  useEffect(() => () => { if (timer.current) window.clearTimeout(timer.current); }, []);
  return { toast, show, hide };
}

export function Toast({ toast, onClose }: { toast: ToastItem | null; onClose(): void }) {
  return (
    <div className="toast-host" aria-live="polite" aria-atomic="true">
      {toast && (
        <button key={toast.id} className={`toast toast-${toast.tone}`} onClick={onClose}>
          <span className="toast-dot" aria-hidden="true" />
          {tr(toast.text)}
        </button>
      )}
    </div>
  );
}
