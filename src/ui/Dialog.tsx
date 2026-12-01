/**
 * Modal confirm sheet: slides up on phones, centred card on desktop. Esc / backdrop cancels.
 * Focus moves to Cancel once when it opens, Tab cycles inside the dialog, and focus returns to
 * where it was on close. Callbacks are read through a ref, so parent re-renders (inline arrows)
 * never re-run the open effect or steal focus back.
 */
import { useEffect, useRef, type ReactNode } from 'react';
import { tr, useLang } from '../i18n';

export interface DialogProps {
  open: boolean;
  title: string;
  children?: ReactNode;
  confirmLabel: string;
  cancelLabel?: string;
  tone?: 'default' | 'danger';
  onConfirm(): void;
  onCancel(): void;
}

export function Dialog({ open, title, children, confirmLabel, cancelLabel = 'Cancel', tone = 'default', onConfirm, onCancel }: DialogProps) {
  useLang();
  const cancelRef = useRef<HTMLButtonElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const lastFocus = useRef<Element | null>(null);
  const cancelCb = useRef(onCancel);
  cancelCb.current = onCancel;

  useEffect(() => {
    if (!open) return;
    lastFocus.current = document.activeElement;
    cancelRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      // The dialog is the topmost layer: Escape closes only it (not the tour or popover behind it).
      if (e.key === 'Escape') { e.stopPropagation(); cancelCb.current(); return; }
      if (e.key !== 'Tab' || !boxRef.current) return;
      // Focus trap: cycle between the dialog's buttons.
      const items = [...boxRef.current.querySelectorAll<HTMLElement>('button:not([disabled])')];
      if (items.length === 0) return;
      const first = items[0], last = items[items.length - 1];
      const inside = boxRef.current.contains(document.activeElement);
      if (e.shiftKey && (document.activeElement === first || !inside)) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && (document.activeElement === last || !inside)) { e.preventDefault(); first.focus(); }
    };
    window.addEventListener('keydown', onKey, true); // capture: runs before the other layers' bubble listeners
    return () => {
      window.removeEventListener('keydown', onKey, true);
      (lastFocus.current as HTMLElement | null)?.focus?.();
    };
  }, [open]);

  if (!open) return null;
  return (
    <div className="dialog-backdrop" onPointerDown={(e) => { if (e.target === e.currentTarget) onCancel(); }}>
      <div className="dialog" ref={boxRef} role="alertdialog" aria-modal="true" aria-labelledby="dialog-title">
        <div className="dialog-grip" aria-hidden="true" />
        <h2 id="dialog-title" className="dialog-title">{tr(title)}</h2>
        {children && <div className="dialog-body">{typeof children === 'string' ? tr(children) : children}</div>}
        <div className="dialog-actions">
          <button ref={cancelRef} className="btn btn-ghost" onClick={onCancel}>{tr(cancelLabel)}</button>
          <button className={`btn ${tone === 'danger' ? 'btn-danger' : 'btn-primary'}`} onClick={onConfirm}>{tr(confirmLabel)}</button>
        </div>
      </div>
    </div>
  );
}
