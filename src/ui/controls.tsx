/** Small shared controls: Switch, HoldButton, Segmented. */
import { useRef, type ReactNode } from 'react';

export function Switch({ checked, onChange, label, id }: { checked: boolean; onChange(v: boolean): void; label: string; id: string }) {
  return (
    <button
      id={id}
      role="switch"
      aria-checked={checked}
      aria-label={label}
      className={`switch${checked ? ' is-on' : ''}`}
      onClick={() => onChange(!checked)}
    >
      <span className="switch-knob" />
    </button>
  );
}

/**
 * Press-and-hold button (Compare). Active while a pointer is down on it, or while Space /
 * Enter is held when focused. Pointer capture keeps it active if the finger slides a little.
 */
export function HoldButton({ onHold, children, className = '', label }: { onHold(active: boolean): void; children: ReactNode; className?: string; label: string }) {
  const held = useRef(false);
  const set = (v: boolean) => {
    if (held.current === v) return;
    held.current = v;
    onHold(v);
  };
  return (
    <button
      className={`hold-btn ${className}`}
      aria-label={label}
      onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); set(true); }}
      onPointerUp={() => set(false)}
      onPointerCancel={() => set(false)}
      onLostPointerCapture={() => set(false)}
      onKeyDown={(e) => { if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) { e.preventDefault(); set(true); } }}
      onKeyUp={(e) => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); set(false); } }}
      onBlur={() => set(false)}
      onContextMenu={(e) => e.preventDefault()}
    >
      {children}
    </button>
  );
}

export function Segmented<T extends string>({ value, options, onChange, label }: {
  value: T; options: { value: T; label: string; icon?: ReactNode; disabled?: boolean }[]; onChange(v: T): void; label: string;
}) {
  return (
    <div className="segmented" role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.value}
          role="radio"
          aria-checked={value === o.value}
          disabled={o.disabled}
          className={`segmented-opt${value === o.value ? ' is-on' : ''}`}
          onClick={() => onChange(o.value)}
        >
          {o.icon}
          <span>{o.label}</span>
        </button>
      ))}
    </div>
  );
}
