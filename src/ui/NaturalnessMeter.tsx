/** Compact ring gauge for the 0..100 naturalness score. Colour bands: >75 good, 55..75 caution, <55 warn. */
import { naturalnessBand } from '../studio/descriptors';
import { tr } from '../i18n';

export function NaturalnessMeter({ value, limitsOn, onClick, expanded }: { value: number; limitsOn: boolean; onClick(): void; expanded: boolean }) {
  const v = Math.max(0, Math.min(100, Math.round(value)));
  const band = naturalnessBand(v);
  const r = 13;
  const c = 2 * Math.PI * r;
  return (
    <button
      className={`meter meter-${band}`}
      onClick={onClick}
      aria-expanded={expanded}
      aria-label={`Naturalness ${v} out of 100. Natural limits ${limitsOn ? 'on' : 'off'}. Tap for details.`}
    >
      <svg width="32" height="32" viewBox="0 0 32 32" aria-hidden="true">
        <circle cx="16" cy="16" r={r} className="meter-bg" />
        <circle cx="16" cy="16" r={r} className="meter-fg" strokeDasharray={`${(c * v) / 100} ${c}`} transform="rotate(-90 16 16)" />
      </svg>
      <span className="meter-text">
        <span className="meter-num">{v}</span>
        <span className="meter-label">{tr(band === 'good' ? 'Natural' : band === 'caution' ? 'Bold' : 'Unrealistic')}</span>
      </span>
      {!limitsOn && <span className="meter-off" aria-hidden="true">limits off</span>}
    </button>
  );
}
