/** CHOM platform sections inside the Looks tab: saved looks and matching procedures. */
import type { SavedLook } from '../chom/looksStore';
import { NOT_SIMULATED, formatPrice, type ProcedureMatch } from '../chom/procedures';
import { CONSULT_QUESTIONS } from '../chom/consultQuestions';
import { IconClose } from '../ui/icons';
import { getLang, tr } from '../i18n';

export function SavedLooksSection({ looks, canSave, saving, onSave, onApply, onRemove }: {
  looks: SavedLook[];
  canSave: boolean;
  saving: boolean;
  onSave(): void;
  onApply(l: SavedLook): void;
  onRemove(l: SavedLook): void;
}) {
  return (
    <section className="chom-section" aria-label={tr('My looks')}>
      <div className="chom-section-head">
        <h3>{tr('My looks')}</h3>
        <button className="chip-btn chip-btn-solid" onClick={onSave} disabled={!canSave || saving}>
          {saving ? tr('Saving…') : tr('Save this look')}
        </button>
      </div>
      {looks.length === 0 ? (
        <p className="chom-empty">{tr('Save looks to compare them later. They stay on this phone.')}</p>
      ) : (
        <ul className="saved-looks">
          {looks.map((l) => (
            <li key={l.id} className="saved-look">
              <button className="saved-look-main" onClick={() => onApply(l)} aria-label={`Apply ${l.name}`}>
                <img src={l.thumbnail} alt="" />
                <span className="saved-look-name">{l.name}</span>
                <span className="saved-look-meta">{Math.round(l.naturalness)} natural</span>
              </button>
              <button className="saved-look-del" onClick={() => onRemove(l)} aria-label={`Delete ${l.name}`}>
                <IconClose size={14} />
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

const CONTROL_NAMES: Record<string, string> = {
  'eyes.spacing': 'eye spacing', 'lips.width': 'mouth width', 'lips.position': 'mouth height',
};

export function ProceduresSection({ matches, notAchievable, onOpen }: {
  matches: ProcedureMatch[];
  notAchievable: string[];
  onOpen(m: ProcedureMatch): void;
}) {
  return (
    <section className="chom-section" aria-label={tr('Procedures for this look')}>
      <div className="chom-section-head"><h3>{tr('Procedures for this look')}</h3></div>
      {matches.length === 0 ? (
        <p className="chom-empty">{tr('Edit a feature to see which procedures could achieve it.')}</p>
      ) : (
        <ul className="procedures">
          {matches.slice(0, 4).map((m) => (
            <li key={m.procedure.id}>
              <button className="procedure" onClick={() => onOpen(m)}>
                <span className="procedure-name">{getLang() === 'th' ? m.procedure.nameTh : m.procedure.nameEn}</span>
                <span className="procedure-th" lang={getLang() === 'th' ? 'en' : 'th'}>{getLang() === 'th' ? m.procedure.nameEn : m.procedure.nameTh}</span>
                <span className="procedure-meta">
                  {tr(formatPrice(m.procedure))} · {m.procedure.downtimeDays === 0 ? tr('no downtime') : tr('~{n} days downtime', { n: m.procedure.downtimeDays })}
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
      {notAchievable.length > 0 && (
        <p className="chom-note">
          Changes to {notAchievable.map((c) => CONTROL_NAMES[c] ?? c).join(', ')} are hard to achieve with common procedures.
        </p>
      )}
      <p className="chom-note">{tr('Indicative price ranges from CHOM partner clinics where listed. A simulation, not a medical prediction: a licensed surgeon will advise what suits you.')}</p>
      <details className="chom-note">
        <summary>{tr("What this simulation can't show")}</summary>
        <ul>{NOT_SIMULATED.map((n) => <li key={n.name}>{tr(n.name)}: {tr(n.reason)}</li>)}</ul>
      </details>
      <details className="chom-note">
        <summary>{tr('Questions to ask at your consultation')}</summary>
        <ul>{CONSULT_QUESTIONS.map((q) => <li key={q.en}>{getLang() === 'th' ? q.th : q.en}</li>)}</ul>
      </details>
    </section>
  );
}

/** Compact "matching procedure" card at the foot of a feature panel (only when that feature is edited). */
export function FeatureProcedures({ matches, onOpen }: { matches: ProcedureMatch[]; onOpen(m: ProcedureMatch): void }) {
  if (matches.length === 0) return null;
  const th = getLang() === 'th';
  return (
    <div className="feature-procs" aria-label={tr('Procedures for this look')}>
      <span className="feature-procs-title">{th ? 'ทำได้จริงด้วย' : 'Achievable with'}</span>
      {matches.slice(0, 2).map((m) => (
        <button key={m.procedure.id} type="button" className="feature-proc" onClick={() => onOpen(m)}>
          <span>{th ? m.procedure.nameTh : m.procedure.nameEn}</span>
          <small>{tr(formatPrice(m.procedure))}</small>
        </button>
      ))}
    </div>
  );
}
