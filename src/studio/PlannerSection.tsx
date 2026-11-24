/** "Plan by procedure": pick a procedure, then a technique, to preview its typical result. */
import { useState } from 'react';
import type { EditParams } from '../core/types';
import { PLANNER, type Technique } from '../chom/techniques';
import { getLang } from '../i18n';

export function PlannerSection({ params, onApply, compareIds, onToggleCompare, onCompare }: {
  params: EditParams; onApply(t: Technique): void;
  compareIds: string[]; onToggleCompare(t: Technique): void; onCompare(): void;
}) {
  const th = getLang() === 'th';
  const [procId, setProcId] = useState(PLANNER[0].id);
  const proc = PLANNER.find((p) => p.id === procId) ?? PLANNER[0];
  const isOn = (t: Technique) => Object.entries(t.params).every(([k, v]) => Math.abs((params[k] ?? 0) - v) <= 0.02);
  return (
    <section className="chom-section planner" aria-label={th ? 'วางแผนตามหัตถการ' : 'Plan by procedure'}>
      <div className="chom-section-head"><h3>{th ? 'วางแผนตามหัตถการ' : 'Plan by procedure'}</h3></div>
      <div className="planner-procs" role="tablist">
        {PLANNER.map((p) => (
          <button key={p.id} type="button" role="tab" aria-selected={p.id === procId}
            className={`planner-proc${p.id === procId ? ' is-on' : ''}`} onClick={() => setProcId(p.id)}>
            {th ? p.th : p.en}
          </button>
        ))}
      </div>
      <ul className="planner-techs">
        {proc.techniques.map((t) => {
          const on = isOn(t);
          return (
            <li key={t.id} className="planner-tech-row">
              <button type="button" className={`planner-cmp${compareIds.includes(t.id) ? ' is-on' : ''}`}
                onClick={() => onToggleCompare(t)} aria-pressed={compareIds.includes(t.id)}
                aria-label={th ? `เปรียบเทียบ ${t.th}` : `Compare ${t.en}`}>
                {compareIds.includes(t.id) ? (compareIds.indexOf(t.id) === 0 ? 'A' : 'B') : (th ? 'เทียบ' : 'Compare')}
              </button>
              <button type="button" className={`planner-tech${on ? ' is-on' : ''}`} onClick={() => onApply(t)} aria-pressed={on}>
                <span className="planner-tech-name">{th ? t.th : t.en}</span>
                <span className="planner-tech-facts">
                  <span>{th ? 'พักฟื้น' : 'Downtime'}: {th ? t.downtimeTh : t.downtimeEn}</span>
                  <span>{th ? 'อยู่ได้' : 'Lasts'}: {th ? t.lastsTh : t.lastsEn}</span>
                </span>
                <span className="planner-tech-note">{th ? t.noteTh : t.noteEn}</span>
              </button>
            </li>
          );
        })}
      </ul>
      {compareIds.length > 0 && (
        <button type="button" className="btn btn-primary planner-compare-go" disabled={compareIds.length < 2} onClick={onCompare}>
          {compareIds.length < 2
            ? (th ? 'เลือกอีก 1 เทคนิคเพื่อเปรียบเทียบ' : 'Pick one more technique to compare')
            : (th ? 'เปรียบเทียบ A กับ B แบบเคียงข้าง' : 'Compare A and B side by side')}
        </button>
      )}
    </section>
  );
}
