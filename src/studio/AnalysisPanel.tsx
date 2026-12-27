/** "Analysis" tab: facial proportions of the original vs the edited face, against typical ranges. */
import type { FaceModel } from '../core/types';
import type { Metric } from '../analysis/metrics';
import { metricStatus } from '../analysis/metrics';
import { getLang } from '../i18n';
import { RECOVERY_STAGES } from '../chom/recovery';

const fmt = (m: Metric, x: number) => (m.unit === '' ? x.toFixed(2) : m.unit === '°' ? `${Math.round(x)}°` : `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(1)} mm`);

export interface RecoveryProps { idx: number; onIdx(i: number): void; note: string; enabled: boolean }

export interface GuidesProps { available: boolean; on: boolean; toggle(): void }

export function AnalysisPanel({ before, after, recovery, guides, depthNote, stats }: { before: Metric[]; after: Metric[]; recovery: RecoveryProps; guides: GuidesProps; depthNote?: string | null; stats?: FaceModel['stats'] }) {
  const th = getLang() === 'th';
  const cm = stats?.clinicalMetrics;
  const rel = stats?.reliability ?? 'moderate';
  return (
    <div className="analysis">
      {cm && (
        <section className="clinical-card" aria-label={th ? 'ค่าการวัด 3 มิติระดับคลินิก' : 'Clinical 3D measurements'}>
          <div className="clinical-card__head">
            <h3>{th ? 'ค่าการวัดจมูก 3 มิติ (CGF-Net v11.2)' : '3D Nasal Measurements (CGF-Net v11.2)'}</h3>
            <span className={`clinical-badge is-${rel}`}>
              {rel === 'high'
                ? (th ? 'ความน่าเชื่อถือสูง' : 'High reliability')
                : rel === 'moderate'
                  ? (th ? 'ความน่าเชื่อถือปานกลาง' : 'Moderate')
                  : (th ? 'ควรสแกนซ้ำ' : 'Caution')}
            </span>
          </div>
          <div className="clinical-grid">
            <div className="clinical-stat"><span>{th ? 'ความกว้างปีกจมูก' : 'Alar width'}</span><strong>{cm.alarWidthMm.toFixed(1)} mm</strong></div>
            <div className="clinical-stat"><span>{th ? 'ระยะหัวตา (ICD)' : 'Inner canthus'}</span><strong>{cm.icdMm.toFixed(1)} mm</strong></div>
            <div className="clinical-stat"><span>{th ? 'อัตราส่วนปีก/หัวตา' : 'Alar/ICD (baryRef)'}</span><strong>{(cm.baryRatio ?? cm.alarIcdRatio).toFixed(2)}</strong></div>
            <div className="clinical-stat"><span>{th ? 'อัตราส่วนโค้ง PN*' : 'PN-Curved (studio)'}</span><strong>{cm.pnCurvedRatio.toFixed(2)}</strong></div>
            <div className="clinical-stat"><span>{th ? 'ความยาวจมูก' : 'Nasal length'}</span><strong>{cm.nasalLengthMm.toFixed(1)} mm</strong></div>
            <div className="clinical-stat"><span>{th ? 'ความโด่งปลาย' : 'Tip projection'}</span><strong>{cm.tipProjectionMm.toFixed(1)} mm</strong></div>
            <div className="clinical-stat"><span>{th ? 'ช่วงความเชื่อมั่น 90%' : '90% bound'}</span><strong>±{cm.conformalQ90Mm.toFixed(1)} mm</strong></div>
          </div>
          <p className="metric-note">
            {th
              ? `ใช้มุมมองสะอาด ${cm.cleanViewsUsed}/5 ภาพ${cm.usedRgbDistiller ? ' · RGB normal cue' : ''} · ประมวลผล ${cm.latencyMs.toFixed(0)} ms · แนวทางสำหรับปรึกษาแพทย์`
              : `${cm.cleanViewsUsed}/5 clean views used${cm.usedRgbDistiller ? ' · RGB normal cue' : ''} · ${cm.latencyMs.toFixed(0)} ms · Guidance for consultation`}
          </p>
        </section>
      )}
      <button type="button" className={`guides-toggle${guides.on ? ' is-on' : ''}`} onClick={guides.toggle} disabled={!guides.available} aria-pressed={guides.on}>
        <span>{th ? (guides.on ? 'ซ่อนเส้นแนวสัดส่วน' : 'แสดงเส้นแนวสัดส่วนบนรูป') : guides.on ? 'Hide proportion guides' : 'Show proportion guides on the photo'}</span>
        <small>{guides.available ? (th ? 'สัดส่วน 3 ส่วน · 5 ส่วน · จมูก · ปาก ตามการปรับล่าสุด' : 'Thirds, fifths, nose and mouth, following your edits') : (th ? 'ต้องใช้รูปถ่าย (สแกนหรืออัปโหลด)' : 'Needs a photo (scan or upload)')}</small>
      </button>
      <section className="recovery" aria-label={th ? 'ดูการฟื้นตัว' : 'Recovery preview'}>
        <div className="chom-section-head"><h3>{th ? 'ดูการฟื้นตัว' : 'Recovery preview'}</h3></div>
        <div className="recovery-stages" role="radiogroup">
          {RECOVERY_STAGES.map((s, i) => (
            <button key={s.day} type="button" role="radio" aria-checked={i === recovery.idx} disabled={!recovery.enabled}
              className={`recovery-stage${i === recovery.idx ? ' is-on' : ''}`} onClick={() => recovery.onIdx(i)}>
              {th ? s.th : s.en}
            </button>
          ))}
        </div>
        <p className="recovery-note">{recovery.note}</p>
        <p className="metric-note">{th ? 'ภาพจำลองอาการบวมโดยทั่วไป การฟื้นตัวจริงแตกต่างตามบุคคล เทคนิค และการดูแลหลังทำ' : 'Typical swelling, for illustration. Real recovery varies with the person, technique and aftercare.'}</p>
      </section>
      <p className="panel-intro">
        {th
          ? 'สัดส่วนใบหน้าเทียบกับช่วงอ้างอิงที่ใช้ในการปรึกษาศัลยกรรม ค่าอ้างอิงแตกต่างตามเชื้อชาติและเพศ ใช้เป็นแนวทาง ไม่ใช่เป้าหมาย'
          : 'Your proportions compared with reference ranges used in aesthetic consultations. References vary by ethnicity and sex: a guide, not a target.'}
      </p>
      {depthNote && (
        <details className="chom-note depth-note">
          <summary><strong>{th ? 'ค่าด้านข้างและความกว้างเป็นค่าประมาณ แตะเพื่อดูเหตุผล' : 'Side-profile and width values are estimates. Tap to see why.'}</strong></summary>
          <p className="metric-note" role="note">{depthNote}</p>
        </details>
      )}
      <ul className="metrics">
        {after.map((m, i) => {
          const b = before[i];
          const st = metricStatus(m);
          // Bar spans the reference range with 60% margin either side.
          const span = m.range[1] - m.range[0];
          const lo = m.range[0] - 0.6 * span, hi = m.range[1] + 0.6 * span;
          const pos = (x: number) => `${Math.min(100, Math.max(0, ((x - lo) / (hi - lo)) * 100))}%`;
          const changed = Math.abs(m.value - b.value) > (m.unit === '' ? 0.005 : 0.3);
          return (
            <li key={m.id} className={`metric is-${st}`}>
              <div className="metric-head">
                <span className="metric-name">{th ? m.th : m.en}{m.approx && <small> · {th ? 'โดยประมาณ เทียบกับใบหน้าเฉลี่ย' : 'approx., calibrated to an average face'}</small>}</span>
                <span className="metric-value">
                  {changed && <span className="metric-before">{fmt(m, b.value)} → </span>}
                  {fmt(m, m.value)}
                </span>
              </div>
              <div className="metric-bar" aria-hidden="true">
                <span className="metric-range" style={{ left: pos(m.range[0]), width: `calc(${pos(m.range[1])} - ${pos(m.range[0])})` }} />
                {changed && <span className="metric-dot is-before" style={{ left: pos(b.value) }} />}
                <span className="metric-dot" style={{ left: pos(m.value) }} />
              </div>
              <p className="metric-note">
                <span className={`metric-chip is-${st}`}>
                  {st === 'in' ? (th ? 'อยู่ในช่วงทั่วไป' : 'Typical range') : st === 'low' ? (th ? 'ต่ำกว่าช่วงทั่วไป' : 'Below typical') : (th ? 'สูงกว่าช่วงทั่วไป' : 'Above typical')}
                </span>
                {th ? m.noteTh : m.noteEn}
              </p>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
