/**
 * "Analysis" tab: calm, plain-language consultation sheet with interactive 3D
 * measurement highlighting and a collapsed-by-default "Technical & model details"
 * drawer containing all raw research diagnostics.
 */
import { useState } from 'react';
import type { FaceModel } from '../core/types';
import type { Metric } from '../analysis/metrics';
import { metricStatus } from '../analysis/metrics';
import { getLang } from '../i18n';
import { RECOVERY_STAGES } from '../chom/recovery';
import { getPreferredEngine, setPreferredEngine } from '../reconstruct/cgfProduction';

const fmt = (m: Metric, x: number) => (m.unit === '' ? x.toFixed(2) : m.unit === '°' ? `${Math.round(x)}°` : `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(1)} mm`);

export interface RecoveryProps { idx: number; onIdx(i: number): void; note: string; enabled: boolean }
export interface GuidesProps { available: boolean; on: boolean; toggle(): void }

export type ClinicalMeasureId = 'balance' | 'baseWidth' | 'eyeSpacing' | 'bridgeLength' | 'tipProjection';

export interface ClinicalMeasureDef {
  id: ClinicalMeasureId;
  nameEn: string;
  nameTh: string;
  descEn: string;
  descTh: string;
  unit: 'ratio' | 'mm';
  /** Exact 468-vertex mesh indices highlighted when hovered/tapped. */
  vertices: number[];
}

export const CLINICAL_MEASUREMENT_DEFS: readonly ClinicalMeasureDef[] = [
  {
    id: 'balance',
    nameEn: 'Nose-to-Eye Balance',
    nameTh: 'สัดส่วนปีกจมูกต่อหัวตา',
    descEn: 'Nose base width compared to eye spacing',
    descTh: 'ความกว้างปีกจมูกเทียบกับระยะห่างระหว่างหัวตา',
    unit: 'ratio',
    vertices: [129, 358, 133, 362],
  },
  {
    id: 'baseWidth',
    nameEn: 'Nose Base Width',
    nameTh: 'ความกว้างฐานจมูก',
    descEn: 'Outer edge to outer edge of nostrils',
    descTh: 'ระยะจากขอบนอกปีกจมูกซ้ายถึงขวา',
    unit: 'mm',
    vertices: [129, 358],
  },
  {
    id: 'eyeSpacing',
    nameEn: 'Eye Inner Spacing',
    nameTh: 'ระยะห่างหัวตา',
    descEn: 'Corner-to-corner distance between eyes',
    descTh: 'ระยะจากหัวตาซ้ายถึงหัวตาขวา',
    unit: 'mm',
    vertices: [133, 362],
  },
  {
    id: 'bridgeLength',
    nameEn: 'Nose Bridge Length',
    nameTh: 'ความยาวสันจมูก',
    descEn: 'Root between eyes down to nasal tip',
    descTh: 'ระยะจากหว่างคิ้วลงมาถึงปลายจมูก',
    unit: 'mm',
    vertices: [168, 4],
  },
  {
    id: 'tipProjection',
    nameEn: 'Tip Projection',
    nameTh: 'ความโด่งปลายจมูก',
    descEn: 'How far the nasal tip extends forward',
    descTh: 'ระยะที่ปลายจมูกยื่นออกจากฐานจมูก',
    unit: 'mm',
    vertices: [4, 2],
  },
];

export type ClinicalMetricsPayload = NonNullable<FaceModel['stats']['clinicalMetrics']>;

export function buildPlainMeasurements(cm: ClinicalMetricsPayload): Array<ClinicalMeasureDef & { value: string; precision: string }> {
  const bound = `± ${cm.conformalQ90Mm.toFixed(1)} mm`;
  return CLINICAL_MEASUREMENT_DEFS.map((def) => {
    switch (def.id) {
      case 'balance':
        return { ...def, value: (cm.baryRatio ?? cm.alarIcdRatio).toFixed(2), precision: 'ratio' };
      case 'baseWidth':
        return { ...def, value: `${cm.alarWidthMm.toFixed(1)} mm`, precision: bound };
      case 'eyeSpacing':
        return { ...def, value: `${cm.icdMm.toFixed(1)} mm`, precision: bound };
      case 'bridgeLength':
        return { ...def, value: `${cm.nasalLengthMm.toFixed(1)} mm`, precision: bound };
      case 'tipProjection':
        return { ...def, value: `${cm.tipProjectionMm.toFixed(1)} mm`, precision: bound };
    }
  });
}

export function buildClaritySummary(stats: FaceModel['stats'] | undefined, th: boolean): {
  level: 'high' | 'moderate' | 'caution';
  title: string;
  sub: string;
} | null {
  const cm = stats?.clinicalMetrics;
  if (!cm) return null;
  const level = stats?.reliability ?? 'moderate';
  const n = cm.cleanViewsUsed;
  if (level === 'high') {
    return {
      level,
      title: th ? `ความคมชัดการสแกน: สูง · ภาพชัดเจน ${n} จาก 5 มุม` : `Scan clarity: High · ${n} of 5 photos clear`,
      sub: th ? 'มุมมองและแสงเหมาะสมสำหรับการวัดระดับมิลลิเมตร' : 'Lighting and angles are well balanced for reliable measurements.',
    };
  }
  if (level === 'moderate') {
    return {
      level,
      title: th ? `ความคมชัดการสแกน: ปานกลาง · ภาพชัดเจน ${n} จาก 5 มุม` : `Scan clarity: Moderate · ${n} of 5 photos clear`,
      sub: th ? 'สามารถถ่ายมุมที่เบลอหรือใกล้เกินไปใหม่เพื่อความแม่นยำยิ่งขึ้น' : 'Retake closer or blurry angles for tighter millimeter precision.',
    };
  }
  return {
    level,
    title: th ? `ความคมชัดการสแกน: ควรสแกนซ้ำ · ภาพชัดเจน ${n} จาก 5 มุม` : `Scan clarity: Low · ${n} of 5 photos clear`,
    sub: th ? 'แนะนำให้ถ่ายใหม่ในที่มีแสงสม่ำเสมอและถือโทรศัพท์ห่างประมาณช่วงแขน' : 'Retake photos in even light at arm’s length for reliable readings.',
  };
}

function FaceMeasureDiagram({ activeId }: { activeId: ClinicalMeasureId | null }) {
  const accent = 'var(--accent)';
  const muted = 'rgba(99, 97, 91, 0.35)';
  const show = (id: ClinicalMeasureId) => activeId === id;
  return (
    <svg viewBox="0 0 80 94" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <ellipse cx="40" cy="47" rx="28" ry="37" stroke={muted} />
      <path d="M23 39 Q29 35 34 39" stroke={muted} />
      <path d="M46 39 Q51 35 57 39" stroke={muted} />
      <path d="M40 38 L40 56" stroke={show('bridgeLength') ? accent : muted} strokeWidth={show('bridgeLength') ? 2.4 : 1.5} />
      <path d="M32 58 Q40 62 48 58" stroke={muted} />
      {/* Eye inner spacing */}
      <line x1="34" y1="39" x2="46" y2="39" stroke={show('eyeSpacing') || show('balance') ? accent : 'transparent'} strokeWidth="2.2" />
      { (show('eyeSpacing') || show('balance')) && (<><circle cx="34" cy="39" r="2.2" fill={accent} stroke="none" /><circle cx="46" cy="39" r="2.2" fill={accent} stroke="none" /></>) }
      {/* Nose base width */}
      <line x1="31" y1="58" x2="49" y2="58" stroke={show('baseWidth') || show('balance') ? accent : 'transparent'} strokeWidth="2.2" />
      { (show('baseWidth') || show('balance')) && (<><circle cx="31" cy="58" r="2.2" fill={accent} stroke="none" /><circle cx="49" cy="58" r="2.2" fill={accent} stroke="none" /></>) }
      {/* Bridge length endpoints */}
      { show('bridgeLength') && (<><circle cx="40" cy="38" r="2.2" fill={accent} stroke="none" /><circle cx="40" cy="56" r="2.2" fill={accent} stroke="none" /></>) }
      {/* Tip projection */}
      { show('tipProjection') && (<><line x1="40" y1="56" x2="40" y2="63" stroke={accent} strokeWidth="2.4" /><circle cx="40" cy="56" r="2.2" fill={accent} stroke="none" /><circle cx="40" cy="63" r="2.2" fill={accent} stroke="none" /></>) }
    </svg>
  );
}

export function AnalysisPanel({
  before, after, recovery, guides, depthNote, stats, onRetake, onHighlightMeasurement,
}: {
  before: Metric[];
  after: Metric[];
  recovery: RecoveryProps;
  guides: GuidesProps;
  depthNote?: string | null;
  stats?: FaceModel['stats'];
  onRetake?(): void;
  onHighlightMeasurement?(vertices: number[] | null): void;
}) {
  const th = getLang() === 'th';
  const cm = stats?.clinicalMetrics;
  const [activeId, setActiveId] = useState<ClinicalMeasureId | null>(null);
  const activeDef = CLINICAL_MEASUREMENT_DEFS.find((d) => d.id === activeId) ?? null;
  const clarity = buildClaritySummary(stats, th);
  const plainRows = cm ? buildPlainMeasurements(cm) : [];
  const preferredEngine = getPreferredEngine();

  const selectMeasure = (def: ClinicalMeasureDef | null) => {
    setActiveId(def ? def.id : null);
    onHighlightMeasurement?.(def ? def.vertices : null);
  };

  return (
    <div className="analysis">
      {clarity && (
        <section className={`clarity-banner is-${clarity.level}`} aria-label={th ? 'ความคมชัดของการสแกน' : 'Scan clarity'}>
          <div className="clarity-banner__body">
            <span className="clarity-banner__title">
              <span className="clarity-dot" aria-hidden="true" />
              {clarity.title}
            </span>
            <span className="clarity-banner__sub">{clarity.sub}</span>
          </div>
          {onRetake && (
            <button type="button" className="clarity-retake" onClick={onRetake}>
              {th ? 'ถ่ายใหม่' : 'Retake photos'}
            </button>
          )}
        </section>
      )}

      {plainRows.length > 0 && (
        <>
          <div className="measure-diagram">
            <FaceMeasureDiagram activeId={activeId} />
            <div className="measure-diagram__copy">
              <strong>{activeDef ? (th ? activeDef.nameTh : activeDef.nameEn) : (th ? 'การวัดใบหน้า 3 มิติ' : '3D Face Measurements')}</strong>
              <span>
                {activeDef
                  ? (th ? activeDef.descTh : activeDef.descEn)
                  : (th ? 'แตะหรือชี้แต่ละรายการเพื่อไฮไลต์ตำแหน่งบนใบหน้า 3 มิติ' : 'Hover or tap any row to highlight those points on your 3D face.')}
              </span>
            </div>
          </div>

          <ul className="clinical-list" aria-label={th ? 'ค่าการวัดหลัก' : 'Key measurements'}>
            {plainRows.map((row) => {
              const isOn = activeId === row.id;
              return (
                <li key={row.id}>
                  <button
                    type="button"
                    className={`clinical-row${isOn ? ' is-active' : ''}`}
                    aria-pressed={isOn}
                    onMouseEnter={() => selectMeasure(row)}
                    onMouseLeave={() => selectMeasure(null)}
                    onFocus={() => selectMeasure(row)}
                    onBlur={() => selectMeasure(null)}
                    onClick={() => selectMeasure(isOn ? null : row)}
                  >
                    <span className="clinical-row__info">
                      <span className="clinical-row__name">{th ? row.nameTh : row.nameEn}</span>
                      <span className="clinical-row__desc">{th ? row.descTh : row.descEn}</span>
                    </span>
                    <span className="clinical-row__val">
                      <strong>{row.value}</strong>
                      <small>{row.precision}</small>
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        </>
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
                {th ? `ช่วงทั่วไป ${fmt(m, m.range[0])} – ${fmt(m, m.range[1])}` : `Typical ${fmt(m, m.range[0])} – ${fmt(m, m.range[1])}`}
              </p>
            </li>
          );
        })}
      </ul>

      {/* Quiet collapsed-by-default drawer holding all raw ML/research diagnostics */}
      <details className="tech-drawer">
        <summary>
          <span>{th ? 'รายละเอียดทางเทคนิคและโมเดล' : 'Technical & model details'}</span>
          <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M4 6l4 4 4-4" />
          </svg>
        </summary>
        <div className="tech-drawer__body">
          <div className="tech-kv">
            <span>Engine</span>
            <strong>{stats?.engine === 'cgf-net-v10' ? 'CGF-Net v11.2' : 'Baseline (B0)'}</strong>
          </div>
          {cm && (
            <>
              <div className="tech-kv"><span>baryRef ratio</span><strong>{(cm.baryRatio ?? cm.alarIcdRatio).toFixed(4)}</strong></div>
              <div className="tech-kv"><span>PN-Curved studio estimate</span><strong>{cm.pnCurvedRatio.toFixed(4)}</strong></div>
              <div className="tech-kv"><span>LTS clean views</span><strong>{cm.cleanViewsUsed} / 5</strong></div>
              <div className="tech-kv"><span>alpha_null</span><strong>{cm.alphaNull.toFixed(3)}</strong></div>
              <div className="tech-kv"><span>90% conformal interval</span><strong>±{cm.conformalQ90Mm.toFixed(2)} mm</strong></div>
              <div className="tech-kv"><span>RGB normal cue</span><strong>{cm.usedRgbDistiller ? 'Active' : 'Landmark-only'}</strong></div>
              <div className="tech-kv"><span>Inference latency</span><strong>{cm.latencyMs.toFixed(1)} ms</strong></div>
            </>
          )}
          <div className="tech-engine-row">
            <span>{th ? 'เปรียบเทียบโมเดล' : 'Model comparison'}</span>
            <button
              type="button"
              className="clarity-retake"
              onClick={() => {
                setPreferredEngine(preferredEngine === 'baseline' ? 'cgf-net-v10' : 'baseline');
                if (typeof window !== 'undefined') window.location.reload();
              }}
            >
              {preferredEngine === 'baseline'
                ? (th ? 'สลับเป็น CGF-Net v11.2' : 'Switch to CGF-Net v11.2')
                : (th ? 'สลับเป็น Baseline' : 'Switch to Legacy Baseline')}
            </button>
          </div>
        </div>
      </details>
    </div>
  );
}
