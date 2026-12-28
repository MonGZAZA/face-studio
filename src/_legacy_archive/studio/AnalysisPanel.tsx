/**
 * Stage 03 — Architectural Proportion & Anatomy Dossier.
 * Open editorial typography with crisp 1px horizontal hairlines (zero box soup).
 * Clicking or hovering any measurement row highlights the exact 3D CAD caliper
 * span on the sculpture and rotates the camera to the optimal viewing angle.
 */
import { useState } from 'react';
import type { FaceModel } from '../core/types';
import type { Metric } from '../analysis/metrics';
import { metricStatus } from '../analysis/metrics';
import { getLang } from '../i18n';
import { RECOVERY_STAGES } from '../chom/recovery';
import { getPreferredEngine, setPreferredEngine } from '../reconstruct/cgfProduction';
import type { ViewName } from './featureViews';

const fmt = (m: Metric, x: number) => (m.unit === '' ? x.toFixed(2) : m.unit === '°' ? `${Math.round(x)}°` : `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(1)} mm`);

export interface RecoveryProps { idx: number; onIdx(i: number): void; note: string; enabled: boolean }
export interface GuidesProps { available: boolean; on: boolean; toggle(): void }

export type ClinicalMeasureId = 'balance' | 'baseWidth' | 'eyeSpacing' | 'bridgeLength' | 'tipProjection';

export interface ClinicalMeasureDef {
  id: ClinicalMeasureId;
  index: string;
  nameEn: string;
  nameTh: string;
  descEn: string;
  descTh: string;
  unit: 'ratio' | 'mm';
  optimalView: ViewName;
  /** Exact 468-vertex mesh indices highlighted when hovered/tapped. */
  vertices: number[];
  /** Primary 3D CAD caliper pair [a, b] projected directly over the sculpture. */
  caliper: [number, number];
}

export const CLINICAL_MEASUREMENT_DEFS: readonly ClinicalMeasureDef[] = [
  {
    id: 'balance',
    index: '00',
    nameEn: 'Nose-to-Eye Balance',
    nameTh: 'สัดส่วนปีกจมูกต่อหัวตา',
    descEn: 'Nose base width compared to inner eye spacing',
    descTh: 'ความกว้างฐานจมูกเทียบกับระยะห่างระหว่างหัวตา',
    unit: 'ratio',
    optimalView: 'front',
    vertices: [129, 358, 133, 362],
    caliper: [129, 358],
  },
  {
    id: 'baseWidth',
    index: '01',
    nameEn: 'Nose Base Width',
    nameTh: 'ความกว้างฐานจมูก',
    descEn: 'Outer nostril flare to flare',
    descTh: 'ระยะจากขอบนอกปีกจมูกซ้ายถึงขวา',
    unit: 'mm',
    optimalView: 'front',
    vertices: [129, 358],
    caliper: [129, 358],
  },
  {
    id: 'eyeSpacing',
    index: '02',
    nameEn: 'Inner Eye Spacing',
    nameTh: 'ระยะห่างหัวตา',
    descEn: 'Inner corner to inner corner',
    descTh: 'ระยะจากหัวตาซ้ายถึงหัวตาขวา',
    unit: 'mm',
    optimalView: 'front',
    vertices: [133, 362],
    caliper: [133, 362],
  },
  {
    id: 'bridgeLength',
    index: '03',
    nameEn: 'Nose Bridge Length',
    nameTh: 'ความยาวสันจมูก',
    descEn: 'Nasal root down to tip',
    descTh: 'ระยะจากโคนสันจมูกถึงปลายจมูก',
    unit: 'mm',
    optimalView: 'profile',
    vertices: [168, 4],
    caliper: [168, 4],
  },
  {
    id: 'tipProjection',
    index: '04',
    nameEn: 'Nasal Tip Projection',
    nameTh: 'ความโด่งปลายจมูก',
    descEn: 'Forward extension of tip',
    descTh: 'ระยะที่ปลายจมูกยื่นออกจากฐานจมูก',
    unit: 'mm',
    optimalView: 'profile',
    vertices: [4, 2],
    caliper: [4, 2],
  },
];

export type ClinicalMetricsPayload = NonNullable<FaceModel['stats']['clinicalMetrics']>;

export function buildPlainMeasurements(cm: ClinicalMetricsPayload): Array<ClinicalMeasureDef & { value: string; precision: string }> {
  const bound = `±${cm.conformalQ90Mm.toFixed(1)} mm`;
  return CLINICAL_MEASUREMENT_DEFS.map((def) => {
    switch (def.id) {
      case 'balance':
        return { ...def, value: `${(cm.baryRatio ?? cm.alarIcdRatio).toFixed(2)}×`, precision: 'ratio' };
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
      title: th ? `ความคมชัดสูง · ยืนยัน ${n}/5 มุม` : `High scan clarity · ${n}/5 angles verified`,
      sub: th ? 'มุมมองและแสงเหมาะสมสำหรับการวัดระดับมิลลิเมตร' : 'Balanced lighting and posture across captured angles.',
    };
  }
  if (level === 'moderate') {
    return {
      level,
      title: th ? `ความคมชัดปานกลาง · ยืนยัน ${n}/5 มุม` : `Moderate clarity · ${n}/5 angles verified`,
      sub: th ? 'ถ่ายมุมที่เบลอหรือใกล้เกินไปใหม่เพื่อความแม่นยำยิ่งขึ้น' : 'Retake closer or soft-focus angles for tighter precision.',
    };
  }
  return {
    level,
    title: th ? `ควรสแกนซ้ำ · ยืนยัน ${n}/5 มุม` : `Low clarity · ${n}/5 angles verified`,
    sub: th ? 'แนะนำให้ถ่ายใหม่ในที่มีแสงสม่ำเสมอระยะช่วงแขน' : 'Retake in soft, even light at arm’s length.',
  };
}

export function AnalysisPanel({
  before, after, recovery, guides, depthNote, stats, onRetake, onHighlightMeasurement, onCaliperChange, onSelectView,
}: {
  before: Metric[];
  after: Metric[];
  recovery: RecoveryProps;
  guides: GuidesProps;
  depthNote?: string | null;
  stats?: FaceModel['stats'];
  onRetake?(): void;
  onHighlightMeasurement?(vertices: number[] | null): void;
  onCaliperChange?(span: { a: number; b: number; label: string } | null): void;
  onSelectView?(view: ViewName): void;
}) {
  const th = getLang() === 'th';
  const cm = stats?.clinicalMetrics;
  const [activeId, setActiveId] = useState<ClinicalMeasureId | null>(null);
  const clarity = buildClaritySummary(stats, th);
  const allRows = cm ? buildPlainMeasurements(cm) : [];
  const heroBalance = allRows.find((r) => r.id === 'balance') ?? null;
  const anatomyRows = allRows.filter((r) => r.id !== 'balance');
  const preferredEngine = getPreferredEngine();

  const rawBalance = cm ? (cm.baryRatio ?? cm.alarIcdRatio) : 1;
  const scalePct = Math.max(4, Math.min(96, ((rawBalance - 0.65) / (1.45 - 0.65)) * 100));

  const previewMeasure = (row: (ClinicalMeasureDef & { value: string }) | null) => {
    setActiveId(row ? row.id : null);
    onHighlightMeasurement?.(row ? row.vertices : null);
    onCaliperChange?.(row ? { a: row.caliper[0], b: row.caliper[1], label: row.value } : null);
  };

  const lockMeasure = (row: ClinicalMeasureDef & { value: string }) => {
    const next = activeId === row.id ? null : row;
    previewMeasure(next);
    if (next) onSelectView?.(next.optimalView);
  };

  return (
    <div className="dossier">
      {clarity && (
        <div className={`dossier-clarity is-${clarity.level}`}>
          <div>
            <span className="dossier-clarity__status">
              <span className="dossier-clarity__dot" aria-hidden="true" />
              {clarity.title}
            </span>
            <span className="dossier-clarity__sub">{clarity.sub}</span>
          </div>
          {onRetake && (
            <button type="button" className="atelier-link" onClick={onRetake}>
              {th ? 'ถ่ายใหม่' : 'Retake'}
            </button>
          )}
        </div>
      )}

      {heroBalance && (
        <section className="hero-proportion" aria-label={th ? 'สัดส่วนหลัก' : 'Primary proportion'}>
          <div className="hero-proportion__head">
            <div>
              <span className="hero-proportion__kicker">{th ? 'สัดส่วนหลัก' : 'Primary proportion'}</span>
              <h2 className="hero-proportion__title">{th ? heroBalance.nameTh : heroBalance.nameEn}</h2>
            </div>
            <span className="hero-proportion__val">{heroBalance.value}</span>
          </div>
          <p className="hero-proportion__desc">{th ? heroBalance.descTh : heroBalance.descEn}</p>
          <div className="ratio-scale" aria-hidden="true">
            <span className="ratio-scale__zone" />
            <span className="ratio-scale__mark" style={{ left: `${scalePct}%` }} />
          </div>
          <div className="ratio-scale__ticks" aria-hidden="true">
            <span>0.65×</span>
            <span>{th ? 'สมดุล 0.9–1.2×' : 'Balanced 0.9–1.2×'}</span>
            <span>1.45×</span>
          </div>
        </section>
      )}

      {anatomyRows.length > 0 && (
        <ul className="anatomy-list" aria-label={th ? 'การวัดระยะมิลลิเมตร' : 'Millimeter anatomy measurements'}>
          {anatomyRows.map((row) => {
            const isOn = activeId === row.id;
            return (
              <li key={row.id}>
                <button
                  type="button"
                  className={`anatomy-row${isOn ? ' is-active' : ''}`}
                  aria-pressed={isOn}
                  onMouseEnter={() => previewMeasure(row)}
                  onMouseLeave={() => previewMeasure(null)}
                  onFocus={() => previewMeasure(row)}
                  onBlur={() => previewMeasure(null)}
                  onClick={() => lockMeasure(row)}
                >
                  <span className="anatomy-row__idx">{row.index}</span>
                  <span className="anatomy-row__meta">
                    <span className="anatomy-row__name">{th ? row.nameTh : row.nameEn}</span>
                    <span className="anatomy-row__desc">{th ? row.descTh : row.descEn}</span>
                  </span>
                  <span className="anatomy-row__num">
                    <strong>{row.value}</strong>
                    <small>{row.precision}</small>
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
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
                <span className="metric-name">{th ? m.th : m.en}{m.approx && <small> · {th ? 'โดยประมาณ' : 'approx.'}</small>}</span>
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
                  {st === 'in' ? (th ? 'อยู่ในช่วงทั่วไป' : 'Typical') : st === 'low' ? (th ? 'ต่ำกว่าช่วงทั่วไป' : 'Below') : (th ? 'สูงกว่าช่วงทั่วไป' : 'Above')}
                </span>
                {th ? `ช่วงทั่วไป ${fmt(m, m.range[0])} – ${fmt(m, m.range[1])}` : `Typical ${fmt(m, m.range[0])} – ${fmt(m, m.range[1])}`}
              </p>
            </li>
          );
        })}
      </ul>

      {/* Quiet bottom disclosure housing raw engineering diagnostics */}
      <details className="tech-disclosure">
        <summary>
          <span>{th ? 'ข้อมูลทางเทคนิคและการวินิจฉัยโมเดล' : 'Technical & model diagnostics'}</span>
          <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M4 6l4 4 4-4" />
          </svg>
        </summary>
        <div className="tech-disclosure__body">
          <div className="tech-kv">
            <span>Engine</span>
            <strong>{stats?.engine === 'iris-trial' ? 'Iris perspective trial' : stats?.engine === 'cgf-net-v10' ? 'CGF-Net v11.2' : 'Baseline (B0)'}</strong>
          </div>
          {cm && (
            <>
              <div className="tech-kv"><span>baryRef</span><strong>{(cm.baryRatio ?? cm.alarIcdRatio).toFixed(4)}</strong></div>
              <div className="tech-kv"><span>PN-Curved</span><strong>{cm.pnCurvedRatio.toFixed(4)}</strong></div>
              <div className="tech-kv"><span>LTS clean views</span><strong>{cm.cleanViewsUsed} / 5</strong></div>
              <div className="tech-kv"><span>alpha_null</span><strong>{cm.alphaNull.toFixed(3)}</strong></div>
              <div className="tech-kv"><span>PI90 conformal bound</span><strong>±{cm.conformalQ90Mm.toFixed(2)} mm</strong></div>
              <div className="tech-kv"><span>RGB normal cue</span><strong>{cm.usedRgbDistiller ? 'Active' : 'Landmark-only'}</strong></div>
              <div className="tech-kv"><span>Latency</span><strong>{cm.latencyMs.toFixed(1)} ms</strong></div>
            </>
          )}
          <div className="tech-engine-row">
            <span>{th ? 'เปรียบเทียบโมเดล' : 'Engine comparison'}</span>
            <button
              type="button"
              className="atelier-ghost-btn"
              onClick={() => {
                setPreferredEngine(preferredEngine === 'baseline' ? 'cgf-net-v10' : 'baseline');
                if (typeof window !== 'undefined') window.location.reload();
              }}
            >
              {preferredEngine === 'baseline'
                ? (th ? 'สลับเป็น CGF-Net v11.2' : 'Use CGF-Net v11.2')
                : (th ? 'สลับเป็น Baseline' : 'Compare Legacy Baseline')}
            </button>
          </div>
        </div>
      </details>
    </div>
  );
}
