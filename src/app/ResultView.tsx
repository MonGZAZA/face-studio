/**
 * Stage C — Edge-to-Edge Gallery 3D Result View.
 * - Full-viewport `SculptureStage` (Plaster / Photo / Wire).
 * - Interactive on-model pins & live 3D caliper line.
 * - Floating 4-tab bottom dock (`Balance · Nose Width · Bridge & Tip · Quality`).
 * - Single compact plain-English readout card above the dock (zero spreadsheet sidebar!).
 * - Unobtrusive corner `<>` button opening the hidden `Raw Data` drawer.
 */
import { useState } from 'react';
import type { FaceModel } from '../core/types';
import type { Lang } from '../i18n';
import type { EngineMode } from '../reconstruct/cgfProduction';
import { computeMetrics } from '../analysis/metrics';
import { downloadText, faceMeasurementsJson, faceMeshPly } from '../studio/meshExport';
import { SculptureStage, type SurfaceMode } from './SculptureStage';
import {
  balanceScalePercent,
  caliperForTab,
  cameraForTab,
  type ExploreTabId,
  type PortraitMetrics,
} from './measurements';

const EXPLORE_TABS: readonly { id: ExploreTabId; en: string; th: string }[] = [
  { id: 'balance', en: 'Balance', th: 'สัดส่วน' },
  { id: 'width', en: 'Nose Width', th: 'ความกว้างจมูก' },
  { id: 'profile', en: 'Bridge & Tip', th: 'สันและปลายจมูก' },
  { id: 'quality', en: 'Quality', th: 'ความคมชัด' },
];

export function ResultView({
  lang,
  model,
  metrics,
  engineMode,
  onSetLang,
  onSwitchEngine,
  onNewScan,
  onRetake,
}: {
  lang: Lang;
  model: FaceModel;
  metrics: PortraitMetrics;
  engineMode: EngineMode;
  onSetLang(l: Lang): void;
  onSwitchEngine(mode: EngineMode): void;
  onNewScan(): void;
  onRetake(): void;
}) {
  const th = lang === 'th';
  const [surface, setSurface] = useState<SurfaceMode>('plaster');
  const [activeTab, setActiveTab] = useState<ExploreTabId>('balance');
  const [rawOpen, setRawOpen] = useState(false);

  const caliper = caliperForTab(activeTab, metrics);
  const cameraPreset = cameraForTab(activeTab);
  const cm = model.stats.clinicalMetrics;

  const handleExportPly = () => {
    downloadText(faceMeshPly(model.positions, model.triangles), 'face-studio-mesh.ply', 'application/octet-stream');
  };
  const handleExportJson = () => {
    downloadText(faceMeasurementsJson(model, computeMetrics(model.positions)), 'face-studio-measurements.json', 'application/json');
  };

  return (
    <div className="fs-screen result-screen">
      {/* Edge-to-edge 3D sculpted portrait */}
      <SculptureStage
        model={model}
        surface={surface}
        cameraPreset={cameraPreset}
        activeTab={activeTab}
        caliper={caliper}
        th={th}
        onSelectPin={(id) => setActiveTab(id)}
      />

      {/* Minimal floating top chrome */}
      <header className="top-bar is-floating">
        <span className="wordmark">face studio</span>

        <div className="surface-toggle" role="group" aria-label={th ? 'พื้นผิว 3 มิติ' : 'Surface style'}>
          {([
            ['plaster', th ? 'ปูนปลาสเตอร์' : 'Plaster'],
            ['photo', th ? 'ภาพจริง' : 'Photo'],
            ['wire', th ? 'โครงตาข่าย' : 'Wire'],
          ] as const).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={surface === id ? 'is-on' : ''}
              aria-pressed={surface === id}
              onClick={() => setSurface(id)}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="top-bar__actions">
          <div className="lang-pill" role="group" aria-label="Language">
            <button type="button" className={lang === 'th' ? 'is-on' : ''} onClick={() => onSetLang('th')}>ไทย</button>
            <button type="button" className={lang === 'en' ? 'is-on' : ''} onClick={() => onSetLang('en')}>EN</button>
          </div>
          <button
            type="button"
            className="bar-icon-btn"
            onClick={() => setRawOpen(true)}
            aria-label={th ? 'ข้อมูลสำหรับนักพัฒนา' : 'Developer & raw data'}
            title={th ? 'ข้อมูลสำหรับนักพัฒนา' : 'Raw data'}
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <polyline points="8 7 3 12 8 17" />
              <polyline points="16 7 21 12 16 17" />
            </svg>
          </button>
          <button type="button" className="bar-chip" onClick={onNewScan}>
            {th ? 'สแกนใหม่' : 'New scan'}
          </button>
        </div>
      </header>

      {/* Single compact floating readout card + 4-tab bottom dock */}
      <div className="result-dock-wrap">
        <article className="readout-card" aria-live="polite">
          {activeTab === 'balance' && (
            <>
              <div className="readout-card__head">
                <div>
                  <span className="readout-card__kicker">{th ? 'สัดส่วนหลัก' : 'Proportion balance'}</span>
                  <h2 className="readout-card__title">
                    {th ? 'ความกว้างจมูกเทียบหัวตา' : 'Nose width vs. inner eyes'}
                  </h2>
                </div>
                <strong className="readout-card__num">{metrics.balanceRatio.toFixed(2)}×</strong>
              </div>
              <div className="balance-scale" aria-hidden="true">
                <span className="balance-scale__band" />
                <span className="balance-scale__pin" style={{ left: `${balanceScalePercent(metrics.balanceRatio)}%` }} />
              </div>
              <p className="readout-card__desc">
                {metrics.balanceRatio >= 0.9 && metrics.balanceRatio <= 1.2
                  ? (th ? 'อยู่ในช่วงสมดุลทั่วไป (0.90–1.20×) — ฐานจมูกใกล้เคียงกับระยะห่างระหว่างหัวตา' : 'Inside the balanced range (0.90–1.20×) — nose base closely matches inner eye spacing.')
                  : metrics.balanceRatio < 0.9
                    ? (th ? 'ฐานจมูกค่อนข้างเรียวเมื่อเทียบกับระยะห่างระหว่างหัวตา' : 'Slightly narrower nose base relative to your inner eye spacing.')
                    : (th ? 'ฐานจมูกค่อนข้างกว้างกว่าเล็กน้อยเมื่อเทียบกับระยะห่างระหว่างหัวตา' : 'Slightly wider nose base relative to your inner eye spacing.')}
              </p>
            </>
          )}

          {activeTab === 'width' && (
            <>
              <div className="readout-card__head">
                <div>
                  <span className="readout-card__kicker">{th ? 'มุมมองด้านหน้า' : 'Front measurement'}</span>
                  <h2 className="readout-card__title">{th ? 'ความกว้างฐานจมูก' : 'Nose base width'}</h2>
                </div>
                <strong className="readout-card__num">{metrics.noseWidthMm.toFixed(1)} mm</strong>
              </div>
              <p className="readout-card__desc">
                {th
                  ? `วัดจากขอบนอกปีกจมูกซ้ายถึงขวา (ระยะหัวตา ${metrics.innerEyeMm.toFixed(1)} mm)`
                  : `Outer nostril flare to flare. Inner eye spacing measures ${metrics.innerEyeMm.toFixed(1)} mm.`}
                {metrics.rangeMm !== null && ` (±${metrics.rangeMm.toFixed(1)} mm)`}
              </p>
            </>
          )}

          {activeTab === 'profile' && (
            <>
              <div className="readout-card__head">
                <div>
                  <span className="readout-card__kicker">{th ? 'มุมมองด้านข้าง' : 'Side profile'}</span>
                  <h2 className="readout-card__title">{th ? 'ความยาวสันและความโด่งปลายจมูก' : 'Bridge length & tip projection'}</h2>
                </div>
                <div className="readout-card__pair">
                  <span><small>{th ? 'สัน' : 'Bridge'}</small> <strong>{metrics.bridgeLengthMm.toFixed(1)} mm</strong></span>
                  <span><small>{th ? 'ปลาย' : 'Tip'}</small> <strong>{metrics.tipProjectionMm.toFixed(1)} mm</strong></span>
                </div>
              </div>
              <p className="readout-card__desc">
                {th
                  ? 'กล้องหมุนไปมุมด้านข้างโดยอัตโนมัติ เพื่อให้เห็นความยาวสันและระยะที่ปลายจมูกยื่นชัดเจน'
                  : 'Rotated smoothly to the side profile so you can inspect bridge length and forward tip projection.'}
              </p>
            </>
          )}

          {activeTab === 'quality' && (
            <>
              <div className="readout-card__head">
                <div>
                  <span className="readout-card__kicker">{th ? 'คุณภาพการสแกน' : 'Capture quality'}</span>
                  <h2 className="readout-card__title">
                    {metrics.qualityLevel === 'high'
                      ? (th ? `คมชัดสูง · ยืนยัน ${metrics.anglesConfirmed}/5 มุม` : `Sharp scan · ${metrics.anglesConfirmed} of 5 angles confirmed`)
                      : metrics.qualityLevel === 'moderate'
                        ? (th ? `ความคมชัดปานกลาง · ${metrics.anglesConfirmed}/5 มุม` : `Good scan · ${metrics.anglesConfirmed} of 5 angles`)
                        : (th ? `มุมมองจำกัด · ${metrics.anglesConfirmed}/5 มุม` : `Limited view · ${metrics.anglesConfirmed} of 5 angles`)}
                  </h2>
                </div>
                <button type="button" className="btn-quiet-pill is-compact" onClick={onRetake}>
                  {th ? 'ถ่ายใหม่' : 'Retake'}
                </button>
              </div>
              <p className="readout-card__desc">
                {th
                  ? 'ใช้รูปถ่าย 5 มุมในที่แสงสม่ำเสมอระยะช่วงแขนเพื่อผลลัพธ์ 3 มิติที่แม่นยำที่สุด ผลลัพธ์นี้เป็นภาพจำลองเพื่อการศึกษา ไม่ใช่การวินิจฉัยทางการแพทย์'
                  : 'Five evenly lit angles at arm’s length yield the most accurate 3D shape. For visual exploration only — not a medical measurement.'}
              </p>
            </>
          )}
        </article>

        <nav className="bottom-dock" aria-label={th ? 'เลือกมุมมองและการวัด' : 'Explore measurements'}>
          {EXPLORE_TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              className={`bottom-dock__btn${activeTab === t.id ? ' is-on' : ''}`}
              aria-pressed={activeTab === t.id}
              onClick={() => setActiveTab(t.id)}
            >
              {th ? t.th : t.en}
            </button>
          ))}
        </nav>
      </div>

      {/* Unobtrusive Developer / Raw Data Drawer (100% hidden during normal consumer use) */}
      {rawOpen && (
        <div className="drawer-backdrop" role="dialog" aria-modal="true" aria-label="Developer & raw data" onClick={() => setRawOpen(false)}>
          <aside className="raw-drawer" onClick={(e) => e.stopPropagation()}>
            <div className="raw-drawer__head">
              <h3>{th ? 'ข้อมูลทางเทคนิคและนักพัฒนา' : 'Developer / Raw Data'}</h3>
              <button type="button" className="bar-icon-btn" onClick={() => setRawOpen(false)} aria-label="Close">×</button>
            </div>
            <div className="raw-drawer__list">
              <div className="raw-kv"><span>Engine</span><strong>{model.stats.engine === 'cgf-net-v10' ? 'CGF-Net v11.2' : 'Baseline (B0)'}</strong></div>
              <div className="raw-kv"><span>Source</span><strong>{model.source}</strong></div>
              <div className="raw-kv"><span>Views used</span><strong>{model.stats.viewsUsed}</strong></div>
              <div className="raw-kv"><span>Mean residual</span><strong>{model.stats.meanResidualCm.toFixed(4)} cm</strong></div>
              {cm && (
                <>
                  <div className="raw-kv"><span>baryRef</span><strong>{(cm.baryRatio ?? cm.alarIcdRatio).toFixed(4)}</strong></div>
                  <div className="raw-kv"><span>PN-Curved</span><strong>{cm.pnCurvedRatio.toFixed(4)}</strong></div>
                  <div className="raw-kv"><span>LTS clean views</span><strong>{cm.cleanViewsUsed} / 5</strong></div>
                  <div className="raw-kv"><span>alpha_null</span><strong>{cm.alphaNull.toFixed(3)}</strong></div>
                  <div className="raw-kv"><span>PI90 conformal</span><strong>±{cm.conformalQ90Mm.toFixed(2)} mm</strong></div>
                  <div className="raw-kv"><span>RGB distiller</span><strong>{cm.usedRgbDistiller ? 'Active' : 'Landmark-only'}</strong></div>
                  <div className="raw-kv"><span>Latency</span><strong>{cm.latencyMs.toFixed(1)} ms</strong></div>
                </>
              )}
            </div>
            <div className="raw-drawer__actions">
              <button type="button" className="btn-quiet-pill is-compact" onClick={handleExportPly}>Export .PLY</button>
              <button type="button" className="btn-quiet-pill is-compact" onClick={handleExportJson}>Export .JSON</button>
              <button
                type="button"
                className="btn-quiet-pill is-compact"
                onClick={() => onSwitchEngine(engineMode === 'baseline' ? 'cgf-net-v10' : 'baseline')}
              >
                {engineMode === 'baseline' ? 'Switch to CGF-Net v11.2' : 'Switch to Baseline (B0)'}
              </button>
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
