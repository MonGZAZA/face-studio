/**
 * Stage 01 — Editorial Arrival & Mode Selection.
 * Asymmetric magazine split on desktop, clean poster layout on mobile.
 * Minimal top bar · Instrument Serif headline · Drag-and-drop 5-angle photo tray.
 */
import { useRef, useState } from 'react';
import { IconCamera, IconClose, IconLock } from '../ui/icons';
import { tr, useLang } from '../i18n';
import { LangSwitch } from '../ui/LangSwitch';
import { forgetEverythingSaved } from '../chom/forget';

export interface WelcomeScreenProps {
  error?: string;
  onScan(): void;
  onUpload(files: File[]): void;
  onSample(): void;
  onDismissError(): void;
}

function AngleSilhouette({ kind }: { kind: 'front' | 'left' | 'right' | 'up' | 'down' }) {
  const noseOffset = kind === 'left' ? -5 : kind === 'right' ? 5 : 0;
  const eyeShiftY = kind === 'up' ? -3 : kind === 'down' ? 3 : 0;
  return (
    <svg viewBox="0 0 40 44" fill="none" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <ellipse cx="20" cy="22" rx="12" ry="15" />
      <path d={`M ${13 + noseOffset * 0.45} ${19 + eyeShiftY} h 3 M ${24 + noseOffset * 0.45} ${19 + eyeShiftY} h 3`} />
      <path d={`M ${20 + noseOffset * 0.6} ${19 + eyeShiftY} l ${noseOffset * 0.35} 6 h ${noseOffset === 0 ? 2 : -noseOffset * 0.25}`} />
      <path d={`M ${16 + noseOffset * 0.35} ${29 + eyeShiftY * 0.6} q 4 2.2 8 0`} />
    </svg>
  );
}

export function WelcomeScreen({ error, onScan, onUpload, onSample, onDismissError }: WelcomeScreenProps) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const th = useLang() === 'th';

  const handleFiles = (raw: FileList | null) => {
    const list = raw ? Array.from(raw).filter((f) => f.type.startsWith('image/')).slice(0, 5) : [];
    if (list.length > 0) onUpload(list);
  };

  return (
    <div className="arrival screen-enter">
      <header className="atelier-bar">
        <div className="atelier-bar__left">
          <span className="atelier-bar__wordmark">CHOM <span>Face Studio</span></span>
        </div>
        <div className="atelier-bar__steps" aria-label={th ? 'ขั้นตอน' : 'Workflow steps'}>
          <span className="atelier-bar__step is-active">01 {th ? 'บันทึกภาพ' : 'Capture'}</span>
          <span className="atelier-bar__dash" aria-hidden="true" />
          <span className="atelier-bar__step">02 {th ? 'สตูดิโอ 3 มิติ' : '3D Studio'}</span>
        </div>
        <div className="atelier-bar__right">
          <LangSwitch />
        </div>
      </header>

      <main className="arrival-grid">
        <section className="arrival-editorial">
          <span className="arrival-index">{th ? 'สตูดิโอวิเคราะห์สัดส่วนใบหน้า' : 'Facial Proportion Instrument'}</span>
          <h1 className="arrival-headline">
            {th
              ? 'สัดส่วนใบหน้า 3 มิติที่แม่นยำ จากภาพเพียงห้ามุม'
              : 'Precision 3D facial proportions, captured from five angles.'}
          </h1>
          <p className="arrival-lede">
            {th
              ? 'สร้างแบบจำลองใบหน้า 3 มิติแบบผิวปูนปั้นเพื่อตรวจสอบความกว้างฐานจมูก ระยะหัวตา และความโด่งปลายจมูกในหน่วยมิลลิเมตรได้อย่างเข้าใจง่าย'
              : 'Sculpts an interactive matte alabaster model directly in your browser so you can inspect nasal balance, bridge length, and tip projection in millimeters.'}
          </p>

          <div className="arrival-diagram" aria-label={tr('How it works')}>
            <div className="arrival-step">
              <span className="arrival-step__num">01</span>
              <span className="arrival-step__title">{th ? 'ภาพ 5 มุม' : 'Five guided angles'}</span>
              <span className="arrival-step__desc">{th ? 'หน้าตรง ซ้าย ขวา เงย ก้ม' : 'Front, left, right, slight up & down'}</span>
            </div>
            <div className="arrival-step">
              <span className="arrival-step__num">02</span>
              <span className="arrival-step__title">{th ? 'ประติมากรรม 3 มิติ' : 'On-device 3D sculpture'}</span>
              <span className="arrival-step__desc">{th ? 'ประมวลผลทันทีในเครื่องคุณ' : 'Built instantaneously on your device'}</span>
            </div>
            <div className="arrival-step">
              <span className="arrival-step__num">03</span>
              <span className="arrival-step__title">{th ? 'สัดส่วนมิลลิเมตร' : 'Millimeter anatomy'}</span>
              <span className="arrival-step__desc">{th ? 'วัดและชี้ตำแหน่งบนใบหน้าได้' : 'Interactive calipers on the 3D surface'}</span>
            </div>
          </div>

          <p className="arrival-privacy">
            <IconLock size={14} />
            {th ? 'ทำงานบนอุปกรณ์ของคุณ 100% ไม่มีการอัปโหลดรูปภาพ' : 'Runs 100% locally in your browser. Zero uploads.'}
          </p>
        </section>

        <section className="arrival-panel" aria-label={th ? 'เริ่มการสแกน' : 'Start capture'}>
          <span className="arrival-panel__kicker">{th ? '01 · เริ่มต้น' : '01 · Begin session'}</span>

          {error && (
            <div className="banner banner-error" role="alert">
              <span>{tr(error)}</span>
              <button className="icon-btn icon-btn-sm" onClick={onDismissError} aria-label={tr('Dismiss')}>
                <IconClose size={16} />
              </button>
            </div>
          )}

          <button type="button" className="atelier-btn-obsidian" onClick={onScan} autoFocus>
            <IconCamera size={18} />
            {th ? 'เปิดกล้องแนะนำมุม' : 'Open Guided Camera'}
          </button>

          <div className="arrival-divider">{th ? 'หรือ' : 'or'}</div>

          <button
            type="button"
            className={`upload-tray${dragging ? ' is-drag' : ''}`}
            onClick={() => fileRef.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              handleFiles(e.dataTransfer.files);
            }}
          >
            <span className="upload-tray__head">
              <strong>{th ? 'เลือกภาพถ่ายที่มีอยู่ 5 มุม' : 'Select 5 Existing Photos'}</strong>
              <small>{th ? 'ลากวางได้' : 'Drop or browse'}</small>
            </span>
            <span className="angle-silhouettes" aria-hidden="true">
              {([
                ['front', th ? 'ตรง' : 'Front'],
                ['left', th ? 'ซ้าย' : 'Left'],
                ['right', th ? 'ขวา' : 'Right'],
                ['up', th ? 'เงย' : 'Up'],
                ['down', th ? 'ก้ม' : 'Down'],
              ] as const).map(([kind, label]) => (
                <span key={kind} className="angle-sil">
                  <AngleSilhouette kind={kind} />
                  <span>{label}</span>
                </span>
              ))}
            </span>
          </button>
          <input
            ref={fileRef}
            type="file"
            accept="image/*"
            multiple
            hidden
            onChange={(e) => {
              handleFiles(e.target.files);
              e.target.value = '';
            }}
          />

          <div className="arrival-links">
            <button type="button" className="atelier-link" onClick={onSample}>
              {th ? 'ทดลองด้วยใบหน้าตัวอย่าง' : 'Preview with sample portrait'}
            </button>
            <button
              type="button"
              className="atelier-link atelier-link-muted"
              onClick={() => {
                if (!window.confirm(tr('Delete everything this app saved on this device (your consent, saved looks and settings)? Your face is never stored. The page will reload.'))) return;
                forgetEverythingSaved();
                window.location.reload();
              }}
            >
              {th ? 'ล้างข้อมูลบนเครื่อง' : 'Delete saved data'}
            </button>
          </div>

          <p className="arrival-disclaimer">
            {tr('A visual simulation, not a medical prediction. Real results depend on your anatomy. Always consult a licensed surgeon.')}
          </p>
        </section>
      </main>
    </div>
  );
}
