/** First screen: calm editorial clarity, two unmistakable actions, local privacy guarantee. */
import { useRef } from 'react';
import { IconCamera, IconClose, IconLock, IconUpload } from '../ui/icons';
import { tr, useLang } from '../i18n';
import { LangSwitch } from '../ui/LangSwitch';
import { publicUrl } from '../basePath';
import { forgetEverythingSaved } from '../chom/forget';

export interface WelcomeScreenProps {
  error?: string;
  onScan(): void;
  onUpload(files: File[]): void;
  onSample(): void;
  onDismissError(): void;
}

export function WelcomeScreen({ error, onScan, onUpload, onSample, onDismissError }: WelcomeScreenProps) {
  const fileRef = useRef<HTMLInputElement>(null);
  const lang = useLang();
  const th = lang === 'th';

  return (
    <main className="welcome screen-enter">
      <LangSwitch className="welcome-lang" />

      <button type="button" className="welcome-visual" onClick={onSample} aria-label={tr('Try with a sample face')}>
        <img src={publicUrl('demo/demo-face-2.jpg')} alt="" />
        <span className="wv-caption">
          {th ? 'ใบหน้าตัวอย่าง · แตะเพื่อลอง' : 'Sample studio portrait · tap to preview'}
        </span>
      </button>

      <header className="welcome-brand">
        <span className="welcome-eyebrow">{th ? 'โฉม · สตูดิโอใบหน้า' : 'CHOM Face Studio'}</span>
        <h1 className="welcome-title">
          {th ? 'วิเคราะห์ใบหน้า 3 มิติ' : '3D Face Studio'}
        </h1>
      </header>

      <section className="welcome-hero">
        <p className="welcome-lede">
          {th ? 'สร้างโมเดลใบหน้า 3 มิติจากภาพ 5 มุม' : 'Create your 3D face model in 5 photos'}
        </p>
        <p className="welcome-sub">
          {th
            ? 'ถ่ายจากกล้องหรืออัปโหลดภาพถ่าย 5 มุมเพื่อสร้างโมเดล 3 มิติที่แม่นยำและดูค่าการวัดได้ทันที'
            : 'Processed 100% privately on your device—photos never leave your browser.'}
        </p>
        <ol className="welcome-steps" aria-label={tr('How it works')}>
          <li><span className="step-num">1</span><span>{th ? 'ถ่าย 5 มุม' : '5 Angles'}</span></li>
          <li aria-hidden="true" className="step-line" />
          <li><span className="step-num">2</span><span>{th ? 'ดูโมเดล 3D' : '3D Model'}</span></li>
          <li aria-hidden="true" className="step-line" />
          <li><span className="step-num">3</span><span>{th ? 'วัดสัดส่วน' : 'Measurements'}</span></li>
        </ol>
      </section>

      {error && (
        <div className="banner banner-error" role="alert">
          <span>{tr(error)}</span>
          <button className="icon-btn icon-btn-sm" onClick={onDismissError} aria-label={tr('Dismiss')}>
            <IconClose size={18} />
          </button>
        </div>
      )}

      <section className="welcome-actions">
        <button className="btn btn-primary btn-xl" onClick={onScan} autoFocus>
          <IconCamera size={20} />
          {th ? 'ใช้กล้องถ่าย' : 'Use Camera'}
        </button>
        <button className="btn btn-secondary btn-lg" onClick={() => fileRef.current?.click()}>
          <IconUpload size={19} />
          {th ? 'อัปโหลด 5 ภาพ' : 'Upload 5 Photos'}
        </button>
        <input
          ref={fileRef}
          type="file"
          accept="image/*"
          multiple
          hidden
          onChange={(e) => {
            const list = e.target.files ? Array.from(e.target.files).slice(0, 5) : [];
            e.target.value = '';
            if (list.length > 0) onUpload(list);
          }}
        />
        <button className="btn-link" onClick={onSample}>
          {th ? 'ลองใช้ใบหน้าตัวอย่าง' : 'Try with a sample face'}
        </button>
        <p className="privacy-note">
          <IconLock size={14} />
          {th ? 'ประมวลผลบนเครื่องของคุณเท่านั้น ไม่มีการอัปโหลดภาพ' : '100% local in your browser. Zero uploads.'}
        </p>
        <button
          type="button"
          className="btn-link"
          onClick={() => {
            if (!window.confirm(tr('Delete everything this app saved on this device (your consent, saved looks and settings)? Your face is never stored. The page will reload.'))) return;
            forgetEverythingSaved();
            window.location.reload();
          }}
        >
          {th ? 'ลบข้อมูลที่บันทึกไว้บนเครื่องนี้' : 'Delete saved data'}
        </button>
        <p className="disclaimer-note">
          {tr('A visual simulation, not a medical prediction. Real results depend on your anatomy. Always consult a licensed surgeon.')}
        </p>
      </section>
    </main>
  );
}
