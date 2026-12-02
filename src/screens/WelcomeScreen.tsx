/** First screen: brand, one-line promise, one obvious primary action. */
import { useRef } from 'react';
import { ChomMark, IconCamera, IconClose, IconLock, IconUpload } from '../ui/icons';
import { tr, useLang } from '../i18n';
import { LangSwitch } from '../ui/LangSwitch';
import { publicUrl } from '../basePath';
import { forgetEverythingSaved } from '../chom/forget';

export interface WelcomeScreenProps {
  error?: string;
  onScan(): void;
  onUpload(file: File): void;
  onSample(): void;
  onDismissError(): void;
}

export function WelcomeScreen({ error, onScan, onUpload, onSample, onDismissError }: WelcomeScreenProps) {
  const fileRef = useRef<HTMLInputElement>(null);
  const lang = useLang();
  const sub = (th: string) => (lang === 'th' ? null : <small lang="th">{th}</small>);
  return (
    <main className="welcome screen-enter">
      <div className="welcome-glow" aria-hidden="true" />
      <LangSwitch className="welcome-lang" />
      {/* Desktop hero visual (hidden on phones): the demo face with a scanning sweep. */}
      <button type="button" className="welcome-visual" onClick={onSample} aria-label={tr('Try with a sample face')}>
        <img src={publicUrl('demo/demo-face-2.jpg')} alt="" />
        <span className="wv-sweep" aria-hidden="true" />
        <span className="wv-chip wv-chip-a">{lang === 'th' ? 'ความเป็นธรรมชาติ 97' : 'Naturalness 97'}</span>
        <span className="wv-chip wv-chip-b">{lang === 'th' ? 'เสริมจมูก · Open Recon' : 'Rhinoplasty · Open Recon'}</span>
        <span className="wv-chip wv-chip-c">{lang === 'th' ? 'ดูการฟื้นตัว · สัปดาห์ที่ 1' : 'Recovery · Week 1'}</span>
        <span className="wv-caption">{lang === 'th' ? 'ใบหน้าตัวอย่างที่สร้างด้วย AI · แตะเพื่อลอง' : 'AI-generated sample face · tap to try'}</span>
      </button>
      <header className="welcome-brand">
        <ChomMark size={60} />
        <h1 className="welcome-title">
          CHOM <span>Face Studio</span>
        </h1>
        <p className="welcome-th" lang="th">โฉม · สตูดิโอใบหน้า</p>
      </header>

      <section className="welcome-hero">
        <p className="welcome-lede">{tr('See your refined look in 3D before you decide.')}</p>
        <p className="welcome-sub">{tr('A 20-second scan builds a 3D model of your face. Then fine-tune nose, eyes, lips and jaw with natural-looking limits.')}</p>
        <ol className="welcome-steps" aria-label={tr('How it works')}>
          <li><span className="step-num">1</span><span>{tr('Scan')}</span>{sub('สแกน')}</li>
          <li aria-hidden="true" className="step-line" />
          <li><span className="step-num">2</span><span>{tr('Refine')}</span>{sub('ปรับ')}</li>
          <li aria-hidden="true" className="step-line" />
          <li><span className="step-num">3</span><span>{tr('Compare')}</span>{sub('เปรียบเทียบ')}</li>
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
          <IconCamera size={22} />
          {tr('Scan my face')}
        </button>
        <button className="btn btn-secondary btn-lg" onClick={() => fileRef.current?.click()}>
          <IconUpload size={20} />
          {tr('Upload a photo')}
        </button>
        <input
          ref={fileRef}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = '';
            if (f) onUpload(f);
          }}
        />
        <button className="btn-link" onClick={onSample}>{tr('Try with a sample face')}</button>
        <p className="privacy-note">
          <IconLock size={15} />
          {tr('Your face never leaves your phone')}
        </p>
        <button type="button" className="btn-link" onClick={() => {
          if (!window.confirm(tr('Delete everything this app saved on this device (your consent, saved looks and settings)? Your face is never stored. The page will reload.'))) return;
          forgetEverythingSaved();
          window.location.reload();
        }}>{tr('Delete my saved data from this device')}</button>
        <p className="disclaimer-note">{tr('A visual simulation, not a medical prediction. Real results depend on your anatomy. Always consult a licensed surgeon.')}</p>
      </section>
    </main>
  );
}
