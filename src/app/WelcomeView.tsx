/**
 * Stage A — Gallery Portrait Welcome View.
 * Calm centered composition, 5-angle inline SVG arc illustration, single primary obsidian CTA,
 * quiet sample link, and drag-and-drop 5-photo fallback. Zero SaaS boxes, zero walls of text.
 */
import { useRef, useState, type DragEvent } from 'react';
import type { Lang } from '../i18n';

function FiveAngleArc() {
  return (
    <svg className="welcome-arc" viewBox="0 0 360 112" fill="none" aria-hidden="true">
      <path d="M36 86 C96 20, 264 20, 324 86" stroke="#D5CFC2" strokeWidth="1.25" strokeDasharray="3 5" />
      {[
        { x: 46, y: 74, label: 'L', tx: -3.2, ty: 0 },
        { x: 112, y: 40, label: 'Up', tx: 0, ty: -4.5 },
        { x: 180, y: 28, label: '0°', tx: 0, ty: 0, hero: true },
        { x: 248, y: 40, label: 'Dn', tx: 0, ty: 4.5 },
        { x: 314, y: 74, label: 'R', tx: 3.2, ty: 0 },
      ].map((n) => (
        <g key={n.label} transform={`translate(${n.x}, ${n.y})`}>
          <ellipse
            cx="0"
            cy="0"
            rx={n.hero ? 18 : 13}
            ry={n.hero ? 23 : 17}
            fill={n.hero ? '#1C4D3E' : '#FFFEFB'}
            fillOpacity={n.hero ? 0.08 : 1}
            stroke={n.hero ? '#1C4D3E' : '#8A8478'}
            strokeWidth={n.hero ? 1.5 : 1.2}
          />
          <circle cx={n.tx} cy={-2.5 + n.ty} r="1.4" fill={n.hero ? '#1C4D3E' : '#625E56'} />
          <line x1={n.tx} y1={2.5 + n.ty} x2={n.tx} y2={6.5 + n.ty} stroke={n.hero ? '#1C4D3E' : '#625E56'} strokeWidth="1.1" strokeLinecap="round" />
          <text y={n.hero ? 39 : 31} textAnchor="middle" className="welcome-arc__label">
            {n.label}
          </text>
        </g>
      ))}
    </svg>
  );
}

export function WelcomeView({
  lang,
  error,
  onSetLang,
  onStartCamera,
  onOpenSample,
  onUploadPhotos,
  onDismissError,
}: {
  lang: Lang;
  error: string | null;
  onSetLang(l: Lang): void;
  onStartCamera(): void;
  onOpenSample(): void;
  onUploadPhotos(files: FileList | File[]): void;
  onDismissError(): void;
}) {
  const th = lang === 'th';
  const fileRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files?.length) onUploadPhotos(e.dataTransfer.files);
  };

  return (
    <div
      className={`fs-screen welcome-screen${dragging ? ' is-dropping' : ''}`}
      onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
    >
      <header className="top-bar">
        <span className="wordmark">face studio</span>
        <div className="top-bar__actions">
          <div className="lang-pill" role="group" aria-label="Language">
            <button type="button" className={lang === 'th' ? 'is-on' : ''} onClick={() => onSetLang('th')}>ไทย</button>
            <button type="button" className={lang === 'en' ? 'is-on' : ''} onClick={() => onSetLang('en')}>EN</button>
          </div>
        </div>
      </header>

      <main className="welcome-center">
        <FiveAngleArc />

        <h1 className="welcome-title">
          {th ? 'ใบหน้า 3 มิติของคุณ จากห้ามุมมองที่อ่อนโยน' : 'Your face in 3D, from five gentle angles.'}
        </h1>

        <p className="welcome-sub">
          {th
            ? 'ประมวลผลบนอุปกรณ์นี้ 100% รูปถ่ายของคุณไม่เคยถูกอัปโหลด'
            : 'Processed 100% on your device — photos never leave your browser.'}
        </p>

        {error && (
          <div className="inline-notice" role="alert">
            <span>{error}</span>
            <button type="button" onClick={onDismissError} aria-label="Dismiss">×</button>
          </div>
        )}

        <div className="welcome-cta-stack">
          <button type="button" className="btn-obsidian" onClick={onStartCamera}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M4 8V6a2 2 0 0 1 2-2h2" />
              <path d="M16 4h2a2 2 0 0 1 2 2v2" />
              <path d="M20 16v2a2 2 0 0 1-2 2h-2" />
              <path d="M8 20H6a2 2 0 0 1-2-2v-2" />
              <circle cx="12" cy="12" r="3.2" />
            </svg>
            <span>{th ? 'เริ่มสแกนด้วยกล้อง' : 'Start Camera'}</span>
          </button>

          <button type="button" className="btn-quiet-pill" onClick={onOpenSample}>
            {th ? 'ทดลองด้วยภาพตัวอย่าง' : 'Try Sample Portrait'}
          </button>

          <input
            ref={fileRef}
            type="file"
            accept="image/*"
            multiple
            hidden
            onChange={(e) => {
              if (e.target.files?.length) onUploadPhotos(e.target.files);
              e.target.value = '';
            }}
          />
          <button type="button" className="link-upload" onClick={() => fileRef.current?.click()}>
            {th ? 'หรือเลือกรูปถ่าย 5 รูปจากเครื่อง' : 'or choose 5 photos from your device'}
          </button>
        </div>
      </main>
    </div>
  );
}
