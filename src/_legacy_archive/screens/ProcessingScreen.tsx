/** Building-your-face screen: animated mesh, friendly stage text, progress, privacy reassurance. */
import { useEffect, useState } from 'react';
import { tr, useLang } from '../i18n';
import { MeshWireframe } from '../ui/MeshWireframe';
import { IconLock } from '../ui/icons';

export interface ProcessingScreenProps {
  title: string;
  stage: string;
  /** 0..1, or null for indeterminate. */
  fraction: number | null;
  onCancel?(): void;
}

const TIPS = [
  'Everything runs on your device, nothing is uploaded.',
  'Natural limits keep every change realistic.',
  'Tip: tap any part of your 3D face to edit it.',
  'Hold "Compare" anytime to see your original.',
];

/** Make engine stage names friendly: "aligning views" -> "Aligning views…". */
export function friendlyStage(stage: string): string {
  const s = stage.trim().replace(/[.…]+$/, '');
  if (!s) return 'Working…';
  return s.charAt(0).toUpperCase() + s.slice(1) + '…';
}

export function ProcessingScreen({ title, stage, fraction, onCancel }: ProcessingScreenProps) {
  useLang();
  const [tip, setTip] = useState(0);
  useEffect(() => {
    const id = window.setInterval(() => setTip((t) => (t + 1) % TIPS.length), 3200);
    return () => window.clearInterval(id);
  }, []);
  const pct = fraction == null ? null : Math.round(Math.min(1, Math.max(0, fraction)) * 100);

  return (
    <main className="processing screen-enter" aria-busy="true">
      <div className="processing-visual">
        <div className="processing-halo" aria-hidden="true" />
        <MeshWireframe size={230} progress={fraction ?? 0} />
      </div>
      <h1 className="processing-title">{tr(title)}</h1>
      <p className="processing-stage" aria-live="polite" key={stage}>{friendlyStage(tr(stage))}</p>
      <div
        className={`progress${pct == null ? ' is-indeterminate' : ''}`}
        role="progressbar"
        aria-label={title}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct ?? undefined}
      >
        <div className="progress-fill" style={pct == null ? undefined : { width: `${Math.max(4, pct)}%` }} />
      </div>
      <p className="processing-tip" key={tip}>{tr(TIPS[tip])}</p>
      <p className="privacy-note">
        <IconLock size={15} />
        Your face never leaves your phone
      </p>
      {onCancel && <button className="btn-link processing-cancel" onClick={onCancel}>Cancel</button>}
    </main>
  );
}
