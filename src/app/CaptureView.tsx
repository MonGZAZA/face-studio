/**
 * Stage B — Apple Face ID-inspired Guided Capture View.
 * Full-bleed mirrored camera, single reactive oval + 5-segment progress arc,
 * one short human phrase, 5 tappable retake thumbnails, and one tactile shutter button.
 */
import { useState, type RefObject } from 'react';
import type { Lang } from '../i18n';
import { ANGLE_SLOTS, type CaptureState, type OvalAdjust, type SlotId } from './useStudioEngine';

export function CaptureView({
  lang,
  videoRef,
  capture,
  oval,
  autoSnap,
  onToggleAutoSnap,
  onChangeOval,
  onCancel,
  onRetakeSlot,
  onSnapNow,
  onFinishNow,
  onUploadFallback,
}: {
  lang: Lang;
  videoRef: RefObject<HTMLVideoElement | null>;
  capture: CaptureState;
  oval: OvalAdjust;
  autoSnap: boolean;
  onToggleAutoSnap(): void;
  onChangeOval(next: OvalAdjust): void;
  onCancel(): void;
  onRetakeSlot(slot: SlotId): void;
  onSnapNow(): void;
  onFinishNow(): void;
  onUploadFallback(): void;
}) {
  const th = lang === 'th';
  const [adjustOpen, setAdjustOpen] = useState(false);
  const filledCount = ANGLE_SLOTS.filter((s) => capture.filledSlots[s.id]).length;
  const ringRadius = 148;
  const circumference = 2 * Math.PI * ringRadius;
  const dashOffset = circumference * (1 - Math.max(0.02, capture.progress));

  return (
    <div className="fs-screen capture-screen">
      <video ref={videoRef} className="capture-video" playsInline muted autoPlay />
      <div className="capture-vignette" aria-hidden="true" />

      <header className="top-bar is-floating">
        <button type="button" className="bar-chip" onClick={onCancel}>
          {th ? 'ยกเลิก' : 'Cancel'}
        </button>
        <span className="capture-counter">
          {filledCount} / 5
        </span>
        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
          <button
            type="button"
            className={`bar-chip${autoSnap ? ' is-on' : ''}`}
            aria-pressed={autoSnap}
            onClick={onToggleAutoSnap}
          >
            {th ? 'ถ่ายอัตโนมัติ' : 'Auto-Snap'}
          </button>
          <button
            type="button"
            className={`bar-chip${adjustOpen ? ' is-on' : ''}`}
            aria-expanded={adjustOpen}
            onClick={() => setAdjustOpen((o) => !o)}
          >
            {th ? 'ปรับกรอบ' : 'Adjust frame'}
          </button>
        </div>
      </header>

      {adjustOpen && !capture.cameraError && (
        <div className="oval-adjust-pop" role="dialog" aria-label={th ? 'ปรับขนาดและความสูงของกรอบ' : 'Adjust frame size and height'}>
          <label className="oval-adjust-row">
            <span>{th ? 'ขนาดกรอบ' : 'Size'}</span>
            <input
              type="range"
              min={0.6}
              max={1.6}
              step={0.05}
              value={oval.s}
              onChange={(e) => onChangeOval({ ...oval, s: Number(e.target.value) })}
            />
            <strong>{Math.round(oval.s * 100)}%</strong>
          </label>
          <label className="oval-adjust-row">
            <span>{th ? 'ความสูง' : 'Height'}</span>
            <input
              type="range"
              min={-20}
              max={20}
              step={1}
              value={oval.y}
              onChange={(e) => onChangeOval({ ...oval, y: Number(e.target.value) })}
            />
            <strong>{oval.y > 0 ? `+${oval.y}` : oval.y}%</strong>
          </label>
          <button type="button" className="oval-adjust-reset" onClick={() => onChangeOval({ s: 1, y: 0 })}>
            {th ? 'รีเซ็ตกรอบ' : 'Reset frame'}
          </button>
        </div>
      )}

      {capture.cameraError ? (
        <div className="capture-error-card" role="alert">
          <p>{capture.cameraError}</p>
          <button type="button" className="btn-obsidian" onClick={onUploadFallback}>
            {th ? 'เลือก 5 รูปแทน' : 'Choose 5 photos instead'}
          </button>
        </div>
      ) : (
        <>
          {/* Single reactive Face-ID ring anchored over the live face */}
          <div className="capture-ring-wrap" aria-hidden="true">
            <svg
              viewBox="0 0 340 380"
              className="capture-ring-svg"
              style={{ transform: `translateY(${oval.y}%) scale(${oval.s})` }}
            >
              <ellipse
                cx="170" cy="190" rx="116" ry="150"
                className={`capture-oval${capture.aligned ? ' is-aligned' : capture.tooClose ? ' is-warn' : ''}`}
              />
              <circle
                cx="170" cy="190" r={ringRadius}
                fill="none"
                stroke="rgba(255,254,251,0.22)"
                strokeWidth="3"
              />
              <circle
                cx="170" cy="190" r={ringRadius}
                fill="none"
                stroke={capture.tooClose ? '#D9772B' : '#1C4D3E'}
                strokeWidth="3.5"
                strokeLinecap="round"
                strokeDasharray={circumference}
                strokeDashoffset={dashOffset}
                transform="rotate(-90 170 190)"
                className="capture-progress-arc"
              />
            </svg>
          </div>

          <div className="capture-bottom">
            <p className={`capture-hint${capture.tooClose ? ' is-warn' : ''}`} aria-live="polite">
              {capture.hint}
            </p>

            {/* 5 tappable angle thumbnails (tap any captured slot to redo just that angle) */}
            <div className="slot-strip" role="group" aria-label={th ? 'มุมมองทั้ง 5' : 'Five capture angles'}>
              {ANGLE_SLOTS.map((slot) => {
                const filled = capture.filledSlots[slot.id];
                const active = capture.activeSlot === slot.id && !filled;
                const thumb = capture.slotThumbs[slot.id];
                return (
                  <button
                    key={slot.id}
                    type="button"
                    className={`slot-thumb${filled ? ' is-filled' : ''}${active ? ' is-active' : ''}`}
                    onClick={() => filled && onRetakeSlot(slot.id)}
                    aria-label={filled ? (th ? `ถ่ายมุม${slot.labelTh}ใหม่` : `Retake ${slot.labelEn}`) : (th ? slot.labelTh : slot.labelEn)}
                    title={filled ? (th ? 'แตะเพื่อถ่ายใหม่' : 'Tap to retake') : undefined}
                  >
                    {thumb ? (
                      <img src={thumb} alt="" />
                    ) : (
                      <span className="slot-thumb__dot" />
                    )}
                    <span className="slot-thumb__label">{th ? slot.labelTh : slot.labelEn}</span>
                  </button>
                );
              })}
            </div>

            <div className="capture-controls">
              <button
                type="button"
                className="shutter-btn"
                onClick={onSnapNow}
                aria-label={th ? 'ถ่ายมุมนี้ทันที' : 'Capture this angle'}
              >
                <span />
              </button>
              {capture.canFinish && (
                <button type="button" className="btn-finish-pill" onClick={onFinishNow}>
                  {th ? 'สร้าง 3D เลย' : 'Build 3D'}
                </button>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
