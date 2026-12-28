/**
 * Stage B — Apple Face ID-inspired Guided Capture View.
 * Full-bleed mirrored camera, single reactive oval + 5-segment progress arc,
 * one short human phrase, 5 tappable retake thumbnails, and one tactile shutter button.
 */
import type { RefObject } from 'react';
import type { Lang } from '../i18n';
import { ANGLE_SLOTS, type CaptureState, type SlotId } from './useStudioEngine';

export function CaptureView({
  lang,
  videoRef,
  capture,
  onCancel,
  onRetakeSlot,
  onSnapNow,
  onFinishNow,
  onUploadFallback,
}: {
  lang: Lang;
  videoRef: RefObject<HTMLVideoElement | null>;
  capture: CaptureState;
  onCancel(): void;
  onRetakeSlot(slot: SlotId): void;
  onSnapNow(): void;
  onFinishNow(): void;
  onUploadFallback(): void;
}) {
  const th = lang === 'th';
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
        <span className="top-bar__spacer" />
      </header>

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
            <svg viewBox="0 0 340 380" className="capture-ring-svg">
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
