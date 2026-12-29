/**
 * Clean-room App entry (`src/app/`).
 * Mounts the zero-anchoring Gallery Portrait experience backed by `useStudioEngine()`.
 */
import './app/app.css';
import './app/studio.css';
import { useStudioEngine } from './app/useStudioEngine';
import { WelcomeView } from './app/WelcomeView';
import { CaptureView } from './app/CaptureView';
import { StudioWorkspace } from './app/StudioWorkspace';
import { ErrorBoundary } from './ui/ErrorBoundary';

export default function App() {
  const engine = useStudioEngine();
  const th = engine.lang === 'th';

  return (
    <ErrorBoundary onReset={engine.stopAndGoHome}>
      {engine.consentOpen && (
        <div className="consent-backdrop" role="dialog" aria-modal="true" aria-label="Privacy notice">
          <div className="consent-modal">
            <h2>{th ? 'ใช้ใบหน้าของคุณบนเครื่องนี้เท่านั้น' : 'Private on-device scan'}</h2>
            <p>
              {th
                ? 'Face Studio ประมวลผลภาพจากกล้องและรูปถ่ายของคุณบนอุปกรณ์นี้เท่านั้น ไม่มีการอัปโหลดไปที่ใด'
                : 'Face Studio processes your camera and photos entirely inside your browser. Nothing is ever uploaded.'}
            </p>
            <div className="consent-modal__actions">
              <button type="button" className="btn-quiet-pill is-compact" onClick={engine.cancelConsent}>
                {th ? 'ยกเลิก' : 'Not now'}
              </button>
              <button type="button" className="btn-obsidian" style={{ minHeight: 38, padding: '0 20px', fontSize: 13.5 }} onClick={engine.acceptConsent}>
                {th ? 'ตกลง' : 'Continue'}
              </button>
            </div>
          </div>
        </div>
      )}

      {engine.stage === 'welcome' && (
        <WelcomeView
          lang={engine.lang}
          error={engine.error}
          onSetLang={engine.setLang}
          onStartCamera={engine.startCamera}
          onOpenSample={engine.openSample}
          onUploadPhotos={engine.uploadPhotos}
          onDismissError={engine.clearError}
        />
      )}

      {engine.stage === 'capture' && (
        <CaptureView
          lang={engine.lang}
          videoRef={engine.videoRef}
          capture={engine.capture}
          oval={engine.oval}
          autoSnap={engine.autoSnap}
          onToggleAutoSnap={engine.toggleAutoSnap}
          onChangeOval={engine.setOval}
          onCancel={engine.stopAndGoHome}
          onRetakeSlot={engine.retakeSlot}
          onSnapNow={engine.snapNow}
          onFinishNow={engine.finishCaptureNow}
          onUploadFallback={engine.stopAndGoHome}
        />
      )}

      {engine.stage === 'building' && (
        <div className="fs-screen building-screen" role="status" aria-live="polite">
          <div className="building-ring" aria-hidden="true" />
          <p className="building-phrase">{engine.buildStatus.phrase}</p>
          {engine.buildStatus.fraction !== null && (
            <div className="building-bar" aria-hidden="true">
              <span style={{ width: `${Math.round(engine.buildStatus.fraction * 100)}%` }} />
            </div>
          )}
        </div>
      )}

      {engine.stage === 'result' && engine.model && (
        <StudioWorkspace
          lang={engine.lang}
          model={engine.model}
          previousModel={engine.previousModel}
          engineMode={engine.engineMode}
          onSetLang={engine.setLang}
          onSwitchEngine={engine.switchEngine}
          onNewScan={engine.stopAndGoHome}
          onRetake={engine.startCamera}
        />
      )}
    </ErrorBoundary>
  );
}
