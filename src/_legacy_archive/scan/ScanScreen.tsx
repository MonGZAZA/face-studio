/**
 * Guided face scan screen (browser only): intro tips -> live camera with oval guide, Face-ID-style
 * progress ring and spoken-style instructions -> "Got it!" -> onComplete(ScanResult).
 *
 * If the page is hidden (app switch, screen lock) or the camera track ends / stays muted, the scan
 * pauses ("Camera paused - Tap to continue") and resumes with the views already captured.
 * When the camera cannot be used, "Use a photo instead" opens the photo picker right here.
 *
 * The preview is MIRRORED (selfie view) purely via CSS; detection, stored frames and landmarks all use
 * the UNMIRRORED camera frame. Overlay drawing converts with coverMapping(..., mirror = true).
 */
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { ScanLogger, downloadScanLog, isDebugEnabled } from './scanLog';
import type { ScanResult } from '../core/types';
import { getLang, tr, useLang } from '../i18n';
import { CaptureController, scanDetail, type BinSide, type ScanStatus, type TurnDirection } from './captureController';
import { BurstMedianBuffer } from './burstMedian';
import { MIN_RECOMMENDED_DISTANCE_CM } from './liveGuidanceBridge';
import { playCue, playDone, playProblem, playTick, setScanVoice, speak, stopSpeaking, unlockScanSounds } from './scanSounds';
import { acquireVideo, detectVideoFrame, leaseVideo, preloadDetector, unpackResult, subscribeDetectorProgress, type DetectorProgress } from './detector';
import { grabCrop, grabFrame, grabThumb } from './frameGrab';
import { msg } from './messages';
import { detectPhoto } from './photo';
import { coverMapping, groupFill, pointerAngle, ringTicks, tickLit } from './overlay';
import { faceRect, measureFace, QUALITY_CROP_SIDE } from './quality';
import './scan.css';

export interface ScanScreenProps {
  onComplete(result: ScanResult): void;
  onCancel(): void;
}

type ErrorKind = 'insecure' | 'unsupported' | 'denied' | 'nocamera' | 'busy' | 'model' | 'unknown';
type Stage =
  | { kind: 'intro' }
  | { kind: 'starting' }
  | { kind: 'scanning' }
  | { kind: 'success' }
  | { kind: 'paused' }
  | { kind: 'error'; error: ErrorKind };

/** A muted camera track (iOS interruption) that stays muted this long pauses the scan. */
const MUTE_PAUSE_MS = 900;

const DETECT_INTERVAL_MS = 55;   // ~18 fps detection cap
const SUCCESS_HOLD_MS = 1100;
const MESH_DOT_STEP = 3;         // draw every 3rd mesh landmark as a scanning shimmer

// Ring geometry in SVG units (viewBox centred on the oval; oval rx 100 / ry 132).
const OVAL = { rx: 100, ry: 132 };
const RING_IN = { rx: 111, ry: 143 };
const RING_OUT = { rx: 121, ry: 153 };
const RING_MID = { rx: 116, ry: 148 };

function classifyCameraError(err: unknown): ErrorKind {
  const name = (err as { name?: string } | null)?.name ?? '';
  if (name === 'NotAllowedError' || name === 'SecurityError' || name === 'PermissionDeniedError') return 'denied';
  if (name === 'NotFoundError' || name === 'OverconstrainedError' || name === 'DevicesNotFoundError') return 'nocamera';
  if (name === 'NotReadableError' || name === 'TrackStartError' || name === 'AbortError') return 'busy';
  return 'unknown';
}

const haptic = (ms: number | number[]) => {
  try { if (typeof navigator !== 'undefined' && 'vibrate' in navigator) navigator.vibrate(ms); } catch { /* unsupported */ }
};

function statusSignature(s: ScanStatus): string {
  return [
    s.instruction.key, s.problem?.key ?? '', s.turn ?? '', s.bins.map((b) => (b.filled ? 1 : 0)).join(''),
    s.canFinish ? 1 : 0, s.faceDetected ? 1 : 0, s.done ? 1 : 0, Math.round(s.progress * 100),
  ].join('|');
}

export function ScanScreen({ onComplete, onCancel }: ScanScreenProps) {
  useLang(); // re-render on a language switch: the aria-labels below use tr()
  const [stage, setStage] = useState<Stage>({ kind: 'intro' });
  /** While starting: false = waiting for the camera, true = camera on, loading the face model. */
  const [modelWait, setModelWait] = useState(false);
  const [load, setLoad] = useState<DetectorProgress>({ phase: 'idle', fraction: 0 });
  const [trackerStalled, setTrackerStalled] = useState(false);
  useEffect(() => subscribeDetectorProgress(setLoad), []);
  const [status, setStatus] = useState<ScanStatus | null>(null);
  const [slotThumbs, setSlotThumbs] = useState<Partial<Record<BinSide, string>>>({});
  const [tooCloseWarn, setTooCloseWarn] = useState(false);
  const [pulseBin, setPulseBin] = useState(0);
  const [alertPulse, setAlertPulse] = useState(0); // bumps whenever the user should look back at the screen (flashes the frame)
  const [voice, setVoice] = useState(() => { try { return localStorage.getItem('chom.scanVoice') !== '0'; } catch { return true; } });
  useEffect(() => { setScanVoice(voice); try { localStorage.setItem('chom.scanVoice', voice ? '1' : '0'); } catch { /* storage unavailable */ } }, [voice]);
  useEffect(() => () => stopSpeaking(), []);
  // The oval is adjustable (size and height) so it can be fitted to the face and the camera; remembered between scans.
  const [oval, setOval] = useState<{ s: number; y: number }>(() => {
    try { const v = JSON.parse(localStorage.getItem('chom.ovalAdjust') || 'null'); if (v && typeof v.s === 'number' && typeof v.y === 'number') return { s: Math.min(1.6, Math.max(0.6, v.s)), y: Math.min(20, Math.max(-20, v.y)) }; } catch { /* storage unavailable */ }
    return { s: 1, y: 0 };
  });
  const changeOval = (next: { s: number; y: number }) => { setOval(next); try { localStorage.setItem('chom.ovalAdjust', JSON.stringify(next)); } catch { /* storage unavailable */ } };

  const rootRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const meshRef = useRef<HTMLCanvasElement>(null);
  const guideRef = useRef<HTMLDivElement>(null);
  const pointerRef = useRef<SVGCircleElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const ctrlRef = useRef<CaptureController | null>(null);
  const timersRef = useRef<number[]>([]);
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;
  // Real-device diagnostics (?debug=1): live readout + exportable log (no images).
  const debug = useMemo(isDebugEnabled, []);
  const loggerRef = useRef<ScanLogger | null>(null);
  const debugRef = useRef<HTMLPreElement>(null);
  const lastElapsed = useRef(0);

  const ticks = useMemo(() => ringTicks(72), []);

  /** Holds the face tracker in video mode for as long as the camera runs (background jobs wait). */
  const videoLease = useRef<(() => void) | null>(null);
  const releaseVideo = useCallback(() => { videoLease.current?.(); videoLease.current = null; }, []);

  const stopCamera = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    const v = videoRef.current;
    if (v) { v.pause(); v.srcObject = null; }
    releaseVideo();
  }, [releaseVideo]);

  // Warm up the model while the user reads the tips; clean up everything on unmount.
  useEffect(() => {
    void preloadDetector();
    const timers = timersRef.current;
    return () => {
      timers.forEach((id) => window.clearTimeout(id));
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      releaseVideo();
    };
  }, [releaseVideo]);

  /** Starts (or, with keepProgress, resumes) the camera; resuming keeps the views already captured. */
  const start = useCallback(async (keepProgress = false) => {
    unlockScanSounds(); // runs inside the Start tap (user gesture), as iOS requires
    // Free the hair segmenter (a second WASM engine) if the studio loaded it: iPhones struggle with two.
    void import('./hairSegmenter').then((m) => m.disposeHairSegmenter()).catch(() => {});
    void import('../live/occlusion').then((m) => m.disposeOcclusion()).catch(() => {}); // the live mirror's mask engine too
    if (typeof window !== 'undefined' && !window.isSecureContext) { setStage({ kind: 'error', error: 'insecure' }); return; }
    if (!navigator.mediaDevices?.getUserMedia) { setStage({ kind: 'error', error: 'unsupported' }); return; }
    setStage({ kind: 'starting' });
    setModelWait(false);
    setTrackerStalled(false);
    setStatus(null);
    stopCamera();
    // Take the tracker BEFORE asking for video mode, so no background job can slip in between.
    videoLease.current = leaseVideo();
    let stream: MediaStream;
    const model = acquireVideo().then(() => null, (e: unknown) => e ?? new Error('model'));
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        // 1080p when available: at arm's length the face is only ~1/3 of the frame, so pixels matter.
        video: { facingMode: 'user', width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } },
      });
    } catch (err) {
      stopCamera(); // also releases the tracker lease, so background work is not held up behind the error sheet
      setStage({ kind: 'error', error: classifyCameraError(err) });
      return;
    }
    streamRef.current = stream;
    const video = videoRef.current;
    if (!video) { stopCamera(); return; }
    video.srcObject = stream;
    video.muted = true;
    try { await video.play(); } catch { /* autoplay quirks: frames still arrive once playing */ }
    setModelWait(true);
    const modelErr = await model;
    if (modelErr) {
      console.error('[scan] face landmarker failed to load', modelErr);
      stopCamera();
      setStage({ kind: 'error', error: 'model' });
      return;
    }
    if (!keepProgress || !ctrlRef.current) ctrlRef.current = new CaptureController();
    if (debug && (!keepProgress || !loggerRef.current)) loggerRef.current = new ScanLogger(stream.getVideoTracks()[0] ?? null);
    // The camera may have died or the page been hidden while the model loaded (the pause listeners only exist once scanning).
    if (stream.getVideoTracks().some((t) => t.readyState === 'ended') || document.visibilityState === 'hidden') {
      stopCamera(); setStage({ kind: 'paused' }); return;
    }
    setStage({ kind: 'scanning' });
  }, [stopCamera, debug]);

  // ---- Pause on app switch / screen lock / camera interruption -----------------------------------
  useEffect(() => {
    if (stage.kind !== 'scanning') return;
    let muteTimer = 0;
    const pause = () => { stopCamera(); setStage({ kind: 'paused' }); };
    const onVis = () => { if (document.visibilityState === 'hidden') pause(); };
    const onMute = () => { window.clearTimeout(muteTimer); muteTimer = window.setTimeout(pause, MUTE_PAUSE_MS); };
    const onUnmute = () => window.clearTimeout(muteTimer);
    const tracks = streamRef.current?.getVideoTracks() ?? [];
    document.addEventListener('visibilitychange', onVis);
    for (const t of tracks) {
      t.addEventListener('ended', pause);
      t.addEventListener('mute', onMute);
      t.addEventListener('unmute', onUnmute);
    }
    return () => {
      window.clearTimeout(muteTimer);
      document.removeEventListener('visibilitychange', onVis);
      for (const t of tracks) {
        t.removeEventListener('ended', pause);
        t.removeEventListener('mute', onMute);
        t.removeEventListener('unmute', onUnmute);
      }
    };
  }, [stage.kind, stopCamera]);

  // ---- Photo fallback (error sheet) ------------------------------------------------------------
  const [photoState, setPhotoState] = useState<'idle' | 'busy' | 'noface'>('idle');
  const handlePhoto = useCallback(async (file: File) => {
    setPhotoState('busy');
    try {
      const result = await detectPhoto(file);
      if (result && result.views.length > 0) { stopCamera(); onCompleteRef.current(result); return; }
      setPhotoState('noface');
    } catch (err) {
      console.error('[scan] photo detection failed', err);
      setPhotoState('noface');
    }
  }, [stopCamera]);

  const complete = useCallback((result: ScanResult | null, reason = 'complete') => {
    loggerRef.current?.end(result, reason, lastElapsed.current);
    if (!result) return;
    haptic([18, 60, 28]);
    playDone(); haptic([40, 40, 40, 40, 160]); speak(getLang() === 'th' ? 'สแกนเสร็จแล้ว ดูหน้าจอได้เลย' : 'Scan complete. You can look at the screen.', getLang() === 'th' ? 'th' : 'en');
    setStage({ kind: 'success' });
    const v = videoRef.current;
    if (v) v.pause(); // freeze on the last frame while the success state shows
    timersRef.current.push(window.setTimeout(() => {
      const label = streamRef.current?.getVideoTracks()[0]?.label;
      stopCamera();
      onCompleteRef.current(label ? { ...result, cameraLabel: label } : result);
    }, SUCCESS_HOLD_MS));
  }, [stopCamera]);

  // ---- Live detection loop ----------------------------------------------------------------------
  useEffect(() => {
    if (stage.kind !== 'scanning') return;
    const video = videoRef.current, root = rootRef.current, ctrl = ctrlRef.current;
    if (!video || !root || !ctrl) return;
    let lastVideoTime = -1, detectFailures = 0;
    let raf = 0, lastDetect = -Infinity, lastGuide = -Infinity, signature = '', pointerAng: number | null = null;
    // Audio cues: a new instruction or problem (so the user knows to look back at the screen).
    let lastCueKey = '', lastCueAt = 0, lastProblem = '';
    let lastDevLog = 0; // DEV ONLY: once a second, a status line to the dev-phone server console
    let nullSince = 0, trackerWait = false, lastHeal = 0;
    const burstBuf = new BurstMedianBuffer(3, 180);
    let stopped = false;

    const updateGuide = (vw: number, vh: number) => {
      const g = guideRef.current;
      if (!g) return;
      const rb = root.getBoundingClientRect(), gb = g.getBoundingClientRect();
      const map = coverMapping(vw, vh, rb.width, rb.height, true);
      const [u0, v0] = map.toFrame(gb.left - rb.left, gb.top - rb.top);
      const [u1, v1] = map.toFrame(gb.right - rb.left, gb.bottom - rb.top);
      ctrl.setGuide({ cx: (u0 + u1) / 2, cy: (v0 + v1) / 2, w: Math.abs(u1 - u0), h: Math.abs(v1 - v0) });
    };

    const drawMesh = (landmarks: Float32Array | null, vw: number, vh: number) => {
      const c = meshRef.current;
      if (!c) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const w = Math.round(root.clientWidth * dpr), h = Math.round(root.clientHeight * dpr);
      if (c.width !== w) c.width = w;
      if (c.height !== h) c.height = h;
      const ctx = c.getContext('2d');
      if (!ctx) return;
      ctx.clearRect(0, 0, w, h);
      if (!landmarks) return;
      const map = coverMapping(vw, vh, root.clientWidth, root.clientHeight, true);
      ctx.fillStyle = 'rgba(236, 210, 160, 0.55)';
      const r = 1.1 * dpr;
      for (let i = 0; i < 468; i += MESH_DOT_STEP) {
        const [x, y] = map.toScreen(landmarks[i * 3], landmarks[i * 3 + 1]);
        ctx.beginPath();
        ctx.arc(x * dpr, y * dpr, r, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    const movePointer = (st: ScanStatus) => {
      const el = pointerRef.current;
      if (!el) return;
      const target = st.pose ? pointerAngle(st.pose.yawDeg, st.pose.pitchRelDeg) : null;
      if (target === null) { el.style.opacity = '0'; pointerAng = null; return; }
      // Smooth along the shortest arc.
      if (pointerAng === null) pointerAng = target;
      else {
        const d = ((target - pointerAng + 540) % 360) - 180;
        pointerAng = (pointerAng + d * 0.35 + 360) % 360;
      }
      const a = (pointerAng * Math.PI) / 180;
      el.setAttribute('cx', String(RING_MID.rx * Math.cos(a)));
      el.setAttribute('cy', String(-RING_MID.ry * Math.sin(a)));
      el.style.opacity = '1';
    };

    const tick = (now: number) => {
      if (stopped) return;
      raf = requestAnimationFrame(tick);
      if (now - lastDetect < DETECT_INTERVAL_MS) return;
      if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;
      // The same camera frame twice (slow camera in low light) would count as "no motion" and waste a detection.
      if (video.currentTime === lastVideoTime) return;
      lastVideoTime = video.currentTime;
      lastDetect = now;
      const vw = video.videoWidth, vh = video.videoHeight;
      if (now - lastGuide > 500) { updateGuide(vw, vh); lastGuide = now; }

      let res;
      try { res = detectVideoFrame(video, now); detectFailures = 0; } catch (err) {
        // One bad frame is not the end of the scan (its captured views would be lost): give up after a few in a row.
        if (++detectFailures < 5) return;
        console.error('[scan] detection failed', err);
        if (import.meta.env.DEV && location.protocol === 'https:') void fetch('/__dev/log', { method: 'POST', body: `detection threw: ${String(err).slice(0, 200)}` }).catch(() => {});
        stopped = true;
        stopCamera();
        setStage({ kind: 'error', error: 'model' });
        return;
      }
      if (!res) {
        // Detector (re)initialising (e.g. GPU failure -> CPU): say so instead of a frozen instruction.
        if (!nullSince) nullSince = now;
        if (now - nullSince > 1500 && !trackerWait) { trackerWait = true; setTrackerStalled(true); }
        // Self-heal: if the tracker is not in video mode (anything else touched it), ask for it back. This
        // is queued behind whatever is using it, a no-op when it is already in video mode or being rebuilt.
        if (now - nullSince > 2000 && now - lastHeal > 4000) {
          lastHeal = now;
          void acquireVideo().catch((e) => console.warn('[scan] could not restore video tracking', e));
        }
        if (import.meta.env.DEV && location.protocol === 'https:' && now - lastDevLog > 1000) {
          lastDevLog = now;
          void fetch('/__dev/log', { method: 'POST', body: `detector not ready for ${((now - nullSince) / 1000).toFixed(1)}s` }).catch(() => {});
        }
        return;
      }
      if (trackerWait) { trackerWait = false; setTrackerStalled(false); }
      nullSince = 0;
      const { faceCount, landmarks: rawLandmarks, transform } = unpackResult(res);
      if (!rawLandmarks) burstBuf.reset();
      const landmarks = rawLandmarks ? burstBuf.push(rawLandmarks, now) : null;
      const distCm = transform && transform.length >= 16 ? -transform[14] : NaN;
      const nextTooClose = Number.isFinite(distCm) && distCm > 8 && distCm < MIN_RECOMMENDED_DISTANCE_CM;
      setTooCloseWarn((prev) => (prev === nextTooClose ? prev : nextTooClose));
      const crop = landmarks ? grabCrop(video, faceRect(landmarks, vw, vh), QUALITY_CROP_SIDE) : null;
      const quality = crop ? measureFace(crop) : null;
      const st = ctrl.update(
        { timestamp: now, faceCount, landmarks, transform, frameWidth: vw, frameHeight: vh, quality },
        () => grabFrame(video),
        () => grabThumb(video), // extra head angles for the 3D shape (thumbnails)
      );
      lastElapsed.current = st.elapsedMs;
      if (import.meta.env.DEV) {
        // DEV: what the scan sees right now (rejections by reason, quality, face size), for camera comparisons.
        const w = window as unknown as { __scanStats?: { frames: number; rejects: Record<string, number>; sharp: number[]; faceFrac: number; last: string | null; video: [number, number] } };
        const stt = (w.__scanStats ??= { frames: 0, rejects: {}, sharp: [], faceFrac: 0, last: null, video: [vw, vh] });
        stt.frames++; stt.video = [vw, vh]; stt.last = st.lastReject;
        if (st.lastReject) stt.rejects[st.lastReject] = (stt.rejects[st.lastReject] ?? 0) + 1;
        if (quality && stt.sharp.length < 400) stt.sharp.push(Math.round(quality.sharpness));
        if (landmarks) { let x0 = 1, x1 = 0; for (let i = 0; i < 468; i++) { const x = landmarks[i * 3]; if (x < x0) x0 = x; if (x > x1) x1 = x; } stt.faceFrac = x1 - x0; }
      }
      const logger = loggerRef.current;
      if (logger) {
        logger.frame(st, faceCount, quality);
        if (st.capturedBin) logger.views(ctrl.views());
        const d = debugRef.current;
        if (d) {
          const p = st.pose;
          d.textContent = [
            `fps ${logger.fps().toFixed(1)}  faces ${faceCount}  ${vw}x${vh}`,
            p ? `yaw ${p.yawDeg.toFixed(1)}  pitch ${p.pitchRelDeg.toFixed(1)}  roll ${p.rollDeg.toFixed(1)}` : 'no pose',
            quality ? `sharp ${quality.sharpness.toFixed(0)}  bright ${quality.brightness.toFixed(0)}` : 'no crop',
            `phase ${st.phase}  bins ${st.filledCount}/${st.bins.length}  ${(st.elapsedMs / 1000).toFixed(1)}s`,
            `filled ${st.bins.filter((b) => b.filled).map((b) => b.id).join(' ') || '-'}`,
            st.problem ? `problem: ${st.problem.text}` : `next: ${st.instruction.text}`,
          ].join('\n');
        }
      }
      drawMesh(landmarks, vw, vh);
      movePointer(st);
      if (st.capturedBin) {
        haptic(12); playTick(); setPulseBin((n) => n + 1);
        const side = st.bins.find((b) => b.id === st.capturedBin)?.side;
        if (side) {
          try {
            const c = document.createElement('canvas');
            c.width = 72; c.height = 96;
            const ctx = c.getContext('2d');
            if (ctx) {
              ctx.translate(72, 0); ctx.scale(-1, 1);
              ctx.drawImage(video, 0, 0, 72, 96);
              const url = c.toDataURL('image/jpeg', 0.65);
              setSlotThumbs((prev) => ({ ...prev, [side]: url }));
            }
          } catch { /* thumbnail optional */ }
        }
      }
      if (import.meta.env.DEV && location.protocol === 'https:' && now - lastDevLog > 1000) {
        lastDevLog = now;
        const p = st.pose;
        const line = `${st.phase} ${st.instruction.key}${st.problem ? ' !' + st.problem.key : ''} reject=${st.lastReject ?? '-'} `
          + `yaw=${p ? p.yawDeg.toFixed(0) : '-'} pitch=${p ? p.pitchRelDeg.toFixed(0) : '-'} bins=${st.filledCount} t=${(st.elapsedMs / 1000).toFixed(1)}`
          + (quality ? ` sharp=${quality.sharpness.toFixed(0)} bright=${quality.brightness.toFixed(0)}` : ' noq');
        void fetch('/__dev/log', { method: 'POST', body: line }).catch(() => {});
      }
      const cueKey = `${st.phase}:${st.instruction.key}:${st.turn ?? ''}`;
      if (!st.problem && cueKey !== lastCueKey && now - lastCueAt > 700 && st.instruction.key !== 'hold' && st.instruction.key !== 'findFace') {
        if (lastCueKey) {
          // "Look at the screen": a rising chime, a double buzz and the instruction spoken aloud, plus a flash on screen.
          playCue(); haptic([70, 50, 70]); speak(getLang() === 'th' ? st.instruction.th : st.instruction.text, getLang() === 'th' ? 'th' : 'en'); setAlertPulse((n) => n + 1);
        }
        lastCueAt = now;
      }
      if (!st.problem) lastCueKey = cueKey;
      const pk = st.problem?.key ?? '';
      if (pk && pk !== lastProblem) { playProblem(); haptic([180, 80, 180]); speak(getLang() === 'th' ? st.problem!.th : st.problem!.text, getLang() === 'th' ? 'th' : 'en'); setAlertPulse((n) => n + 1); }
      lastProblem = pk;
      const sig = statusSignature(st);
      if (sig !== signature) { signature = sig; setStatus(st); }
      if (st.done) {
        stopped = true;
        drawMesh(null, vw, vh);
        complete(ctrl.result(), st.doneReason ?? 'complete');
      }
    };
    raf = requestAnimationFrame(tick);
    return () => { stopped = true; cancelAnimationFrame(raf); };
  }, [stage.kind, complete, stopCamera]);

  const finishNow = useCallback(() => {
    const ctrl = ctrlRef.current;
    if (!ctrl) return;
    const result = ctrl.finish();
    if (result) complete(result, 'manual');
  }, [complete]);

  const retakeSlot = useCallback((side: BinSide) => {
    const ctrl = ctrlRef.current;
    if (!ctrl) return;
    ctrl.clearSide(side);
    setSlotThumbs((prev) => {
      const next = { ...prev };
      delete next[side];
      return next;
    });
  }, []);

  const cancel = useCallback(() => {
    loggerRef.current?.end(null, 'cancel', lastElapsed.current);
    stopCamera();
    onCancel();
  }, [onCancel, stopCamera]);

  // ---- Render ---------------------------------------------------------------------------------------
  const live = stage.kind === 'starting' || stage.kind === 'scanning' || stage.kind === 'success';
  const fill = status ? groupFill(status.bins) : null;
  // If face tracking is (re)starting mid-scan (e.g. GPU→CPU fallback), say so instead of a silent oval.
  const trackerBusy = stage.kind === 'scanning' && (trackerStalled || load.phase === 'init' || load.phase === 'download');
  const message = stage.kind === 'success' ? msg('done')
    : trackerBusy ? { key: 'tracker-busy', text: 'Preparing face tracking…', th: 'กำลังเตรียมระบบจับใบหน้า รอสักครู่' }
    : status?.problem ?? status?.instruction ?? msg('findFace');
  const isProblem = stage.kind === 'scanning' && !!status?.problem;
  const turn: TurnDirection | null = stage.kind === 'scanning' ? status?.turn ?? null : null;
  const frontalDone = !!status?.bins.find((b) => b.id === 'y0')?.filled;

  return (
    <div ref={rootRef} className={`scan-root scan-root--${stage.kind}`}>
      {alertPulse > 0 && <div key={alertPulse} className="scan-alert" aria-hidden="true" />}
      <video ref={videoRef} className="scan-video" playsInline muted autoPlay aria-hidden="true" style={{ visibility: live ? 'visible' : 'hidden' }} />

      {live && (
        <>
          <canvas ref={meshRef} className="scan-mesh" aria-hidden="true" />
          <div ref={guideRef} className={`scan-guide${frontalDone ? ' is-frontal' : ''}${stage.kind === 'success' ? ' is-success' : ''}`}
            style={{ '--ovs': oval.s, '--ovy': `${oval.y}%` } as React.CSSProperties}>
            <div className="scan-guide__hole" />
            <svg className="scan-ring" viewBox="-130 -162 260 324" aria-hidden="true">
              <ellipse className="scan-ring__oval" cx="0" cy="0" rx={OVAL.rx} ry={OVAL.ry} />
              {ticks.map((t, i) => {
                const a = (t.angle * Math.PI) / 180, c = Math.cos(a), s = -Math.sin(a);
                const lit = stage.kind === 'success' || (fill ? tickLit(t, fill) : false);
                const out = lit ? 4 : 0;
                return (
                  <line
                    key={i}
                    className={`scan-tick${lit ? ' is-lit' : ''}${t.group === 'gap' ? ' is-gap' : ''}`}
                    style={{ transitionDelay: `${t.rank * 18}ms` }}
                    x1={RING_IN.rx * c} y1={RING_IN.ry * s}
                    x2={(RING_OUT.rx + out) * c} y2={(RING_OUT.ry + out) * s}
                  />
                );
              })}
              <circle ref={pointerRef} className="scan-pointer" cx="0" cy={-RING_MID.ry} r="5" style={{ opacity: 0 }} />
            </svg>
            {(['left', 'right', 'up', 'down'] as const).map((d) => (
              <div key={d} className={`scan-arrow scan-arrow--${d}${turn === d ? ' is-on' : ''}`} aria-hidden="true">
                <Chevron /><Chevron /><Chevron />
              </div>
            ))}
            {stage.kind === 'success' && (
              <div className="scan-success" aria-hidden="true">
                <svg viewBox="0 0 48 48"><circle cx="24" cy="24" r="22" /><path d="M14 25 l7 7 l13 -15" /></svg>
              </div>
            )}
            <span key={pulseBin} className={pulseBin ? 'scan-flash' : undefined} />
          </div>

          <header className="scan-top">
            <button type="button" className="scan-iconbtn" onClick={cancel} aria-label={tr('Close scan')}>
              <CloseIcon />
            </button>
            <div className="scan-top__progress" aria-label={tr('Scan progress')}>
              {stage.kind === 'scanning' && status ? (
                <div className="scan-checklist" role="list" aria-label={getLang() === 'th' ? 'มุมที่บันทึกแล้ว' : 'Captured angles'}>
                  {([
                    ['center', getLang() === 'th' ? 'ตรง' : 'Center'],
                    ['left', getLang() === 'th' ? 'ซ้าย' : 'Left'],
                    ['right', getLang() === 'th' ? 'ขวา' : 'Right'],
                    ['up', getLang() === 'th' ? 'เงย' : 'Up'],
                    ['down', getLang() === 'th' ? 'ก้ม' : 'Down'],
                  ] as const).map(([side, label]) => {
                    const done = status.bins.some((b) => b.side === side && b.filled);
                    return (
                      <span key={side} role="listitem" className={`scan-check-seg${done ? ' is-done' : ''}`}>
                        {done && <svg width="10" height="10" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M2.5 6.2L5 8.7L9.5 3.5" /></svg>}
                        <span>{label}</span>
                      </span>
                    );
                  })}
                </div>
              ) : ''}
              {stage.kind === 'scanning' && status && (() => {
                const d = scanDetail(status);
                return <span className={`scan-detail scan-detail--${d.level}`}>{d.en}<small>{d.th}</small></span>;
              })()}
              {stage.kind === 'scanning' && tooCloseWarn && (
                <span className="scan-distance-warn" role="status">
                  {getLang() === 'th' ? 'ขยับโทรศัพท์ออกห่างอีกเล็กน้อย (ประมาณช่วงแขน)' : "Move the phone slightly further back (arm's length)"}
                </span>
              )}
            </div>
            {stage.kind === 'scanning' && status?.canFinish && !status.done ? (
              <button type="button" className="scan-pill" onClick={finishNow}>Finish</button>
            ) : <span className="scan-top__spacer" />}
          </header>

          <div className="scan-oval-ctl">
            <label className="scan-oval-ctl__row">
              <input type="checkbox" checked={voice} onChange={(e) => setVoice(e.target.checked)} />{tr('Voice guide')}
            </label>
            <label>{tr('Oval size')}
              <input type="range" min={0.6} max={1.6} step={0.05} value={oval.s} onChange={(e) => changeOval({ ...oval, s: Number(e.target.value) })} aria-label={tr('Oval size')} />
            </label>
            <label>{tr('Oval height')}
              <input type="range" min={-20} max={20} step={1} value={oval.y} onChange={(e) => changeOval({ ...oval, y: Number(e.target.value) })} aria-label={tr('Oval height')} />
            </label>
          </div>

          {debug && (
            <div className="scan-debug">
              <pre ref={debugRef}>debug on</pre>
              <button type="button" onClick={() => { const l = loggerRef.current; if (l) { l.end(null, 'export-mid-scan', lastElapsed.current); downloadScanLog(l.log); } }}>
                Export log
              </button>
            </div>
          )}

          <div className={`scan-prompt${isProblem ? ' is-problem' : ''}`} aria-live="polite">
            {stage.kind === 'starting' ? (
              <>
                {!modelWait && <div className="scan-spinner" aria-hidden="true" />}
                <p className="scan-prompt__text">
                  {!modelWait ? 'Starting camera…' : load.phase === 'download' ? 'Downloading face tracking…' : 'Preparing face tracking…'}
                </p>
                <p className="scan-prompt__th">
                  {!modelWait ? 'กำลังเปิดกล้อง' : load.phase === 'download' ? 'กำลังดาวน์โหลดระบบจับใบหน้า' : 'กำลังเตรียมระบบจับใบหน้า (ครั้งแรกอาจใช้เวลาสักครู่)'}
                </p>
                {modelWait && (
                  <div className={`scan-load${load.phase === 'download' ? '' : ' is-indeterminate'}`} role="progressbar"
                    aria-label={tr('Loading face tracking')} aria-valuemin={0} aria-valuemax={100}
                    aria-valuenow={load.phase === 'download' ? Math.round(load.fraction * 100) : undefined}>
                    <div className="scan-load__bar" style={load.phase === 'download' ? { width: `${Math.max(3, load.fraction * 100)}%` } : undefined} />
                    {load.phase === 'download' && <span className="scan-load__pct">{Math.round(load.fraction * 100)}%</span>}
                  </div>
                )}
              </>
            ) : (
              <>
                <p key={message.key} className="scan-prompt__text">{message.text}</p>
                <p className="scan-prompt__th">{message.th}</p>
                {stage.kind === 'scanning' && !isProblem && status?.phase === 'frontal' && (
                  <p className="scan-prompt__hint">Hold your phone at eye level, about an arm’s length away</p>
                )}
              </>
            )}
          </div>

          {stage.kind === 'scanning' && status && (
            <div className="scan-filmstrip" role="group" aria-label={getLang() === 'th' ? 'ภาพที่ถ่ายไว้ (แตะเพื่อถ่ายใหม่)' : 'Captured angles (tap to retake)'}>
              {([
                ['center', getLang() === 'th' ? 'หน้าตรง' : 'Center'],
                ['left', getLang() === 'th' ? 'ซ้าย' : 'Left'],
                ['right', getLang() === 'th' ? 'ขวา' : 'Right'],
                ['up', getLang() === 'th' ? 'เงยขึ้น' : 'Chin Up'],
                ['down', getLang() === 'th' ? 'ก้มลง' : 'Chin Down'],
              ] as const).map(([side, label]) => {
                const done = status.bins.some((b) => b.side === side && b.filled);
                const thumb = slotThumbs[side];
                return (
                  <button
                    key={side}
                    type="button"
                    className={`scan-slot${done ? ' is-done' : ''}`}
                    disabled={!done}
                    onClick={() => retakeSlot(side)}
                    aria-label={done ? (getLang() === 'th' ? `ถ่ายมุม${label}ใหม่` : `Retake ${label}`) : label}
                    title={done ? (getLang() === 'th' ? 'แตะเพื่อถ่ายมุมนี้ใหม่' : 'Tap to retake this angle') : label}
                  >
                    <span className="scan-slot__thumb">
                      {thumb ? <img src={thumb} alt="" /> : <span className="scan-slot__empty" aria-hidden="true" />}
                    </span>
                    <span className="scan-slot__label">{label}</span>
                  </button>
                );
              })}
            </div>
          )}
        </>
      )}

      {stage.kind === 'intro' && <Intro onStart={() => void start()} onCancel={cancel} />}
      {stage.kind === 'paused' && <PausedView onResume={() => void start(true)} onCancel={cancel} />}
      {stage.kind === 'error' && (
        <ErrorView kind={stage.error} onRetry={() => void start()} onCancel={cancel} onPhoto={(f) => void handlePhoto(f)} photoState={photoState} />
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------

function Intro({ onStart, onCancel }: { onStart(): void; onCancel(): void }) {
  return (
    <div className="scan-sheet scan-intro">
      <header className="scan-top scan-top--static">
        <button type="button" className="scan-iconbtn" onClick={onCancel} aria-label={tr('Close')}><CloseIcon /></button>
      </header>
      <div className="scan-intro__hero" aria-hidden="true">
        <svg viewBox="0 0 160 200">
          <ellipse className="hero-oval" cx="80" cy="100" rx="58" ry="76" />
          <ellipse className="hero-arc" cx="80" cy="100" rx="70" ry="88" />
          <g className="hero-face">
            <path d="M58 92 q6 -5 12 0 M90 92 q6 -5 12 0" />
            <path d="M80 98 l-4 18 h7" />
            <path d="M67 132 q13 9 26 0" />
          </g>
        </svg>
      </div>
      <h1 className="scan-title">Let’s scan your face</h1>
      <p className="scan-title-th">สแกนใบหน้า 3 มิติ</p>
      <p className="scan-lead">About 20 seconds. Follow the prompts and slowly turn your head while we capture every angle.</p>
      <ul className="scan-tips">
        <Tip icon={<SunIcon />} title="Find soft, even light" th="อยู่ในที่ที่มีแสงสว่างเพียงพอ" />
        <Tip icon={<GlassesIcon />} title="Take off your glasses" th="ถอดแว่นตา" />
        <Tip icon={<HairIcon />} title="Keep hair off your forehead" th="เปิดหน้าผากให้เห็นชัด" />
        <Tip icon={<NeutralFaceIcon />} title="Relax your face, lips closed" th="ทำหน้านิ่ง ปิดปากเบา ๆ" />
      </ul>
      <div className="scan-actions">
        <button type="button" className="scan-btn scan-btn--primary" onClick={onStart}>Start scan</button>
        <p className="scan-privacy"><LockIcon /> Processed on this device</p>
      </div>
    </div>
  );
}

function Tip({ icon, title, th }: { icon: ReactNode; title: string; th: string }) {
  return (
    <li className="scan-tip">
      <span className="scan-tip__icon">{icon}</span>
      <span><span className="scan-tip__title">{title}</span><span className="scan-tip__th">{th}</span></span>
    </li>
  );
}

const ERRORS: Record<ErrorKind, { title: string; th: string; body: string; retry: boolean }> = {
  denied: {
    title: 'Camera access is off', th: 'ยังไม่ได้อนุญาตให้ใช้กล้อง',
    body: 'We need your camera to scan your face. Tap the camera or lock icon in your browser’s address bar, allow camera access, then try again.',
    retry: true,
  },
  nocamera: {
    title: 'No front camera found', th: 'ไม่พบกล้องหน้า',
    body: 'We couldn’t find a camera on this device. You can still continue with a clear, front-facing photo.',
    retry: true,
  },
  busy: {
    title: 'Camera is busy', th: 'กล้องถูกใช้งานอยู่',
    body: 'Another app or tab is using the camera. Close it and try again.',
    retry: true,
  },
  insecure: {
    title: 'Camera needs a secure connection', th: 'ต้องใช้การเชื่อมต่อที่ปลอดภัย (HTTPS)',
    body: 'Phones only allow camera access on secure (https://) pages. Open this app through its https address, or use a photo instead.',
    retry: false,
  },
  unsupported: {
    title: 'Camera not supported here', th: 'เบราว์เซอร์นี้ไม่รองรับกล้อง',
    body: 'This browser can’t open the camera. Try Safari or Chrome, or continue with a photo.',
    retry: false,
  },
  model: {
    title: 'Couldn’t start face tracking', th: 'ไม่สามารถเริ่มระบบตรวจจับใบหน้าได้',
    body: 'The face tracker failed to load. Check your connection and try again.',
    retry: true,
  },
  unknown: {
    title: 'Something went wrong', th: 'เกิดข้อผิดพลาด',
    body: 'We couldn’t start the camera. Please try again.',
    retry: true,
  },
};

function PausedView({ onResume, onCancel }: { onResume(): void; onCancel(): void }) {
  return (
    <div className="scan-sheet scan-error" role="alert">
      <header className="scan-top scan-top--static">
        <button type="button" className="scan-iconbtn" onClick={onCancel} aria-label={tr('Close')}><CloseIcon /></button>
      </header>
      <div className="scan-error__icon" aria-hidden="true"><CameraOffIcon /></div>
      <h1 className="scan-title">Camera paused</h1>
      <p className="scan-title-th">หยุดกล้องชั่วคราว</p>
      <p className="scan-lead">The camera stopped while you were away. Your progress is saved, so carry on where you left off.</p>
      <div className="scan-actions">
        <button type="button" className="scan-btn scan-btn--primary" onClick={onResume}>Tap to continue</button>
      </div>
    </div>
  );
}

function ErrorView({ kind, onRetry, onCancel, onPhoto, photoState }: {
  kind: ErrorKind; onRetry(): void; onCancel(): void; onPhoto(file: File): void; photoState: 'idle' | 'busy' | 'noface';
}) {
  const e = ERRORS[kind];
  const fileRef = useRef<HTMLInputElement>(null);
  const busy = photoState === 'busy';
  return (
    <div className="scan-sheet scan-error" role="alert">
      <header className="scan-top scan-top--static">
        <button type="button" className="scan-iconbtn" onClick={onCancel} aria-label={tr('Close')}><CloseIcon /></button>
      </header>
      <div className="scan-error__icon" aria-hidden="true"><CameraOffIcon /></div>
      <h1 className="scan-title">{e.title}</h1>
      <p className="scan-title-th">{e.th}</p>
      <p className="scan-lead">{e.body}</p>
      <div className="scan-actions">
        {e.retry && <button type="button" className="scan-btn scan-btn--primary" onClick={onRetry}>Try again</button>}
        <button
          type="button"
          className={`scan-btn ${e.retry ? 'scan-btn--ghost' : 'scan-btn--primary'}`}
          onClick={() => fileRef.current?.click()}
          disabled={busy}
          aria-busy={busy}
        >
          {busy ? 'Reading your photo…' : 'Use a photo instead'}
        </button>
        <input
          ref={fileRef}
          className="scan-file"
          type="file"
          accept="image/*"
          tabIndex={-1}
          aria-hidden="true"
          onChange={(ev) => {
            const f = ev.currentTarget.files?.[0];
            ev.currentTarget.value = '';
            if (f) onPhoto(f);
          }}
        />
        {photoState === 'noface' && (
          <p className="scan-note" role="status">We couldn’t find a face in that photo. Try a well-lit, front-facing photo.</p>
        )}
      </div>
    </div>
  );
}

// ---- Icons (inline, stroke = currentColor) ----------------------------------------------------------

const Svg = ({ children, size = 24 }: { children: ReactNode; size?: number }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
    {children}
  </svg>
);
const Chevron = () => <Svg><path d="M15 5l-7 7 7 7" /></Svg>;
const CloseIcon = () => <Svg><path d="M6 6l12 12M18 6L6 18" /></Svg>;
const SunIcon = () => <Svg><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></Svg>;
const NeutralFaceIcon = () => <Svg><circle cx="12" cy="12" r="9" /><path d="M8.5 10h.01M15.5 10h.01M9 15.5h6" /></Svg>;
const GlassesIcon = () => <Svg><circle cx="6.5" cy="14" r="3.5" /><circle cx="17.5" cy="14" r="3.5" /><path d="M10 14h4M3 13l1.5-6M21 13l-1.5-6" /><path d="M3 3l18 18" /></Svg>;
const HairIcon = () => <Svg><path d="M5 12a7 7 0 0 1 14 0v2a7 7 0 0 1-14 0z" /><path d="M5 11c3 0 6-2 7-5 1 3 4 5 7 5" /></Svg>;
const LockIcon = () => <Svg size={14}><rect x="5" y="11" width="14" height="9" rx="2" /><path d="M8 11V8a4 4 0 0 1 8 0v3" /></Svg>;
const CameraOffIcon = () => <Svg size={40}><path d="M3 7h3l2-3h8l2 3h3v11H3z" /><circle cx="12" cy="12.5" r="3.5" /><path d="M3 3l18 18" /></Svg>;
