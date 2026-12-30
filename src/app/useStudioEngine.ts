/**
 * Thin headless engine hook for the clean-room Face Studio UI (`src/app/`).
 * Owns camera stream, 5 angle slots, live human guidance phrase, burst capture,
 * photo upload, off-thread reconstruction, and plain-language measurement state.
 * Zero JSX or CSS; 100% local in-browser processing.
 */
import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from 'react';
import type { FaceModel, ScanResult } from '../core/types';
import { publicUrl } from '../basePath';
import { hasConsent, recordConsent } from '../chom/consent';
import { track } from '../core/analytics';
import { setLang as setGlobalLang, useLang, type Lang } from '../i18n';
import { makeRunGuard, safeLocalStorage } from '../runGuard';
import { saveCameraProfile, setAssumedVfovDeg } from '../cameraModel';
import { safeStorage } from '../ui/hooks';
import { currentPrefetchPolicy } from '../prefetch';
import {
  getPreferredEngine,
  setPreferredEngine,
  type EngineMode,
} from '../reconstruct/cgfProduction';
import { CaptureController, type BinSide, type ScanStatus } from '../scan/captureController';
import { BurstMedianBuffer } from '../scan/burstMedian';
import { MIN_RECOMMENDED_DISTANCE_CM } from '../scan/liveGuidanceBridge';
import {
  acquireVideo,
  detectVideoFrame,
  leaseVideo,
  preloadDetector,
  unpackResult,
} from '../scan/detector';
import { grabCrop, grabFrame, grabThumb } from '../scan/frameGrab';
import { toCanvas } from '../core/image';
import { faceRect, measureFace, QUALITY_CROP_SIDE } from '../scan/quality';
import { detectPhoto } from '../scan/photo';
import { extractPortraitMetrics, type PortraitMetrics } from './measurements';
import { AutoCaptureGate, sampleCaptureFrame } from '../modules_v2/autoCapture';
import { reconstructViaV2Worker } from './modulesV2Bridge';
import { GlrLiteRtWorkerClient } from '../reconstruct/glrLiteRtWorkerClient';

export type AppStage = 'welcome' | 'capture' | 'building' | 'result';
export type SlotId = BinSide;

export const ANGLE_SLOTS: readonly { id: SlotId; labelEn: string; labelTh: string }[] = [
  { id: 'center', labelEn: 'Center', labelTh: 'หน้าตรง' },
  { id: 'left', labelEn: 'Left', labelTh: 'ซ้าย' },
  { id: 'right', labelEn: 'Right', labelTh: 'ขวา' },
  { id: 'up', labelEn: 'Up', labelTh: 'เงยหน้า' },
  { id: 'down', labelEn: 'Down', labelTh: 'ก้มหน้า' },
];

export interface OvalAdjust { s: number; y: number }

export interface CaptureState {
  ready: boolean;
  cameraError: string | null;
  progress: number;
  activeSlot: SlotId;
  filledSlots: Record<SlotId, boolean>;
  slotThumbs: Partial<Record<SlotId, string>>;
  hint: string;
  faceDetected: boolean;
  tooClose: boolean;
  aligned: boolean;
  yawDeg: number;
  pitchDeg: number;
  canFinish: boolean;
}

const DEMO_FACE_URL = publicUrl('demo/demo-face-2.jpg');
const DEMO_LANDMARKS_URL = publicUrl('demo/demo-face-2.landmarks.json');
const PROFILE_FIT_LIMIT_MS = 30_000;
const DETECT_INTERVAL_MS = 60;

const EMPTY_FILLED: Record<SlotId, boolean> = {
  center: false,
  left: false,
  right: false,
  up: false,
  down: false,
};

function loadReconstruct() {
  return import('../reconstruct');
}

async function loadDemoLandmarks(): Promise<{ landmarks: Float32Array; transform: Float32Array | null } | undefined> {
  try {
    const res = await fetch(DEMO_LANDMARKS_URL);
    if (!res.ok) return undefined;
    const j = (await res.json()) as { landmarks?: number[]; transform?: number[] | null };
    if (!Array.isArray(j.landmarks) || j.landmarks.length < 468 * 3) return undefined;
    return {
      landmarks: Float32Array.from(j.landmarks),
      transform: Array.isArray(j.transform) && j.transform.length === 16 ? Float32Array.from(j.transform) : null,
    };
  } catch {
    return undefined;
  }
}

let cachedDemoModel: Promise<FaceModel> | null = null;
function buildDemoModel(onProgress?: (stage: string, fraction: number) => void): Promise<FaceModel> {
  if (!cachedDemoModel) {
    cachedDemoModel = (async () => {
      const res = await fetch(DEMO_FACE_URL);
      if (!res.ok) throw new Error(`demo photo ${res.status}`);
      const known = await loadDemoLandmarks();
      const result = await detectPhoto(await res.blob(), { background: true, known });
      if (!result || result.views.length === 0) throw new Error('no face in demo photo');
      return reconstructViaV2Worker({ ...result, source: 'photo' }, (s, f) => onProgress?.(s, f));
    })();
    cachedDemoModel.catch(() => { cachedDemoModel = null; });
  }
  return cachedDemoModel;
}

function friendlyCoachPhrase(status: ScanStatus, tooClose: boolean, th: boolean): string {
  if (!status.faceDetected) return th ? 'ขยับใบหน้าให้อยู่ในกรอบ' : 'Center your face inside the ring';
  if (tooClose) return th ? 'ขยับกล้องออกอีกเล็กน้อย (ช่วงแขน)' : 'A little further back';
  const k = status.problem?.key ?? status.instruction.key;
  switch (k) {
    case 'back': return th ? 'ขยับกล้องออกอีกเล็กน้อย' : 'A little further back';
    case 'closer': return th ? 'ขยับเข้ามาใกล้อีกนิด' : 'Move a little closer';
    case 'center':
    case 'findFace': return th ? 'จัดใบหน้าให้อยู่กึ่งกลาง' : 'Center your face';
    case 'dark': return th ? 'หันเข้าหาแสงที่นุ่มและสว่างกว่า' : 'Find slightly brighter light';
    case 'bright': return th ? 'เลี่ยงแสงจ้าโดยตรง' : 'Step out of harsh light';
    case 'fast':
    case 'hold': return th ? 'ถือให้นิ่งสักครู่' : 'Hold steady for a moment';
    case 'eyes': return th ? 'ลืมตาและมองกล้อง' : 'Open your eyes and look ahead';
    case 'mouth': return th ? 'ผ่อนคลายใบหน้าและปิดปากเบา ๆ' : 'Relax your face gently';
    case 'upright': return th ? 'ตั้งศีรษะให้ตรง' : 'Keep your head upright';
    case 'lookStraight':
    case 'faceCamera': return th ? 'มองตรงเข้าหากล้อง' : 'Look straight ahead';
    case 'turnLeft':
    case 'furtherLeft':
    case 'backLeft': return th ? 'หันศีรษะไปทางซ้ายช้า ๆ' : 'Turn slightly left';
    case 'turnRight':
    case 'furtherRight':
    case 'backRight': return th ? 'หันศีรษะไปทางขวาช้า ๆ' : 'Turn slightly right';
    case 'chinUp':
    case 'lessDown': return th ? 'เงยคางขึ้นเล็กน้อย' : 'Tilt your chin slightly up';
    case 'chinDown':
    case 'lessUp': return th ? 'ก้มคางลงเล็กน้อย' : 'Tilt your chin slightly down';
    case 'done': return th ? 'ครบทุกมุมแล้ว' : 'All angles captured';
    default:
      if (status.phase === 'frontal') return th ? 'มองตรงเข้าหากล้อง' : 'Look straight ahead';
      if (status.phase === 'left') return th ? 'หันศีรษะไปทางซ้ายช้า ๆ' : 'Turn slightly left';
      if (status.phase === 'right') return th ? 'หันศีรษะไปทางขวาช้า ๆ' : 'Turn slightly right';
      if (status.phase === 'up') return th ? 'เงยคางขึ้นเล็กน้อย' : 'Tilt your chin slightly up';
      if (status.phase === 'down') return th ? 'ก้มคางลงเล็กน้อย' : 'Tilt your chin slightly down';
      return th ? 'กำลังจัดมุม…' : 'Hold steady';
  }
}

export interface UseStudioEngineReturn {
  stage: AppStage;
  lang: Lang;
  setLang(l: Lang): void;
  error: string | null;
  clearError(): void;
  consentOpen: boolean;
  acceptConsent(): void;
  cancelConsent(): void;
  /** Video element ref attached by CaptureView. */
  videoRef: RefObject<HTMLVideoElement | null>;
  capture: CaptureState;
  oval: OvalAdjust;
  setOval(next: OvalAdjust): void;
  buildStatus: { phrase: string; fraction: number | null };
  model: FaceModel | null;
  previousModel: FaceModel | null;
  metrics: PortraitMetrics | null;
  engineMode: EngineMode;
  autoSnap: boolean;
  toggleAutoSnap(): void;
  switchEngine(mode: EngineMode): void;
  startCamera(): void;
  stopAndGoHome(): void;
  retakeSlot(slot: SlotId): void;
  snapNow(): void;
  finishCaptureNow(): void;
  uploadPhotos(files: FileList | File[]): void;
  openSample(): void;
}

export function useStudioEngine(): UseStudioEngineReturn {
  const lang = useLang();
  const th = lang === 'th';

  const [stage, setStage] = useState<AppStage>('welcome');
  const [error, setError] = useState<string | null>(null);
  const [consentAction, setConsentAction] = useState<null | (() => void)>(null);
  const [buildStatus, setBuildStatus] = useState<{ phrase: string; fraction: number | null }>({
    phrase: 'Preparing…',
    fraction: null,
  });
  const [model, setModel] = useState<FaceModel | null>(null);
  const [previousModel, setPreviousModel] = useState<FaceModel | null>(null);
  const [autoSnap, setAutoSnap] = useState(true);
  const autoSnapRef = useRef(true);
  autoSnapRef.current = autoSnap;
  const autoGateRef = useRef<AutoCaptureGate>(new AutoCaptureGate());
  const toggleAutoSnap = useCallback(() => {
    setAutoSnap((prev) => {
      const next = !prev;
      if (next) autoGateRef.current.reset();
      return next;
    });
  }, []);
  const commitModel = useCallback((next: FaceModel) => {
    setModel((prev) => {
      if (prev && prev !== next) setPreviousModel(prev);
      return next;
    });
  }, []);
  const [engineMode, setEngineMode] = useState<EngineMode>(() => getPreferredEngine());
  const [oval, setOvalState] = useState<OvalAdjust>(() => {
    try {
      const raw = localStorage.getItem('chom.ovalAdjust');
      const v = raw ? JSON.parse(raw) : null;
      if (v && typeof v.s === 'number' && typeof v.y === 'number') {
        return { s: Math.min(1.6, Math.max(0.6, v.s)), y: Math.min(20, Math.max(-20, v.y)) };
      }
    } catch { /* storage unavailable */ }
    return { s: 1, y: 0 };
  });
  const setOval = useCallback((next: OvalAdjust) => {
    const clamped = { s: Math.min(1.6, Math.max(0.6, next.s)), y: Math.min(20, Math.max(-20, next.y)) };
    setOvalState(clamped);
    try { localStorage.setItem('chom.ovalAdjust', JSON.stringify(clamped)); } catch { /* storage unavailable */ }
  }, []);

  const [capture, setCapture] = useState<CaptureState>({
    ready: false,
    cameraError: null,
    progress: 0,
    activeSlot: 'center',
    filledSlots: { ...EMPTY_FILLED },
    slotThumbs: {},
    hint: th ? 'กำลังเปิดกล้อง…' : 'Opening camera…',
    faceDetected: false,
    tooClose: false,
    aligned: false,
    yawDeg: 0,
    pitchDeg: 0,
    canFinish: false,
  });

  const jobRef = useRef(0);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const ctrlRef = useRef<CaptureController | null>(null);
  const burstRef = useRef<BurstMedianBuffer>(new BurstMedianBuffer(5));
  const timerRef = useRef<number | null>(null);
  const leaseRef = useRef<(() => void) | null>(null);
  const glrProbeRef = useRef<GlrLiteRtWorkerClient | null>(null);
  const glrCapturedSidesRef = useRef<Set<BinSide>>(new Set());
  const manualSnapRef = useRef(false);
  const finishingRef = useRef(false);
  const thRef = useRef(th);
  thRef.current = th;

  const metrics = useMemo(() => (model ? extractPortraitMetrics(model) : null), [model]);

  // Warm up detector & CGF-Net weights silently while reading the welcome screen.
  useEffect(() => {
    track('app_open', { standalone: window.matchMedia?.('(display-mode: standalone)').matches ?? false });
    const policy = currentPrefetchPolicy();
    if (policy.tracker) preloadDetector().catch(() => {});
    const t = window.setTimeout(() => {
      if (policy.chunks) {
        loadReconstruct().then((m) => m.prefetchCgfProductionModel()).catch(() => {});
      }
      if (policy.demo) {
        buildDemoModel().catch(() => {});
      }
    }, 1800);
    return () => window.clearTimeout(t);
  }, []);

  useEffect(() => {
    ctrlRef.current?.setGuide({ cx: 0.5, cy: 0.48 + oval.y / 100, w: 0.5 * oval.s, h: 0.68 * oval.s });
  }, [oval]);

  const stopCamera = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    leaseRef.current?.();
    leaseRef.current = null;
    streamRef.current?.getTracks().forEach((tr) => tr.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  }, []);

  useEffect(() => () => stopCamera(), [stopCamera]);

  const runReconstruction = useCallback(async (scan: ScanResult, id: number) => {
    setStage('building');
    setBuildStatus({
      phrase: thRef.current ? 'กำลังปั้นโมเดลใบหน้า 3 มิติ…' : 'Shaping your 3D portrait…',
      fraction: 0.08,
    });
    try {
      const built = await reconstructViaV2Worker(scan, (_s, f) => {
        if (jobRef.current !== id) return;
        const pct = Math.max(0.08, Math.min(0.95, f));
        setBuildStatus({
          phrase: pct < 0.45
            ? (thRef.current ? 'กำลังจัดวางมุมทั้ง 5…' : 'Aligning your five angles…')
            : pct < 0.8
              ? (thRef.current ? 'กำลังสร้างรูปทรง 3 มิติ…' : 'Sculpting facial contours…')
              : (thRef.current ? 'กำลังเก็บรายละเอียดผิว…' : 'Finishing surface details…'),
          fraction: pct,
        });
      });

      const fitGuard = makeRunGuard('chom.profileFit', 'profileFit', safeLocalStorage(), location.search);
      if (scan.source !== 'photo' && fitGuard.allowed()) {
        if (jobRef.current === id) {
          setBuildStatus({
            phrase: thRef.current ? 'กำลังปรับความคมชัดด้านข้าง…' : 'Refining side profile…',
            fraction: 0.97,
          });
        }
        try {
          const { refineProfile } = await import('../reconstruct/profileRefine');
          await Promise.race([
            refineProfile(built),
            new Promise<void>((resolve) => window.setTimeout(resolve, PROFILE_FIT_LIMIT_MS)),
          ]);
          fitGuard.ok();
        } catch {
          fitGuard.ok();
        }
      }

      if (built.stats.cameraVfovDeg !== undefined) {
        setAssumedVfovDeg(built.stats.cameraVfovDeg);
        if (scan.cameraLabel) saveCameraProfile(safeStorage, { vfovDeg: built.stats.cameraVfovDeg, label: scan.cameraLabel });
      } else {
        setAssumedVfovDeg(undefined);
      }

      if (jobRef.current !== id) return;
      track('reconstruct_done', { source: scan.source, views: scan.views.length });
      setModel(built);
      setStage('result');
    } catch (err) {
      console.error(err);
      if (jobRef.current === id) {
        setError(thRef.current ? 'ไม่สามารถสร้างโมเดล 3 มิติได้ กรุณาลองอีกครั้งในที่แสงสม่ำเสมอ' : "Couldn't build your 3D portrait. Please try again in even lighting.");
        setStage('welcome');
      }
    }
  }, []);

  const finishWithController = useCallback(() => {
    const ctrl = ctrlRef.current;
    if (!ctrl || finishingRef.current) return;
    const res = ctrl.finish();
    if (!res || res.views.length === 0) return;
    finishingRef.current = true;
    stopCamera();
    const id = ++jobRef.current;
    const glrProbe = glrProbeRef.current;
    void (async () => {
      if (glrProbe) {
        try {
          // Photos 1..4 were submitted at capture time; only in-flight slot work remains here.
          await glrProbe.waitAll();
        } catch (err) {
          console.warn('Optional GLR slot probe did not finish; continuing with the production detector.', err);
        }
      }
      await runReconstruction(res, id);
    })();
  }, [runReconstruction, stopCamera]);

  // Camera capture loop while `stage === 'capture'`.
  useEffect(() => {
    if (stage !== 'capture') {
      stopCamera();
      return;
    }
    let alive = true;
    finishingRef.current = false;
    burstRef.current.reset();
    const ctrl = new CaptureController();
    ctrl.setGuide({ cx: 0.5, cy: 0.48 + oval.y / 100, w: 0.5 * oval.s, h: 0.68 * oval.s });
    ctrlRef.current = ctrl;
    const glrProbeEnabled = new URLSearchParams(window.location.search).get('glr-probe') === '1';
    glrCapturedSidesRef.current.clear();
    setCapture({
      ready: false,
      cameraError: null,
      progress: 0,
      activeSlot: 'center',
      filledSlots: { ...EMPTY_FILLED },
      slotThumbs: {},
      hint: thRef.current ? 'กำลังเปิดกล้อง…' : 'Opening camera…',
      faceDetected: false,
      tooClose: false,
      aligned: false,
      yawDeg: 0,
      pitchDeg: 0,
      canFinish: false,
    });

    (async () => {
      if (!navigator.mediaDevices?.getUserMedia) {
        if (alive) setCapture((c) => ({ ...c, cameraError: thRef.current ? 'เบราว์เซอร์นี้ไม่รองรับกล้อง ลองอัปโหลด 5 รูปแทน' : 'Camera unavailable here. Try choosing 5 photos instead.' }));
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        if (!alive) { stream.getTracks().forEach((tr) => tr.stop()); return; }
        streamRef.current = stream;
        const vid = videoRef.current;
        if (vid) {
          vid.srcObject = stream;
          await vid.play().catch(() => {});
        }
        const release = leaseVideo();
        leaseRef.current = release;
        await acquireVideo();
        if (!alive) return;
        if (glrProbeEnabled) {
          const glrProbe = new GlrLiteRtWorkerClient({ wasmPath: publicUrl('litert/wasm/'), modelUrl: publicUrl('models/glr_head_small_fp16.tflite'), wasmThreads: false, numThreads: 1 });
          glrProbeRef.current = glrProbe;
          try {
            await glrProbe.ready;
            await glrProbe.warmup();
          } catch (err) {
            console.warn('Optional GLR worker failed to initialize; continuing with the production detector.', err);
            glrProbe.dispose();
            if (glrProbeRef.current === glrProbe) glrProbeRef.current = null;
          }
        }
        if (!alive) return;
        setCapture((c) => ({ ...c, ready: true, hint: thRef.current ? 'มองตรงเข้าหากล้อง' : 'Look straight ahead' }));

        const tick = () => {
          if (!alive || finishingRef.current) return;
          const v = videoRef.current;
          if (!v || v.readyState < 2 || v.videoWidth === 0) return;
          const now = performance.now();
          let raw: ReturnType<typeof detectVideoFrame> = null;
          try { raw = detectVideoFrame(v, now); } catch { raw = null; }
          const unpacked = raw ? unpackResult(raw) : { faceCount: 0, landmarks: null, transform: null };
          let smoothedLandmarks: Float32Array | null = null;
          if (unpacked.landmarks) {
            smoothedLandmarks = burstRef.current.push(Float32Array.from(unpacked.landmarks), now);
          } else {
            burstRef.current.reset();
          }
          const crop = smoothedLandmarks
            ? grabCrop(v, faceRect(smoothedLandmarks, v.videoWidth, v.videoHeight), QUALITY_CROP_SIDE)
            : null;
          const quality = crop ? measureFace(crop) : null;

          let distCm: number | null = null;
          if (unpacked.transform && unpacked.transform.length >= 16) {
            const tz = -unpacked.transform[14];
            if (Number.isFinite(tz) && tz > 10 && tz < 300) distCm = tz;
          }
          const tooClose = distCm !== null && distCm < MIN_RECOMMENDED_DISTANCE_CM;

          let capturedThumb: { side: SlotId; url: string } | null = null;
          const activePhaseSide: SlotId = 'center';
          const status = ctrl.update(
            {
              timestamp: now,
              faceCount: unpacked.faceCount,
              landmarks: smoothedLandmarks,
              transform: unpacked.transform,
              frameWidth: v.videoWidth,
              frameHeight: v.videoHeight,
              quality,
            },
            () => {
              const full = grabFrame(v);
              try {
                const thumbImg = grabThumb(v);
                const c = document.createElement('canvas');
                toCanvas(thumbImg, c);
                capturedThumb = { side: activePhaseSide, url: c.toDataURL('image/jpeg', 0.72) };
              } catch {
                /* thumbnail optional */
              }
              return full;
            },
            () => grabThumb(v),
          );

          if (glrProbeEnabled && status.capturedBin && glrProbeRef.current) {
            const side = status.bins.find((bin) => bin.id === status.capturedBin)?.side;
            const captured = ctrl.views().find((view) => view.id.startsWith(`${status.capturedBin}-`));
            if (side && captured && !glrCapturedSidesRef.current.has(side)) {
              glrCapturedSidesRef.current.add(side);
              const points = new Float64Array(478 * 2);
              for (let i = 0; i < 478; i++) {
                points[i * 2] = captured.landmarks[i * 3]! * captured.image.width;
                points[i * 2 + 1] = captured.landmarks[i * 3 + 1]! * captured.image.height;
              }
              const slotIndex = ANGLE_SLOTS.findIndex((slot) => slot.id === side);
              void glrProbeRef.current.onPhotoSlotCaptured(slotIndex, captured.image.data, captured.image.width, captured.image.height, points)
                .catch((err) => console.warn(`Optional GLR slot ${side} failed.`, err));
            }
          }

          if (autoSnapRef.current && smoothedLandmarks && !tooClose) {
            try {
              const sample = sampleCaptureFrame({
                timeMs: now,
                width: v.videoWidth,
                height: v.videoHeight,
                landmarks: smoothedLandmarks,
                transform: unpacked.transform ?? undefined,
              });
              const ev = autoGateRef.current.update({ ...sample, sharpness: Math.max(sample.sharpness, 0.45) });
              if (ev) manualSnapRef.current = true;
            } catch {
              /* non-fatal auto-snap gate check */
            }
          }

          if (manualSnapRef.current && smoothedLandmarks) {
            manualSnapRef.current = false;
            try {
              const thumbImg = grabThumb(v);
              const c = document.createElement('canvas');
              toCanvas(thumbImg, c);
              const side: SlotId =
                status.phase === 'frontal' ? 'center'
                  : status.phase === 'done' ? 'down'
                    : status.phase;
              capturedThumb = { side, url: c.toDataURL('image/jpeg', 0.72) };
            } catch {
              /* optional */
            }
          }

          const filledSlots: Record<SlotId, boolean> = { ...EMPTY_FILLED };
          for (const b of status.bins) {
            if (b.filled) filledSlots[b.side] = true;
          }
          const activeSlot: SlotId =
            status.phase === 'frontal' ? 'center'
              : status.phase === 'done' ? 'down'
                : status.phase;

          const thumbSide = capturedThumb ? (capturedThumb.side === 'center' && activeSlot !== 'center' ? activeSlot : capturedThumb.side) : null;

          setCapture((prev) => ({
            ...prev,
            ready: true,
            progress: status.progress,
            activeSlot,
            filledSlots,
            slotThumbs: capturedThumb && thumbSide ? { ...prev.slotThumbs, [thumbSide]: capturedThumb.url } : prev.slotThumbs,
            hint: friendlyCoachPhrase(status, tooClose, thRef.current),
            faceDetected: status.faceDetected,
            tooClose,
            aligned: status.faceDetected && !tooClose && !status.problem,
            yawDeg: status.pose?.yawDeg ?? 0,
            pitchDeg: status.pose?.pitchDeg ?? 0,
            canFinish: status.canFinish,
          }));

          if (status.done) {
            finishWithController();
          }
        };

        timerRef.current = window.setInterval(tick, DETECT_INTERVAL_MS);
      } catch (err) {
        console.warn('Camera start failed', err);
        if (alive) {
          setCapture((c) => ({
            ...c,
            cameraError: thRef.current
              ? 'ไม่สามารถเข้าถึงกล้องได้ กรุณาอนุญาตการใช้กล้อง หรือเลือก 5 รูปแทน'
              : 'Camera access was blocked. Allow camera access or choose 5 photos instead.',
          }));
        }
      }
    })();

    return () => {
      alive = false;
      stopCamera();
      glrProbeRef.current?.dispose();
      glrProbeRef.current = null;
    };
  }, [stage, stopCamera, finishWithController]);

  const withConsent = useCallback((action: () => void) => {
    if (hasConsent()) action();
    else setConsentAction(() => action);
  }, []);

  const acceptConsent = useCallback(() => {
    const fn = consentAction;
    recordConsent();
    track('consent', { accepted: true });
    setConsentAction(null);
    fn?.();
  }, [consentAction]);

  const cancelConsent = useCallback(() => setConsentAction(null), []);

  const startCamera = useCallback(() => {
    withConsent(() => {
      setError(null);
      jobRef.current++;
      track('scan_start');
      setStage('capture');
    });
  }, [withConsent]);

  const stopAndGoHome = useCallback(() => {
    jobRef.current++;
    stopCamera();
    setStage('welcome');
  }, [stopCamera]);

  const retakeSlot = useCallback((slot: SlotId) => {
    const ctrl = ctrlRef.current;
    if (!ctrl) return;
    ctrl.clearSide(slot);
    glrCapturedSidesRef.current.delete(slot);
    setCapture((prev) => {
      const nextThumbs = { ...prev.slotThumbs };
      delete nextThumbs[slot];
      return {
        ...prev,
        activeSlot: slot,
        filledSlots: { ...prev.filledSlots, [slot]: false },
        slotThumbs: nextThumbs,
      };
    });
  }, []);

  const snapNow = useCallback(() => {
    manualSnapRef.current = true;
  }, []);

  const finishCaptureNow = useCallback(() => {
    finishWithController();
  }, [finishWithController]);

  const uploadPhotos = useCallback((files: FileList | File[]) => {
    const list = Array.from(files).slice(0, 5);
    if (list.length === 0) return;
    withConsent(() => {
      const id = ++jobRef.current;
      setError(null);
      setStage('building');
      setBuildStatus({
        phrase: thRef.current ? 'กำลังวิเคราะห์รูปภาพของคุณ…' : 'Reading your photos…',
        fraction: 0.05,
      });
      (async () => {
        try {
          const views: ScanResult['views'] = [];
          let base: ScanResult | null = null;
          for (let i = 0; i < list.length; i++) {
            if (jobRef.current !== id) return;
            const res = await detectPhoto(list[i]);
            if (res && res.views.length > 0) {
              views.push(...res.views);
              if (!base) base = res;
            }
            setBuildStatus({
              phrase: thRef.current ? `กำลังอ่านรูปที่ ${i + 1} จาก ${list.length}…` : `Reading photo ${i + 1} of ${list.length}…`,
              fraction: ((i + 1) / list.length) * 0.35,
            });
          }
          if (jobRef.current !== id) return;
          if (!base || views.length === 0) {
            setError(thRef.current ? 'ไม่พบใบหน้าในรูปภาพ กรุณาใช้รูปที่สว่างและเห็นใบหน้าชัดเจน' : "We couldn't find a face in those photos. Try clear, well-lit portraits.");
            setStage('welcome');
            return;
          }
          track('photo_upload');
          await runReconstruction({ ...base, views, source: views.length >= 5 ? 'scan' : 'photo' }, id);
        } catch (err) {
          console.error(err);
          if (jobRef.current === id) {
            setError(thRef.current ? 'ไม่สามารถอ่านไฟล์รูปภาพได้ กรุณาใช้ JPG หรือ PNG' : "Couldn't read those files. Please use JPG or PNG photos.");
            setStage('welcome');
          }
        }
      })();
    });
  }, [runReconstruction, withConsent]);

  const openSample = useCallback(() => {
    const id = ++jobRef.current;
    setError(null);
    setStage('building');
    setBuildStatus({
      phrase: thRef.current ? 'กำลังเตรียมใบหน้าตัวอย่าง…' : 'Loading sample portrait…',
      fraction: 0.25,
    });
    (async () => {
      try {
        const m = await buildDemoModel((_s, f) => {
          if (jobRef.current === id) setBuildStatus({ phrase: thRef.current ? 'กำลังเตรียมใบหน้าตัวอย่าง…' : 'Shaping sample portrait…', fraction: f });
        });
        if (jobRef.current !== id) return;
        track('sample_open', { kind: 'photo' });
        commitModel(m);
        setStage('result');
        return;
      } catch (err) {
        console.warn('Photo demo unavailable, using procedural sample', err);
      }
      try {
        const { createSampleFace } = await loadReconstruct();
        if (jobRef.current !== id) return;
        track('sample_open', { kind: 'procedural' });
        commitModel(createSampleFace());
        setStage('result');
      } catch (err) {
        console.error(err);
        if (jobRef.current === id) {
          setError(thRef.current ? 'ไม่สามารถโหลดใบหน้าตัวอย่างได้' : "Couldn't load the sample portrait.");
          setStage('welcome');
        }
      }
    })();
  }, []);

  const switchEngine = useCallback((mode: EngineMode) => {
    setPreferredEngine(mode);
    setEngineMode(mode);
    if (typeof window !== 'undefined') window.location.reload();
  }, []);

  return {
    stage,
    lang,
    setLang: setGlobalLang,
    error,
    clearError: () => setError(null),
    consentOpen: consentAction !== null,
    acceptConsent,
    cancelConsent,
    videoRef,
    capture,
    oval,
    setOval,
    buildStatus,
    model,
    previousModel,
    metrics,
    engineMode,
    autoSnap,
    toggleAutoSnap,
    switchEngine,
    startCamera,
    stopAndGoHome,
    retakeSlot,
    snapNow,
    finishCaptureNow,
    uploadPhotos,
    openSample,
  };
}
