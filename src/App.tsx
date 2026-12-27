/**
 * App shell: a small state machine
 *   welcome -> (scan | upload | sample) -> processing -> studio
 * Heavy modules (MediaPipe scan, three.js studio, reconstruction) are code-split and
 * prefetched while the user reads the welcome screen.
 */
import { currentPrefetchPolicy } from './prefetch';
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import type { FaceModel, ScanResult } from './core/types';
import { WelcomeScreen } from './screens/WelcomeScreen';
import { ProcessingScreen } from './screens/ProcessingScreen';
import { ErrorBoundary } from './ui/ErrorBoundary';
import { track } from './core/analytics';
import { hasConsent, recordConsent } from './chom/consent';
import { Dialog } from './ui/Dialog';
import { getLang, useLang } from './i18n';
import { makeRunGuard, safeLocalStorage } from './runGuard';
import { runProfileFit } from './reconstruct/profileFitRun';
import { publicUrl } from './basePath';
import { saveCameraProfile, setAssumedVfovDeg } from './cameraModel';
import { safeStorage } from './ui/hooks';

const loadScan = () => import('./scan');
const loadReconstruct = () => import('./reconstruct');
const loadStudio = () => import('./studio/StudioScreen');

const ScanScreen = lazy(() => loadScan().then((m) => ({ default: m.ScanScreen })));
const StudioScreen = lazy(() => loadStudio().then((m) => ({ default: m.StudioScreen })));

type Phase =
  | { kind: 'welcome'; error?: string }
  | { kind: 'scan' }
  | { kind: 'processing'; title: string; stage: string; fraction: number | null }
  | { kind: 'studio'; model: FaceModel; key: number };

/** Yield so React can paint the new stage text before heavy work. Falls back to a timer because rAF never fires in a hidden tab. */
const nextFrame = () => new Promise<void>((resolve) => {
  let done = false;
  const go = () => { if (!done) { done = true; setTimeout(resolve, 0); } };
  requestAnimationFrame(go);
  setTimeout(go, 120);
});
const wait = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

/** The post-scan profile fit may take at most this long; after that the model is used as it is. */
const PROFILE_FIT_LIMIT_MS = 30_000;
const DEMO_FACE_URL = publicUrl('demo/demo-face-2.jpg');
/**
 * Face landmarks of the demo photo, computed once (same detector, same decode) and shipped with it: building
 * the demo face then never touches the live face tracker. Before this, the background demo build switched the
 * shared tracker to still-image mode, which could strand a scan on "Preparing face tracking..." (and on a phone
 * a mode switch costs a graph re-initialisation either way).
 */
const DEMO_LANDMARKS_URL = publicUrl('demo/demo-face-2.landmarks.json');
async function loadDemoLandmarks(): Promise<{ landmarks: Float32Array; transform: Float32Array | null } | undefined> {
  try {
    const res = await fetch(DEMO_LANDMARKS_URL);
    if (!res.ok) return undefined;
    const j = (await res.json()) as { landmarks?: number[]; transform?: number[] | null };
    if (!Array.isArray(j.landmarks) || j.landmarks.length < 468 * 3) return undefined;
    return { landmarks: Float32Array.from(j.landmarks), transform: Array.isArray(j.transform) && j.transform.length === 16 ? Float32Array.from(j.transform) : null };
  } catch { return undefined; }
}

/**
 * The photo demo face, built once per session (detect + reconstruct in the worker) and reused, so
 * "Try with a sample face" is instant after the first time, and usually instant the first time too
 * because the app starts building it in the background while the welcome screen is idle.
 */
let demoModel: Promise<FaceModel> | null = null;
function buildDemoModel(onProgress?: (stage: string, fraction: number) => void): Promise<FaceModel> {
  if (!demoModel) {
    demoModel = (async () => {
      const [{ detectPhoto }, { reconstructOffThread }] = await Promise.all([loadScan(), loadReconstruct()]);
      const res = await fetch(DEMO_FACE_URL);
      if (!res.ok) throw new Error(`demo photo ${res.status}`);
      // Known landmarks: no tracker needed. Without them, detect as BACKGROUND work (never steals a live scan).
      const known = await loadDemoLandmarks();
      const result = await detectPhoto(await res.blob(), { background: true, known });
      if (!result || result.views.length === 0) throw new Error('no face in demo photo');
      return reconstructOffThread({ ...result, source: 'photo' }, (s, f) => demoProgress?.(s, f));
    })();
    demoModel.catch(() => { demoModel = null; }); // allow a retry later
  }
  if (onProgress) demoProgress = onProgress;
  return demoModel;
}
let demoProgress: ((stage: string, fraction: number) => void) | null = null;
const MSG_NO_FACE = "We couldn't find a face in that photo. Try a well-lit, front-facing photo with your whole face visible.";
const MSG_BUILD_FAILED = 'Something went wrong while building your 3D face. Please try again in soft, even light.';
const MSG_BAD_FILE = "We couldn't read that file. Use a JPG or PNG photo.";
const MSG_LOAD_FAILED = "Couldn't load that part of the app. Check your connection and try again.";

export default function App() {
  useLang();
  const [phase, setPhase] = useState<Phase>({ kind: 'welcome' });
  /** Action waiting for face-data consent (scan or a chosen photo). */
  const [consentFor, setConsentFor] = useState<null | (() => void)>(null);
  const withConsent = useCallback((action: () => void) => {
    if (hasConsent()) action();
    else setConsentFor(() => action);
  }, []);
  /** Incremented whenever a job is started or abandoned so stale async results are ignored. */
  const job = useRef(0);
  const modelKey = useRef(0);

  // Warm up the face detector and prefetch the studio chunk while the user reads the welcome screen (unless Save-Data or a slow
  // connection says the 18 MB tracker should wait until a scan or photo is actually started: see prefetch.ts).
  useEffect(() => {
    track('app_open', { standalone: window.matchMedia?.('(display-mode: standalone)').matches ?? false });
    const policy = currentPrefetchPolicy();
    if (policy.tracker) loadScan().then((m) => m.preloadDetector()).catch(() => { /* retried when scanning */ });
    const idle = (cb: () => void) => {
      if (typeof window.requestIdleCallback === 'function') window.requestIdleCallback(cb, { timeout: 2500 });
      else setTimeout(cb, 1200);
    };
    if (policy.chunks) idle(() => {
      loadStudio().catch(() => {});
      loadReconstruct().then((m) => m.prefetchCgfProductionModel()).catch(() => {});
    });
    // Prepare the demo face in the background (runs in the reconstruction worker).
    const t = policy.demo ? window.setTimeout(() => idle(() => { buildDemoModel().catch(() => {}); }), 2500) : 0;
    return () => window.clearTimeout(t);
  }, []);

  const goWelcome = useCallback((error?: string) => {
    job.current++;
    setPhase({ kind: 'welcome', error });
  }, []);

  // ---- Browser history: the system Back gesture (Android) / browser Back maps to the in-app Back.
  // One history entry is pushed while the user is away from Welcome. Popping it cancels scan /
  // processing, and in the studio asks the studio (which confirms before discarding edits).
  const studioBack = useRef<(() => void) | null>(null);
  const bindStudioBack = useCallback((fn: (() => void) | null) => { studioBack.current = fn; }, []);
  const pushed = useRef(false);
  const ignorePop = useRef(false);
  const phaseKind = useRef(phase.kind);
  phaseKind.current = phase.kind;
  useEffect(() => {
    if (phase.kind !== 'welcome' && !pushed.current) {
      try { history.pushState({ chom: 'app' }, ''); pushed.current = true; } catch { /* sandboxed */ }
    } else if (phase.kind === 'welcome' && pushed.current) {
      // Left via an in-app action: drop our entry so Back from Welcome leaves the app as expected.
      pushed.current = false;
      ignorePop.current = true;
      history.back();
    }
  }, [phase.kind]);
  useEffect(() => {
    const onPop = () => {
      if (ignorePop.current) { ignorePop.current = false; return; }
      pushed.current = false;
      if (phaseKind.current === 'studio' && studioBack.current) {
        // Stay on the page; the studio decides (exit right away when pristine, otherwise confirm).
        try { history.pushState({ chom: 'app' }, ''); pushed.current = true; } catch { /* sandboxed */ }
        studioBack.current();
      } else if (phaseKind.current !== 'welcome') {
        goWelcome();
      }
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, [goWelcome]);

  const openStudio = useCallback((model: FaceModel, id: number) => {
    if (job.current !== id) return;
    setPhase({ kind: 'studio', model, key: ++modelKey.current });
  }, []);

  // DEV ONLY: `?devModel=latest` opens the latest model uploaded from the phone (see devCapture.ts).
  useEffect(() => {
    if (!import.meta.env.DEV || !new URLSearchParams(location.search).has('devModel')) return;
    void import('./devCapture').then(async (m) => {
      const model = await m.loadDevModel();
      if (model) setPhase({ kind: 'studio', model, key: ++modelKey.current });
    }).catch((e) => console.error(e));
  }, []);

  const runReconstruct = useCallback(async (scan: ScanResult, id: number, titleOverride?: string) => {
    const title = titleOverride ?? (scan.source === 'photo' ? 'Building your face from the photo' : 'Building your 3D face');
    setPhase({ kind: 'processing', title, stage: 'Preparing', fraction: 0.02 });
    const t0 = performance.now();
    // DEV: send the raw scan landmarks first (before anything can touch the scan's buffers).
    if (import.meta.env.DEV) void import('./devCapture').then((m) => m.uploadDevScan(scan));
    try {
      const { reconstructOffThread } = await loadReconstruct();
      await nextFrame();
      const model = await reconstructOffThread(scan, (stage: string, fraction: number) => {
        if (job.current !== id) return;
        setPhase({ kind: 'processing', title, stage, fraction });
      });
      // Match the 3D profile (nose, lips, chin) to the outline in the side views. It loads a second vision
      // model, so it is optional work with a safety net: a time limit, and a crash guard that skips it next
      // time if this run never finished (`?profileFit=0` off, `?profileFit=1` forces it on).
      const fitGuard = makeRunGuard('chom.profileFit', 'profileFit', safeLocalStorage(), location.search);
      if (scan.source !== 'photo' && fitGuard.allowed()) {
        if (job.current === id) setPhase({ kind: 'processing', title, stage: 'Refining profile', fraction: 0.98 });
        // Leaving the page mid-fit proves the page was alive (a frozen page cannot run this): not a crash.
        const settle = () => fitGuard.ok();
        window.addEventListener('pagehide', settle);
        try {
          const { refineProfile } = await import('./reconstruct/profileRefine');
          await runProfileFit(model, refineProfile, fitGuard, PROFILE_FIT_LIMIT_MS, (msg, err) => console.warn(msg, err ?? ''));
        } finally { window.removeEventListener('pagehide', settle); }
      }
      // The scan measured its camera's field of view: use it from now on, and remember it for that camera only.
      if (model.stats.cameraVfovDeg !== undefined) {
        setAssumedVfovDeg(model.stats.cameraVfovDeg);
        if (scan.cameraLabel) saveCameraProfile(safeStorage, { vfovDeg: model.stats.cameraVfovDeg, label: scan.cameraLabel });
      } else setAssumedVfovDeg(undefined);
      track('reconstruct_done', { source: scan.source, views: scan.views.length, ms: Math.round(performance.now() - t0) });
      if (import.meta.env.DEV) void import('./devCapture').then((m) => { m.uploadDevModel(model); });
      openStudio(model, id);
    } catch (err) {
      console.error(err);
      track('reconstruct_error', { source: scan.source });
      if (job.current === id) goWelcome(MSG_BUILD_FAILED);
    }
  }, [goWelcome, openStudio]);

  const handleScanComplete = useCallback((result: ScanResult) => {
    track('scan_complete', { views: result.views.length });
    const id = ++job.current;
    void runReconstruct(result, id);
  }, [runReconstruct]);

  const handleUpload = useCallback(async (files: File[]) => {
    const id = ++job.current;
    const list = files.slice(0, 5);
    if (list.length === 0) return;
    setPhase({ kind: 'processing', title: list.length > 1 ? 'Reading your photos' : 'Reading your photo', stage: 'Finding your face', fraction: null });
    try {
      const { detectPhoto } = await loadScan();
      const collected: ScanResult['views'] = [];
      let baseRef: ScanResult | null = null;
      for (let i = 0; i < list.length; i++) {
        if (job.current !== id) return;
        const r = await detectPhoto(list[i]);
        if (r && r.views.length > 0) {
          collected.push(...r.views);
          if (!baseRef) baseRef = r;
        }
        setPhase({
          kind: 'processing',
          title: list.length > 1 ? 'Reading your photos' : 'Reading your photo',
          stage: 'Finding your face',
          fraction: (i + 1) / list.length,
        });
      }
      if (job.current !== id) return;
      if (collected.length === 0 || !baseRef) { track('photo_no_face'); goWelcome(MSG_NO_FACE); return; }
      track('photo_upload');
      const combined: ScanResult = {
        ...baseRef,
        views: collected,
        source: collected.length >= 5 ? 'scan' : 'photo',
      };
      await runReconstruct(combined, id);
    } catch (err) {
      console.error(err);
      if (job.current === id) goWelcome((err as Error)?.name === 'PhotoDecodeError' ? MSG_BAD_FILE : MSG_NO_FACE);
    }
  }, [goWelcome, runReconstruct]);

  /**
   * Demo: a photoreal AI-generated face (a person who does not exist, public domain, see
   * public/demo/CREDITS.md) run through the normal photo pipeline. Falls back to the painted
   * procedural face if the photo cannot be loaded or no face is found (e.g. detector offline).
   */
  const handleSample = useCallback(async () => {
    const id = ++job.current;
    setPhase({ kind: 'processing', title: 'Preparing a sample face', stage: 'Loading sample', fraction: 0.1 });
    try {
      const [model] = await Promise.all([
        buildDemoModel((stage, fraction) => {
          if (job.current === id) setPhase({ kind: 'processing', title: 'Preparing a sample face', stage, fraction });
        }),
        loadStudio(),
      ]);
      if (job.current !== id) return;
      track('sample_open', { kind: 'photo' });
      openStudio(model, id);
      return;
    } catch (err) {
      console.warn('Photo demo unavailable, using the painted sample', err);
    }
    try {
      const [{ createSampleFace }] = await Promise.all([loadReconstruct(), loadStudio(), wait(300)]);
      if (job.current !== id) return;
      await nextFrame();
      track('sample_open', { kind: 'procedural' });
      openStudio(createSampleFace(), id);
    } catch (err) {
      console.error(err);
      if (job.current === id) goWelcome(MSG_LOAD_FAILED);
    }
  }, [goWelcome, openStudio]);

  const fallback = <ProcessingScreen title="Loading" stage="Getting things ready" fraction={null} />;

  switch (phase.kind) {
    case 'welcome':
      return (
        <>
        <Dialog
          open={!!consentFor}
          title="Use your face to build a 3D model?"
          confirmLabel="I agree"
          cancelLabel="Not now"
          onCancel={() => setConsentFor(null)}
          onConfirm={() => { const a = consentFor; recordConsent(); track('consent', { accepted: true }); setConsentFor(null); a?.(); }}
        >
          {getLang() === 'th' ? (
            <>
              Face Studio ประมวลผลภาพจากกล้องหรือรูปถ่ายของคุณ <strong>บนเครื่องนี้เท่านั้น</strong> เพื่อสร้างโมเดลใบหน้า 3D ไม่มีการอัปโหลดใด ๆ
              ลุคที่บันทึกจะเก็บเพียงค่าการปรับและภาพตัวอย่างขนาดเล็กไว้ในเครื่องนี้ และลบได้ทุกเมื่อ ผลลัพธ์เป็นภาพจำลอง ไม่ใช่การพยากรณ์ทางการแพทย์
            </>
          ) : (
            <>
              Face Studio processes your camera images or photo <strong>on this device only</strong> to build a 3D model of your face. Nothing is uploaded.
              Saved looks keep only slider settings and a small preview on this phone, and you can delete them anytime. Results are a visual simulation, not a medical prediction.
              <span className="consent-th" lang="th">ข้อมูลใบหน้าของคุณประมวลผลบนอุปกรณ์นี้เท่านั้น ไม่มีการอัปโหลด</span>
            </>
          )}
        </Dialog>
        <WelcomeScreen
          error={phase.error}
          onScan={() => withConsent(() => { job.current++; track('scan_start'); setPhase({ kind: 'scan' }); })}
          onUpload={(files) => withConsent(() => void handleUpload(files))}
          onSample={() => void handleSample()}
          onDismissError={() => setPhase({ kind: 'welcome' })}
        />
        </>
      );
    case 'scan':
      return (
        <ErrorBoundary onReset={() => goWelcome()}>
          <Suspense fallback={fallback}>
            <ScanScreen onComplete={handleScanComplete} onCancel={() => { track('scan_cancel'); goWelcome(); }} />
          </Suspense>
        </ErrorBoundary>
      );
    case 'processing':
      return (
        <ProcessingScreen title={phase.title} stage={phase.stage} fraction={phase.fraction} onCancel={() => goWelcome()} />
      );
    case 'studio':
      return (
        <ErrorBoundary onReset={() => goWelcome()}>
          <Suspense fallback={fallback}>
            <StudioScreen
              key={phase.key}
              model={phase.model}
              onExit={() => goWelcome()}
              onRetake={() => { job.current++; track('scan_start'); setPhase({ kind: 'scan' }); }}
              bindBack={bindStudioBack}
            />
          </Suspense>
        </ErrorBoundary>
      );
  }
}
