/**
 * Singleton MediaPipe FaceLandmarker (browser only).
 *
 * One instance is shared by the live scan (VIDEO mode) and photo upload (IMAGE mode); switching modes
 * is a setOptions call. The GPU delegate is tried first, with a fallback to CPU if it fails to
 * initialise or throws during inference (some mobile GPUs / WebViews do).
 */
import { FaceLandmarker, FilesetResolver, type FaceLandmarkerResult } from '@mediapipe/tasks-vision';
import { createDetectorGate } from './detectorGate';
import { publicUrl } from '../basePath';

export const MODEL_URL = publicUrl('models/face_landmarker.task');
export const WASM_URL = publicUrl('wasm');
/**
 * Faces to track. 1 keeps VIDEO-mode tracking cheap (MediaPipe re-runs its face detector on every frame
 * while fewer than numFaces faces are tracked). Set to 2 to enable the "Only one face please" check;
 * the capture controller already handles faceCount > 1.
 */
export const MAX_FACES = 1;

type Mode = 'VIDEO' | 'IMAGE';
type Delegate = 'GPU' | 'CPU';

interface DetectorState {
  landmarker: FaceLandmarker;
  delegate: Delegate;
  mode: Mode;
}

/**
 * Serialises every use of the shared tracker and lets a live session hold it in VIDEO mode (see
 * detectorGate.ts: a background still-image job used to flip it out of VIDEO mid-scan and strand the scan on
 * "Preparing face tracking...").
 */
const gate = createDetectorGate();

/** Hold the tracker in video mode while a scan / the live mirror runs; call the returned function to release. */
export function leaseVideo(): () => void { return gate.lease(); }

/** In-flight or finished creation. Reset on failure so "Try again" re-downloads. */
let loading: Promise<DetectorState> | null = null;
/** The ready instance (null while loading / switching / rebuilding). Read synchronously by the live loop. */
let ready: DetectorState | null = null;
let lastVideoTs = 0;

/** Rejects after `ms` so a stalled GPU init can't leave the scan stuck forever. */
function withTimeout<T>(p: Promise<T>, ms: number, what: string): Promise<T> {
  return new Promise((resolve, reject) => {
    let timedOut = false;
    const t = setTimeout(() => { timedOut = true; reject(new Error(`${what} timed out after ${ms / 1000}s`)); }, ms);
    p.then((v) => {
      clearTimeout(t);
      // Arrived after the timeout: nobody will use it, so free its GPU / WASM memory.
      if (timedOut) (v as { close?: () => void } | null)?.close?.();
      else resolve(v);
    }, (e) => { clearTimeout(t); if (!timedOut) reject(e); });
  });
}

// ---- Load progress (for the loading bar) ------------------------------------------------------

export interface DetectorProgress {
  /** 'download': fetching engine + model (fraction known); 'init': compiling / starting (no fraction). */
  phase: 'idle' | 'download' | 'init' | 'ready' | 'error';
  /** 0..1 over both downloads, when phase = 'download'. */
  fraction: number;
}
let progress: DetectorProgress = { phase: 'idle', fraction: 0 };
const listeners = new Set<(p: DetectorProgress) => void>();
function setProgress(p: DetectorProgress): void {
  progress = p;
  for (const l of listeners) l(p);
}
/** Subscribe to load progress; called immediately with the current state. Returns an unsubscribe. */
export function subscribeDetectorProgress(cb: (p: DetectorProgress) => void): () => void {
  listeners.add(cb);
  cb(progress);
  return () => { listeners.delete(cb); };
}
/** True when the live detector can run right now. */
export function detectorReady(): boolean { return ready != null; }

/**
 * Engine binary + model bytes, downloaded once with progress and reused by every (re)creation, so a
 * GPU→CPU fallback doesn't download again. MediaPipe gets the engine as a blob URL and the model as bytes.
 */
let assets: Promise<{ wasmBinaryUrl: string; model: Uint8Array }> | null = null;

export async function fetchWithProgress(url: string, onBytes: (n: number, total: number) => void): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body) { const b = new Uint8Array(await res.arrayBuffer()); onBytes(b.length, b.length); return b; }
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onBytes(got, total);
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

function loadAssets(binaryPath: string): Promise<{ wasmBinaryUrl: string; model: Uint8Array }> {
  if (assets) return assets;
  const got = { wasm: 0, model: 0 }, tot = { wasm: 14_700_000, model: 3_760_000 }; // estimates until headers arrive
  const report = () => setProgress({ phase: 'download', fraction: Math.min(1, (got.wasm + got.model) / (tot.wasm + tot.model)) });
  report();
  assets = Promise.all([
    fetchWithProgress(binaryPath, (n, t) => { got.wasm = n; if (t) tot.wasm = t; report(); }),
    fetchWithProgress(MODEL_URL, (n, t) => { got.model = n; if (t) tot.model = t; report(); }),
  ]).then(([wasm, model]) => ({
    wasmBinaryUrl: URL.createObjectURL(new Blob([wasm as BlobPart], { type: 'application/wasm' })),
    model,
  }));
  assets.catch(() => { assets = null; });
  return assets;
}

/** The vision WASM fileset with the already-downloaded engine (shared with other MediaPipe tasks). */
export async function visionFileset(): Promise<Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>> {
  const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
  const { wasmBinaryUrl } = await loadAssets(fileset.wasmBinaryPath);
  return { ...fileset, wasmBinaryPath: wasmBinaryUrl };
}

async function create(delegate: Delegate, mode: Mode): Promise<DetectorState> {
  const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
  const { wasmBinaryUrl, model } = await loadAssets(fileset.wasmBinaryPath);
  setProgress({ phase: 'init', fraction: 1 });
  // Compiling the 14 MB engine takes ~40 s on some phones, so the timeout only guards against a hung
  // GPU init; it never starts until the download has finished.
  const landmarker = await withTimeout(FaceLandmarker.createFromOptions({ ...fileset, wasmBinaryPath: wasmBinaryUrl }, {
    baseOptions: { modelAssetBuffer: model.slice(), delegate },
    runningMode: mode,
    numFaces: MAX_FACES,
    outputFacialTransformationMatrixes: true,
    outputFaceBlendshapes: false,
  }), 150_000, `Face model (${delegate})`);
  return { landmarker, delegate, mode };
}

function track(p: Promise<DetectorState>): Promise<DetectorState> {
  loading = p;
  ready = null;
  p.then((st) => { if (loading === p) { ready = st; setProgress({ phase: 'ready', fraction: 1 }); } },
    () => { if (loading === p) { loading = null; setProgress({ phase: 'error', fraction: 0 }); } });
  return p;
}

function load(mode: Mode): Promise<DetectorState> {
  if (loading) return loading;
  return track((async () => {
    try {
      return await create('GPU', mode);
    } catch (err) {
      console.warn('[scan] GPU face landmarker unavailable, falling back to CPU', err);
      return create('CPU', mode);
    }
  })());
}

/** Rebuild on CPU after a GPU inference failure. */
function rebuildOnCpu(st: DetectorState): Promise<DetectorState> {
  console.warn('[scan] GPU inference failed, switching the face landmarker to CPU');
  try { st.landmarker.close(); } catch { /* already gone */ }
  return track(create('CPU', st.mode));
}

async function ensureMode(mode: Mode): Promise<DetectorState> {
  const st = await load(mode);
  if (st.mode !== mode) {
    ready = null; // the live loop must not call detectForVideo mid-switch
    try {
      await st.landmarker.setOptions({ runningMode: mode });
      st.mode = mode;
    } finally {
      ready = st; // even if switching failed the instance is intact: never leave the tracker "not ready" for good
    }
  }
  return st;
}

/** Start downloading / compiling the model in the background. Never rejects. */
export async function preloadDetector(): Promise<void> {
  try { await load('VIDEO'); } catch (err) { console.warn('[scan] face landmarker preload failed', err); }
}

/** Make the detector ready for detectVideoFrame(). Rejects if the model cannot be loaded. */
export async function acquireVideo(): Promise<void> {
  await gate.run(() => ensureMode('VIDEO'));
}

/**
 * Detect on a live video frame (synchronous). Returns null while the detector is not ready for video.
 * Timestamps are forced strictly increasing, as MediaPipe requires.
 */
/** DEV only: the shared landmarker, for measurement scripts run in the browser (null in production builds). */
export function devLandmarker(): FaceLandmarker | null { return import.meta.env.DEV ? ready?.landmarker ?? null : null; }

/** DEV only: make the next video detection throw once, like a phone GPU that fails mid-scan. */
let devFailNextVideoFrame = false;

export function detectVideoFrame(video: HTMLVideoElement | HTMLCanvasElement, nowMs: number): FaceLandmarkerResult | null {
  const st = ready;
  if (!st || st.mode !== 'VIDEO') return null;
  const ts = Math.max(Math.round(nowMs), lastVideoTs + 1);
  lastVideoTs = ts;
  try {
    if (import.meta.env.DEV && devFailNextVideoFrame) { devFailNextVideoFrame = false; throw new Error('dev: simulated GPU inference failure'); }
    return st.landmarker.detectForVideo(video, ts);
  } catch (err) {
    if (st.delegate === 'GPU') {
      rebuildOnCpu(st).catch((e) => console.error('[scan] CPU face landmarker failed', e));
      return null;
    }
    throw err;
  }
}

/**
 * Detect on a still image (photo upload). Runs exclusively. `background: true` (work the user did not ask for
 * right now) waits until no scan / live mirror holds the tracker, so it can never take it away from them.
 */
export async function detectImage(
  image: ImageData | HTMLCanvasElement | ImageBitmap | HTMLImageElement, opts: { background?: boolean } = {},
): Promise<FaceLandmarkerResult> {
  return gate.run(async () => {
    const st = await ensureMode('IMAGE');
    try {
      return st.landmarker.detect(image);
    } catch (err) {
      if (st.delegate !== 'GPU') throw err;
      await rebuildOnCpu(st);
      return (await ensureMode('IMAGE')).landmarker.detect(image);
    }
  }, { background: opts.background });
}

/** Primary face of a result as flat arrays (478*3 landmarks, 16-float transform) plus the face count. */
export function unpackResult(res: FaceLandmarkerResult | null): {
  faceCount: number; landmarks: Float32Array | null; transform: Float32Array | null;
} {
  const faces = res?.faceLandmarks ?? [];
  if (!faces.length) return { faceCount: 0, landmarks: null, transform: null };
  // With several faces, the primary one is the largest.
  let best = 0, bestArea = -1;
  faces.forEach((f, i) => {
    let x0 = 1, x1 = 0, y0 = 1, y1 = 0;
    for (const p of f) { if (p.x < x0) x0 = p.x; if (p.x > x1) x1 = p.x; if (p.y < y0) y0 = p.y; if (p.y > y1) y1 = p.y; }
    const a = (x1 - x0) * (y1 - y0);
    if (a > bestArea) { bestArea = a; best = i; }
  });
  const f = faces[best];
  const landmarks = new Float32Array(f.length * 3);
  f.forEach((p, i) => { landmarks[i * 3] = p.x; landmarks[i * 3 + 1] = p.y; landmarks[i * 3 + 2] = p.z; });
  const m = res?.facialTransformationMatrixes?.[best];
  const transform = m?.data && m.data.length >= 16 ? Float32Array.from(m.data.slice(0, 16)) : null;
  return { faceCount: faces.length, landmarks, transform };
}

// DEV only: lets the browser console drive the app's own tracker instance (a second import of this module
// would create a second, separate tracker). Used to reproduce and verify tracker-sharing bugs.
if (import.meta.env.DEV && typeof window !== 'undefined') {
  (window as unknown as { __detector?: unknown }).__detector = {
    detectImage, detectVideoFrame, acquireVideo, leaseVideo, detectorReady,
    failNextVideoFrame: () => { devFailNextVideoFrame = true; },
    state: () => ({ mode: ready?.mode ?? null, delegate: ready?.delegate ?? null, leases: gate.leases }),
  };
}
