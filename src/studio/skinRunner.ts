/**
 * Runs skin retouching off the main thread when possible (Web Worker), falling back to a
 * throttled main-thread SkinEngine. Requests are "latest wins": while one render is in
 * flight, newer params replace any queued ones, so dragging never builds a backlog.
 */
import { createSkinEngine } from '../skin';
import type { Blemish, FaceModel, SkinEngine, SkinParams } from '../core/types';
import type { RGBAImage } from '../core/image';
import { throttle, type Throttled } from './throttle';

export interface SkinRunner {
  /** Resolves with the auto-detected blemishes once the engine is ready. */
  ready: Promise<Blemish[]>;
  /** Ask for a render; `onResult` fires with the newest finished texture. */
  request(params: SkinParams): void;
  dispose(): void;
}

export function isSkinNeutral(p: SkinParams): boolean {
  return p.clearBlemishes < 0.005 && p.smooth < 0.005 && p.evenTone < 0.005 && p.heals.length === 0 && (p.eyelidCrease ?? 0) < 0.005 && (p.wrinkles ?? 0) < 0.005 && (p.pigment ?? 0) < 0.005 && (p.dimples ?? 0) < 0.005;
}

export function createSkinRunner(
  model: FaceModel,
  onResult: (img: RGBAImage, params: SkinParams) => void,
  onError?: (message: string) => void,
): SkinRunner {
  let disposed = false;
  let worker: Worker | null = null;
  let mainEngine: SkinEngine | null = null;
  let mainThrottled: Throttled<[SkinParams]> | null = null;

  let inFlight: { id: number; params: SkinParams } | null = null;
  let queued: SkinParams | null = null;
  let nextId = 1;
  let latestRequested: SkinParams | null = null;

  let resolveReady!: (b: Blemish[]) => void;
  const ready = new Promise<Blemish[]>((r) => { resolveReady = r; });

  const deliver = (img: RGBAImage, params: SkinParams) => { if (!disposed) onResult(img, params); };

  const useMainThread = () => {
    if (mainEngine || disposed) return;
    worker?.terminate();
    worker = null;
    try {
      mainEngine = createSkinEngine(model);
    } catch (err) {
      onError?.(err instanceof Error ? err.message : String(err));
      resolveReady([]);
      return;
    }
    resolveReady(mainEngine.blemishes);
    // ~60 ms renders: cap to one every 140 ms so a drag stays responsive.
    mainThrottled = throttle((p: SkinParams) => {
      if (disposed || !mainEngine) return;
      try { deliver(mainEngine.render(p), p); } catch (err) { onError?.(err instanceof Error ? err.message : String(err)); }
    }, 140);
    if (latestRequested) request(latestRequested);
  };

  const sendToWorker = (params: SkinParams) => {
    if (!worker) return;
    const id = nextId++;
    inFlight = { id, params };
    worker.postMessage({ type: 'render', id, params });
  };

  let workerReady = false;
  try {
    worker = new Worker(new URL('./skinWorker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (e: MessageEvent) => {
      const msg = e.data as
        | { type: 'ready'; blemishes: Blemish[] }
        | { type: 'result'; id: number; width: number; height: number; data: Uint8ClampedArray }
        | { type: 'error'; message: string };
      if (msg.type === 'ready') {
        workerReady = true;
        resolveReady(msg.blemishes);
        if (queued) { const q = queued; queued = null; sendToWorker(q); }
      } else if (msg.type === 'result') {
        const done = inFlight;
        inFlight = null;
        if (done && done.id === msg.id) deliver({ width: msg.width, height: msg.height, data: msg.data }, done.params);
        if (queued) { const q = queued; queued = null; sendToWorker(q); }
      } else {
        // Init failure (e.g. module can't load in a worker) -> fall back; render failure -> report.
        if (!workerReady) useMainThread();
        else { inFlight = null; onError?.(msg.message); }
      }
    };
    worker.onerror = (ev) => {
      ev.preventDefault();
      if (!workerReady) useMainThread();
      else { // died mid-session (out of memory on phones): carry on on the main thread instead of stalling forever
        const pending = inFlight?.params ?? null;
        inFlight = null;
        worker?.terminate(); worker = null;
        useMainThread();
        const again = queued ?? pending ?? latestRequested;
        queued = null;
        if (again) request(again);
      }
    };
    // Structured clone of the model (texture ~4 MB) happens once.
    worker.postMessage({ type: 'init', model: { ...model } });
  } catch {
    useMainThread();
  }

  function request(params: SkinParams): void {
    if (disposed) return;
    latestRequested = params;
    if (isSkinNeutral(params)) {
      // Nothing to do: show the reconstructed texture and drop anything queued.
      queued = null;
      mainThrottled?.cancel();
      if (inFlight) inFlight = { ...inFlight, id: -1 }; // ignore the in-flight result
      deliver(model.texture, params);
      return;
    }
    if (mainEngine && mainThrottled) { mainThrottled(params); return; }
    if (!worker) return;
    if (!workerReady || inFlight) { queued = params; return; }
    sendToWorker(params);
  }

  return {
    ready,
    request,
    dispose() {
      disposed = true;
      mainThrottled?.cancel();
      worker?.terminate();
      worker = null;
    },
  };
}
