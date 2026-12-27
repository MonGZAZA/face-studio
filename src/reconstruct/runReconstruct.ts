/**
 * Runs reconstruction in a Web Worker when available, otherwise on the main thread.
 * The worker transfers the finished model back (no copy on the way out).
 */
import type { FaceModel, ProgressFn, ScanResult } from '../core/types';
import { getPreferredEngine, type EngineMode } from './cgfProduction';

export async function reconstructOffThread(scan: ScanResult, onProgress?: ProgressFn): Promise<FaceModel> {
  const engine = getPreferredEngine();
  if (typeof Worker === 'undefined') return mainThread(scan, engine, onProgress);
  let worker: Worker;
  try {
    worker = new Worker(new URL('./reconstructWorker.ts', import.meta.url), { type: 'module' });
  } catch {
    return mainThread(scan, engine, onProgress);
  }
  return new Promise<FaceModel>((resolve, reject) => {
    let settled = false;
    const finish = (fn: () => void) => { if (!settled) { settled = true; worker.terminate(); fn(); } };
    worker.onmessage = (e: MessageEvent) => {
      const d = e.data;
      if (d.type === 'progress') onProgress?.(d.stage, d.fraction);
      else if (d.type === 'done') finish(() => resolve(d.model as FaceModel));
      else if (d.type === 'error') finish(() => reject(new Error(d.message)));
    };
    // Worker failed to load (old browser, blocked module workers): fall back to the main thread.
    worker.onerror = (ev) => {
      ev.preventDefault();
      finish(() => { mainThread(scan, engine, onProgress).then(resolve, reject); });
    };
    // Structured clone (not transfer): the original stays intact for the main-thread fallback.
    worker.postMessage({ scan, engine });
  });
}

async function mainThread(scan: ScanResult, engine: EngineMode, onProgress?: ProgressFn): Promise<FaceModel> {
  const { reconstruct } = await import('./reconstruct');
  return reconstruct(scan, onProgress, { engine });
}
