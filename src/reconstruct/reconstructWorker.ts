/// <reference lib="webworker" />
/**
 * Web Worker that builds the FaceModel off the main thread, so the processing screen keeps
 * animating smoothly on phones. Protocol:
 *   in:  { scan: ScanResult }
 *   out: { type: 'progress', stage, fraction } | { type: 'done', model } | { type: 'error', message }
 */
import { reconstruct } from './reconstruct';
import type { EngineMode } from './cgfProduction';
import type { FaceModel, ScanResult } from '../core/types';

declare const self: DedicatedWorkerGlobalScope;

self.onmessage = async (e: MessageEvent<{ scan: ScanResult; engine?: EngineMode }>) => {
  try {
    const model = await reconstruct(
      e.data.scan,
      (stage, fraction) => self.postMessage({ type: 'progress', stage, fraction }),
      { engine: e.data.engine },
    );
    self.postMessage({ type: 'done', model }, modelTransfers(model));
  } catch (err) {
    self.postMessage({ type: 'error', message: err instanceof Error ? err.message : String(err) });
  }
};

function modelTransfers(m: FaceModel): Transferable[] {
  const list: ArrayBufferLike[] = [m.positions.buffer, m.texture.data.buffer, m.coverage.buffer];
  if (m.frontal) list.push(m.frontal.image.data.buffer, m.frontal.landmarks.buffer);
  // Never transfer the same buffer twice (postMessage throws).
  return [...new Set(list)].filter((b): b is ArrayBuffer => b instanceof ArrayBuffer);
}
