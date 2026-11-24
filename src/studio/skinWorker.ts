/**
 * Web Worker that owns a SkinEngine so the ~60 ms retouch never blocks slider dragging.
 * Protocol (see skinRunner.ts):
 *   in : { type: 'init', model } | { type: 'render', id, params }
 *   out: { type: 'ready', blemishes } | { type: 'result', id, width, height, data } | { type: 'error', message }
 */
import { createSkinEngine } from '../skin';
import type { FaceModel, SkinEngine, SkinParams } from '../core/types';

type InMsg = { type: 'init'; model: FaceModel } | { type: 'render'; id: number; params: SkinParams };

interface WorkerScope {
  postMessage(msg: unknown, transfer?: Transferable[]): void;
  onmessage: ((e: MessageEvent<InMsg>) => void) | null;
}

const scope = self as unknown as WorkerScope;
let engine: SkinEngine | null = null;

scope.onmessage = (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'init') {
      engine = createSkinEngine(msg.model);
      scope.postMessage({ type: 'ready', blemishes: engine.blemishes });
    } else if (msg.type === 'render') {
      if (!engine) throw new Error('Skin engine not initialised');
      // SkinEngine.render() always returns a freshly allocated image (contract in core/types and
      // skin/engine.ts), so its buffer can be transferred without an extra 4 MB copy per frame.
      const img = engine.render(msg.params);
      const data = img.data;
      scope.postMessage({ type: 'result', id: msg.id, width: img.width, height: img.height, data }, [data.buffer]);
    }
  } catch (err) {
    scope.postMessage({ type: 'error', message: err instanceof Error ? err.message : String(err) });
  }
};
