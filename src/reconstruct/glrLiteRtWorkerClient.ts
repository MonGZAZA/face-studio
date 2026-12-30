import type { GlrBackend, GlrDetectionResult, GlrRoiTransform } from './glrLiteRtBrowser';
import { publicUrl } from '../basePath';

interface WorkerResult { type: string; id: number; slot?: number; backend?: GlrBackend; warmupMs?: number; message?: string; result?: { xy: Float64Array; variances: Float64Array; count: number; roi: GlrRoiTransform; backend: GlrBackend; inferenceMs: number } }
interface Waiter { resolve(value: WorkerResult): void; reject(error: Error): void }

/** Persistent background GLR worker. Slots are serialized in capture order and cached by slot index. */
export class GlrLiteRtWorkerClient {
  private readonly worker: Worker;
  private nextId = 1;
  private readonly waiters = new Map<number, Waiter>();
  private readonly bySlot = new Map<number, Promise<GlrDetectionResult>>();
  private closed = false;

  constructor(options: { wasmPath?: string; modelUrl?: string; modelSha256?: string; backend?: GlrBackend; wasmThreads?: boolean; numThreads?: number } = {}) {
    // LiteRT.js's Emscripten pthread shim creates classic workers with importScripts().
    this.worker = new Worker(publicUrl('litert/wasm/glrLiteRtWorker.js'));
    this.worker.onmessage = (event: MessageEvent<WorkerResult>) => {
      const message = event.data;
      const waiter = this.waiters.get(message.id);
      if (!waiter) return;
      this.waiters.delete(message.id);
      if (message.type === 'error') waiter.reject(new Error(message.message ?? 'GLR worker error'));
      else waiter.resolve(message);
    };
    this.worker.onerror = (event) => {
      const error = new Error(event.message || 'GLR worker failed');
      for (const waiter of this.waiters.values()) waiter.reject(error);
      this.waiters.clear();
    };
    this.ready = this.request({ type: 'init', options });
  }

  readonly ready: Promise<WorkerResult>;

  async warmup(): Promise<number> {
    await this.ready;
    const result = await this.request({ type: 'warmup' });
    return result.warmupMs ?? 0;
  }

  onPhotoSlotCaptured(slot: number, rgba: Uint8Array | Uint8ClampedArray, width: number, height: number, mpPointsPx: Float64Array | Float32Array | readonly number[]): Promise<GlrDetectionResult> {
    if (!Number.isInteger(slot) || slot < 0 || slot > 4) return Promise.reject(new Error(`Invalid GLR capture slot ${slot}`));
    if (this.closed) return Promise.reject(new Error('GLR worker is closed'));
    const ownedRgba = new Uint8Array(rgba);
    const points = Float64Array.from(mpPointsPx);
    const request = this.request({ type: 'slot', slot, rgba: ownedRgba, width, height, points }, [ownedRgba.buffer, points.buffer]);
    const result = request.then((message): GlrDetectionResult => {
      if (!message.result) throw new Error(`GLR worker returned no result for slot ${slot}`);
      return { ...message.result, backend: message.result.backend };
    });
    this.bySlot.set(slot, result);
    return result;
  }

  async waitAll(): Promise<Map<number, GlrDetectionResult>> {
    await this.ready;
    await this.request({ type: 'drain' });
    const out = new Map<number, GlrDetectionResult>();
    for (const [slot, promise] of this.bySlot) out.set(slot, await promise);
    return out;
  }

  dispose(): void {
    if (this.closed) return;
    this.closed = true;
    for (const waiter of this.waiters.values()) waiter.reject(new Error('GLR worker disposed'));
    this.waiters.clear();
    this.worker.terminate();
  }

  private request(payload: Record<string, unknown>, transfer: Transferable[] = []): Promise<WorkerResult> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.waiters.set(id, { resolve, reject });
      this.worker.postMessage({ ...payload, id }, transfer);
    });
  }
}
