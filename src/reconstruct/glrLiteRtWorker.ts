/// <reference lib="webworker" />
import { GlrLiteRtBrowserDetector, type GlrBackend, type GlrRoiTransform } from './glrLiteRtBrowser';

interface InitRequest { type: 'init'; id: number; options?: { wasmPath?: string; modelUrl?: string; modelSha256?: string; backend?: GlrBackend; wasmThreads?: boolean; numThreads?: number } }
interface WarmRequest { type: 'warmup'; id: number }
interface SlotRequest { type: 'slot'; id: number; slot: number; rgba: Uint8Array; width: number; height: number; points: Float64Array }
interface DrainRequest { type: 'drain'; id: number }
type Request = InitRequest | WarmRequest | SlotRequest | DrainRequest;
const scope = self as unknown as DedicatedWorkerGlobalScope;
let detector: GlrLiteRtBrowserDetector | null = null;
let chain: Promise<void> = Promise.resolve();
const sendError = (id: number, error: unknown) => scope.postMessage({ type: 'error', id, message: error instanceof Error ? error.message : String(error) });

scope.onmessage = (event: MessageEvent<Request>) => {
  const request = event.data;
  chain = chain.then(async () => {
    try {
      if (request.type === 'init') {
        detector?.dispose();
        detector = new GlrLiteRtBrowserDetector({
          wasmPath: request.options?.wasmPath,
          modelUrl: request.options?.modelUrl,
          modelSha256: request.options?.modelSha256,
          preferredBackends: [request.options?.backend ?? 'wasm'],
          wasmThreads: request.options?.wasmThreads,
          numThreads: request.options?.numThreads,
          jspi: request.options?.wasmThreads ? false : true,
        });
        const backend = await detector.init();
        scope.postMessage({ type: 'ready', id: request.id, backend });
      } else if (request.type === 'warmup') {
        if (!detector) throw new Error('GLR worker was not initialized');
        const warmupMs = await detector.warmup();
        scope.postMessage({ type: 'warmed', id: request.id, warmupMs });
      } else if (request.type === 'slot') {
        if (!detector) throw new Error('GLR worker was not initialized');
        const result = await detector.detectFromRgba(request.rgba, request.width, request.height, request.points);
        scope.postMessage({ type: 'slot-result', id: request.id, slot: request.slot, result: {
          xy: result.xy, variances: result.variances, count: result.count, roi: result.roi,
          backend: result.backend, inferenceMs: result.inferenceMs,
        } satisfies { xy: Float64Array; variances: Float64Array; count: number; roi: GlrRoiTransform; backend: GlrBackend; inferenceMs: number } }, [result.xy.buffer, result.variances.buffer]);
      } else {
        scope.postMessage({ type: 'drained', id: request.id });
      }
    } catch (error) { sendError(request.id, error); }
  });
};
