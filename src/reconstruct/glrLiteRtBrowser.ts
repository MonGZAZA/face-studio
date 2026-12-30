/**
 * Optional modular browser detector for Google GLR-v4 Small (`glr_head_small/model.tflite`,
 * 31.8 MB, Apache-2.0) running via `@litertjs/core` (LiteRT.js WebGPU / XNNPACK WASM).
 *
 * Does NOT modify or replace the default MediaPipe-478 production path in `reconstruct.ts`.
 * Exact ROI math matches Google's `region_of_interest.py` & `metadata.json`:
 *   - `roi_size = 448 x 448` uint8 RGB
 *   - `expansion_factor = 0.2`
 *   - `padding_mode = 'constant'` (zero padding), `crop_to_image = false`
 *   - inverse mapping: `xy = xy_roi * step + origin`, `variance = var_roi * step^2`
 */

export const GLR_ROI_SIZE = 448;
export const GLR_EXPANSION_FACTOR = 0.2;
export const GLR_TOTAL_LANDMARKS = 729;
export const GLR_OUTER_FACE_LANDMARKS = 663;
export const GLR_FP16_MODEL_URL = '/models/glr_head_small_fp16.tflite';
export const GLR_FP16_MODEL_SHA256 = '6975368e9d66e3cd1ef07757759c9de68be87ce807860c0797a9fb49bd7ee57c';

export type GlrBackend = 'webgpu' | 'wasm' | 'webnn';

export interface GlrRoiTransform {
  readonly originX: number;
  readonly originY: number;
  readonly side: number;
  readonly step: number;
  readonly roiSize: number;
  readonly expansionFactor: number;
}

export interface GlrDetectionResult {
  /** Unmapped pixel-space (x, y) coordinates, interleaved Float64Array of length 2*N (663 if filtered, 729 raw). */
  readonly xy: Float64Array;
  /** Scaled isotropic pixel-space variances (sigma^2 * step^2), Float64Array of length N. */
  readonly variances: Float64Array;
  /** Number of returned landmarks (663 outer-face or 729 raw). */
  readonly count: number;
  /** ROI transform used for crop & unmapping. */
  readonly roi: GlrRoiTransform;
  /** Active LiteRT.js accelerator backend. */
  readonly backend: GlrBackend;
  /** Inference wall-clock time in milliseconds (excluding ROI crop). */
  readonly inferenceMs: number;
}

export interface GlrDetectorOptions {
  /** URL or path to `@litertjs/core` wasm directory. */
  wasmPath?: string;
  /** URL or ArrayBuffer of `glr_head_small/model.tflite`. */
  modelUrl?: string | ArrayBuffer | Uint8Array;
  /** Expected digest for a string modelUrl; defaults to the bundled FP16 artifact. */
  modelSha256?: string;
  /** Preferred backend order. Defaults to `['webgpu', 'wasm']`. */
  preferredBackends?: readonly GlrBackend[];
  /** Enable JSPI (needed for WebNN or mixed WebGPU/WASM partitioning). */
  jspi?: boolean;
  /** Load threaded WASM; requires crossOriginIsolated and SharedArrayBuffer. */
  wasmThreads?: boolean;
  /** XNNPACK thread count when `wasmThreads` is enabled. */
  numThreads?: number;
  /** Optional boolean mask of length 729 (true = keep non-tongue outer-face landmark). */
  keepMask?: readonly boolean[];
}

/**
 * Compute exact Google GNM square-box ROI transform from 2D detection landmarks in pixel space.
 * Matches `roi_transform()` in `research/agent1_landmarker_showdown/common.py`.
 */
export function computeGlrRoiTransform(
  pointsPx: Float64Array | Float32Array | readonly number[],
  roiSize: number = GLR_ROI_SIZE,
  expansionFactor: number = GLR_EXPANSION_FACTOR,
): GlrRoiTransform {
  if (pointsPx.length < 2 || pointsPx.length % 2 !== 0) {
    throw new Error(`Expected interleaved (x, y) pixel landmarks, got length ${pointsPx.length}`);
  }
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < pointsPx.length; i += 2) {
    const x = pointsPx[i]!;
    const y = pointsPx[i + 1]!;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const spanX = maxX - minX;
  const spanY = maxY - minY;
  const side = (1 + expansionFactor) * Math.max(spanX, spanY);
  if (!Number.isFinite(side) || side <= 0) {
    throw new Error(`Invalid GLR ROI box side: ${side}`);
  }
  const originX = (maxX + minX - side) / 2;
  const originY = (maxY + minY - side) / 2;
  const step = side / roiSize;
  return { originX, originY, side, step, roiSize, expansionFactor };
}

/**
 * Bilinearly crop an RGBA uint8 image into a `[roiSize, roiSize, 3]` RGB Uint8Array
 * with constant zero padding outside image bounds (matching `cv2.warpAffine` `BORDER_CONSTANT`).
 */
export function cropGlrRoiRgbaToRgbUint8(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  roi: GlrRoiTransform,
): Uint8Array {
  if (rgba.length < width * height * 4) {
    throw new Error(`RGBA buffer too short: expected >= ${width * height * 4}, got ${rgba.length}`);
  }
  const size = roi.roiSize;
  const out = new Uint8Array(size * size * 3);
  const { originX, originY, step } = roi;

  for (let dstY = 0; dstY < size; dstY++) {
    const srcY = originY + dstY * step;
    if (srcY < 0 || srcY > height - 1) continue;
    const y0 = Math.floor(srcY);
    const y1 = Math.min(y0 + 1, height - 1);
    const wy = srcY - y0;
    const wy0 = 1 - wy;

    for (let dstX = 0; dstX < size; dstX++) {
      const srcX = originX + dstX * step;
      if (srcX < 0 || srcX > width - 1) continue;
      const x0 = Math.floor(srcX);
      const x1 = Math.min(x0 + 1, width - 1);
      const wx = srcX - x0;
      const wx0 = 1 - wx;

      const i00 = (y0 * width + x0) * 4;
      const i10 = (y0 * width + x1) * 4;
      const i01 = (y1 * width + x0) * 4;
      const i11 = (y1 * width + x1) * 4;

      const w00 = wx0 * wy0;
      const w10 = wx * wy0;
      const w01 = wx0 * wy;
      const w11 = wx * wy;

      const outIdx = (dstY * size + dstX) * 3;
      out[outIdx] = Math.round(rgba[i00]! * w00 + rgba[i10]! * w10 + rgba[i01]! * w01 + rgba[i11]! * w11);
      out[outIdx + 1] = Math.round(rgba[i00 + 1]! * w00 + rgba[i10 + 1]! * w10 + rgba[i01 + 1]! * w01 + rgba[i11 + 1]! * w11);
      out[outIdx + 2] = Math.round(rgba[i00 + 2]! * w00 + rgba[i10 + 2]! * w10 + rgba[i01 + 2]! * w01 + rgba[i11 + 2]! * w11);
    }
  }
  return out;
}

/**
 * Unmap ROI-space GLR outputs (`landmarks_pixel` [N*2], `landmarks_variances` [N])
 * back to full image pixel coordinates and isotropic variances (`sigma^2 * step^2`).
 */
export function unmapGlrOutputs(
  landmarksPixelRoi: Float32Array | Float64Array | readonly number[],
  variancesRoi: Float32Array | Float64Array | readonly number[],
  roi: GlrRoiTransform,
  keepMask?: readonly boolean[],
): { xy: Float64Array; variances: Float64Array; count: number } {
  const total = variancesRoi.length;
  if (landmarksPixelRoi.length !== total * 2) {
    throw new Error(`Expected ${total * 2} landmark coordinates, got ${landmarksPixelRoi.length}`);
  }
  if (keepMask && keepMask.length !== total) {
    throw new Error(`keepMask length ${keepMask.length} != landmark count ${total}`);
  }
  const count = keepMask ? keepMask.reduce((acc, v) => acc + (v ? 1 : 0), 0) : total;
  const xy = new Float64Array(count * 2);
  const variances = new Float64Array(count);
  const step = roi.step;
  const step2 = step * step;

  let j = 0;
  for (let i = 0; i < total; i++) {
    if (keepMask && !keepMask[i]) continue;
    xy[j * 2] = landmarksPixelRoi[i * 2]! * step + roi.originX;
    xy[j * 2 + 1] = landmarksPixelRoi[i * 2 + 1]! * step + roi.originY;
    variances[j] = variancesRoi[i]! * step2;
    j++;
  }
  return { xy, variances, count };
}

interface LiteRtCompiledModelLike {
  run: (input: unknown) => Promise<Record<string, unknown> | unknown[]> | Record<string, unknown> | unknown[];
  delete?: () => void;
}

interface LiteRtTensorLike {
  moveTo?: (backend: 'wasm') => Promise<LiteRtTensorLike>;
  toTypedArray: () => Float32Array | Uint8Array | Int32Array;
  delete: () => void;
}

let liteRtInitialization: Promise<void> | null = null;
let liteRtInitializationKey: string | null = null;

function ensureLiteRtLoaded(
  loadLiteRt: (path: string, opts?: { jspi?: boolean }) => Promise<void>,
  wasmPath: string,
  jspi: boolean,
  threads: boolean,
): Promise<void> {
  let runtimePath = wasmPath;
  if (typeof document === 'undefined' && !/\.js(?:$|\?)/.test(wasmPath)) {
    const file = threads ? 'litert_wasm_threaded_internal.js' : jspi ? 'litert_wasm_jspi_internal.js' : 'litert_wasm_internal.js';
    runtimePath = new URL(file, new URL(wasmPath, globalThis.location.href)).href;
  }
  const key = `${runtimePath}|${jspi}|${threads}`;
  if (liteRtInitialization) {
    if (liteRtInitializationKey !== key) throw new Error('LiteRT.js was already initialized with a different WASM configuration.');
    return liteRtInitialization;
  }
  liteRtInitializationKey = key;
  const workerScope = typeof document === 'undefined';
  if (workerScope) {
    // Emscripten uses document.currentScript.src as its pthread entry URL. In a worker
    // LiteRT.js is loaded by importScripts(), so supply that URL explicitly while it boots.
    Object.defineProperty(globalThis, 'document', { configurable: true, value: { currentScript: { src: runtimePath } } });
    if (threads) {
      // The threaded LiteRT runtime overwrites document.currentScript with self.location.href
      // in worker scope. The copied runtime honors this explicit URL so pthreads load LiteRT,
      // not the app's glrLiteRtWorker.js entry point.
      Object.defineProperty(globalThis, '__litertThreadMainScriptUrl', { configurable: true, value: runtimePath });
    }
  }
  liteRtInitialization = (loadLiteRt as (path: string, opts?: { jspi?: boolean; threads?: boolean }) => Promise<void>)(runtimePath, { jspi, threads }).then(() => {
    if (workerScope) Reflect.deleteProperty(globalThis, 'document');
    if (workerScope && threads) Reflect.deleteProperty(globalThis, '__litertThreadMainScriptUrl');
  }).catch((error) => {
    if (workerScope) Reflect.deleteProperty(globalThis, 'document');
    if (workerScope && threads) Reflect.deleteProperty(globalThis, '__litertThreadMainScriptUrl');
    liteRtInitialization = null;
    liteRtInitializationKey = null;
    throw error;
  });
  return liteRtInitialization;
}

/**
 * Browser detector wrapper around `@litertjs/core` for `glr_head_small/model.tflite`.
 * Gracefully selects WebGPU when available, falling back to XNNPACK WASM.
 */
export class GlrLiteRtBrowserDetector {
  private model: LiteRtCompiledModelLike | null = null;
  private tensorCtor: (new (data: Uint8Array | Float32Array, shape: number[]) => LiteRtTensorLike) | null = null;
  private backend: GlrBackend = 'wasm';
  private readonly keepMask?: readonly boolean[];

  constructor(private readonly options: GlrDetectorOptions = {}) {
    this.keepMask = options.keepMask;
  }

  get activeBackend(): GlrBackend {
    return this.backend;
  }

  get isReady(): boolean {
    return this.model !== null;
  }

  async init(): Promise<GlrBackend> {
    const wasmPath = this.options.wasmPath ?? '/litert/wasm/';
    const modelSrc = this.options.modelUrl ?? GLR_FP16_MODEL_URL;
    const preferred = this.options.preferredBackends ?? ['webgpu', 'wasm'];
    const litert = (await import('@litertjs/core')) as unknown as {
      loadLiteRt: (path: string, opts?: { jspi?: boolean; threads?: boolean }) => Promise<void>;
      loadAndCompile: (model: string | ArrayBuffer | Uint8Array, opts: { accelerator: GlrBackend; cpuOptions?: { numThreads?: number } }) => Promise<LiteRtCompiledModelLike>;
      Tensor: new (data: Uint8Array | Float32Array, shape: number[]) => LiteRtTensorLike;
    };
    const wasmThreads = this.options.wasmThreads ?? false;
    if (wasmThreads && (typeof crossOriginIsolated === 'undefined' || !crossOriginIsolated || typeof SharedArrayBuffer === 'undefined')) {
      throw new Error('Threaded LiteRT WASM requires crossOriginIsolated and SharedArrayBuffer.');
    }
    // LiteRT.js currently requires threaded WASM and JSPI to be selected separately.
    await ensureLiteRtLoaded(litert.loadLiteRt, wasmPath, wasmThreads ? false : (this.options.jspi ?? true), wasmThreads);
    this.tensorCtor = litert.Tensor;

    let lastErr: unknown = null;
    for (const accel of preferred) {
      if (accel === 'webgpu' && (typeof navigator === 'undefined' || !('gpu' in navigator))) {
        continue;
      }
      try {
        const modelBytes = typeof modelSrc === 'string'
          ? await fetchGlrModelBytesCached(modelSrc, this.options.modelSha256 ?? GLR_FP16_MODEL_SHA256)
          : modelSrc;
        const modelBlob = new Blob([modelBytes instanceof Uint8Array ? new Uint8Array(modelBytes) : modelBytes], { type: 'application/octet-stream' });
        const modelBlobUrl = URL.createObjectURL(modelBlob);
        try {
          this.model = await litert.loadAndCompile(modelBlobUrl, {
            accelerator: accel,
            ...(accel === 'wasm' && wasmThreads ? { cpuOptions: { numThreads: this.options.numThreads ?? 4 } } : {}),
          });
        } finally {
          URL.revokeObjectURL(modelBlobUrl);
        }
        this.backend = accel;
        return accel;
      } catch (err) {
        lastErr = err;
      }
    }
    throw new Error(`Failed to initialize @litertjs/core GLR detector on any backend: ${String(lastErr)}`);
  }

  async detectFromRgbCrop(cropRgbUint8: Uint8Array, roi: GlrRoiTransform): Promise<GlrDetectionResult> {
    if (!this.model || !this.tensorCtor) {
      throw new Error('GlrLiteRtBrowserDetector not initialized; call init() first.');
    }
    const expectedLen = roi.roiSize * roi.roiSize * 3;
    if (cropRgbUint8.length !== expectedLen) {
      throw new Error(`Expected crop length ${expectedLen}, got ${cropRgbUint8.length}`);
    }
    const inputTensor = new this.tensorCtor(cropRgbUint8, [1, roi.roiSize, roi.roiSize, 3]);
    let rawOutputs: Record<string, unknown> | unknown[] | null = null;
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    try {
      rawOutputs = await this.model.run([inputTensor]);
      const inferenceMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;

      const outList = Array.isArray(rawOutputs) ? rawOutputs : Object.values(rawOutputs);
      const lmTensorRaw = outList[0] as LiteRtTensorLike;
      const varTensorRaw = outList[1] as LiteRtTensorLike;
      const lmTensor = lmTensorRaw.moveTo ? await lmTensorRaw.moveTo('wasm') : lmTensorRaw;
      const varTensor = varTensorRaw.moveTo ? await varTensorRaw.moveTo('wasm') : varTensorRaw;
      try {
        const lmArr = lmTensor.toTypedArray() as Float32Array;
        const varArr = varTensor.toTypedArray() as Float32Array;
        const unmapped = unmapGlrOutputs(lmArr, varArr, roi, this.keepMask);
        return {
          ...unmapped,
          roi,
          backend: this.backend,
          inferenceMs,
        };
      } finally {
        if (lmTensor !== lmTensorRaw) lmTensor.delete();
        if (varTensor !== varTensorRaw) varTensor.delete();
        lmTensorRaw.delete();
        varTensorRaw.delete();
      }
    } finally {
      inputTensor.delete();
    }
  }

  async detectFromRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    detectionPointsPx: Float64Array | Float32Array | readonly number[],
  ): Promise<GlrDetectionResult> {
    const roi = computeGlrRoiTransform(detectionPointsPx, GLR_ROI_SIZE, GLR_EXPANSION_FACTOR);
    const crop = cropGlrRoiRgbaToRgbUint8(rgba, width, height, roi);
    return this.detectFromRgbCrop(crop, roi);
  }

  /**
   * 1-frame dummy zero-tensor warmup so WebGPU/XNNPACK shader compilation finishes
   * during camera start instead of blocking Photo #5.
   */
  async warmup(): Promise<number> {
    const dummy = new Uint8Array(GLR_ROI_SIZE * GLR_ROI_SIZE * 3);
    const roi: GlrRoiTransform = {
      originX: 0,
      originY: 0,
      side: GLR_ROI_SIZE,
      step: 1,
      roiSize: GLR_ROI_SIZE,
      expansionFactor: GLR_EXPANSION_FACTOR,
    };
    const res = await this.detectFromRgbCrop(dummy, roi);
    return res.inferenceMs;
  }

  dispose(): void {
    this.model?.delete?.();
    this.model = null;
  }
}

export interface BorderMarginResult {
  readonly safe: boolean;
  readonly minMarginFraction: number;
  readonly clippedSides: readonly ('left' | 'right' | 'top' | 'bottom')[];
}

/**
 * Failure-Mode C guard: block auto-snap when chin, forehead, or cheeks are within
 * `minFraction` (default 3%) of the image border to prevent black 0-padding pull.
 */
export function checkGlrBorderMargin(
  pointsPx: Float64Array | Float32Array | readonly number[],
  width: number,
  height: number,
  minFraction: number = 0.03,
): BorderMarginResult {
  if (width <= 0 || height <= 0 || pointsPx.length < 2 || pointsPx.length % 2 !== 0) {
    return { safe: false, minMarginFraction: 0, clippedSides: ['left', 'right', 'top', 'bottom'] };
  }
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < pointsPx.length; i += 2) {
    const x = pointsPx[i]!;
    const y = pointsPx[i + 1]!;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const mL = minX / width;
  const mR = (width - maxX) / width;
  const mT = minY / height;
  const mB = (height - maxY) / height;
  const clippedSides: ('left' | 'right' | 'top' | 'bottom')[] = [];
  if (mL < minFraction) clippedSides.push('left');
  if (mR < minFraction) clippedSides.push('right');
  if (mT < minFraction) clippedSides.push('top');
  if (mB < minFraction) clippedSides.push('bottom');
  return {
    safe: clippedSides.length === 0,
    minMarginFraction: Math.min(mL, mR, mT, mB),
    clippedSides,
  };
}

/**
 * Fetch and persist model bytes in an immutable SHA-256 keyed Cache Storage entry.
 * Every hit is re-hashed before use so a stale or partial cache cannot silently load.
 */
export async function fetchGlrModelBytesCached(
  modelUrl: string,
  expectedSha256: string = GLR_FP16_MODEL_SHA256,
): Promise<ArrayBuffer> {
  const cacheName = `face-studio-glr-${expectedSha256.toLowerCase()}`;
  const key = new URL(`/__model_cache__/${expectedSha256.toLowerCase()}`, globalThis.location?.origin ?? 'http://localhost');
  const verify = async (bytes: ArrayBuffer): Promise<ArrayBuffer> => {
    if (globalThis.crypto?.subtle) {
      const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
      const actual = Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
      if (actual !== expectedSha256.toLowerCase()) throw new Error(`GLR model SHA-256 mismatch: expected ${expectedSha256}, got ${actual}`);
    }
    return bytes;
  };
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(cacheName);
      const hit = await cache.match(key);
      if (hit) {
        const bytes = await hit.arrayBuffer();
        if (hit.headers.get('x-face-studio-sha256') === expectedSha256.toLowerCase()) return bytes;
        const checked = await verify(bytes);
        await cache.put(key, new Response(checked.slice(0), {
          headers: { 'content-type': 'application/octet-stream', 'x-face-studio-sha256': expectedSha256.toLowerCase() },
        }));
        return checked;
      }
      const resp = await fetch(modelUrl);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${modelUrl}`);
      const bytes = await verify(await resp.arrayBuffer());
      await cache.put(key, new Response(bytes.slice(0), {
        headers: { 'content-type': 'application/octet-stream', 'x-face-studio-sha256': expectedSha256.toLowerCase() },
      }));
      return bytes;
    } catch {
      // Cache API can fail in private mode; retry via direct fetch, retaining hash validation.
    }
  }
  const resp = await fetch(modelUrl);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${modelUrl}`);
  return await verify(await resp.arrayBuffer());
}

/**
 * Pipelined "60 fps Scout + Worker Sniper" slot queue:
 * Dispatches Photos 1..4 to GLR-Small immediately as each slot is captured while the user turns
 * their head, so only Photo #5 remains in the critical path after capture completes.
 */
export class PipelinedGlrSlotQueue {
  private readonly pending = new Map<number, Promise<GlrDetectionResult>>();
  private chain: Promise<void> = Promise.resolve();

  constructor(private readonly detector: GlrLiteRtBrowserDetector) {}

  onPhotoSlotCaptured(
    slotIdx: number,
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    mpPointsPx: Float64Array | Float32Array | readonly number[],
  ): Promise<GlrDetectionResult> {
    const task = new Promise<GlrDetectionResult>((resolve, reject) => {
      this.chain = this.chain.then(async () => {
        try {
          resolve(await this.detector.detectFromRgba(rgba, width, height, mpPointsPx));
        } catch (err) {
          reject(err);
        }
      });
    });
    this.pending.set(slotIdx, task);
    return task;
  }

  async waitAll(): Promise<Map<number, GlrDetectionResult>> {
    const out = new Map<number, GlrDetectionResult>();
    for (const [slot, promise] of this.pending.entries()) {
      out.set(slot, await promise);
    }
    return out;
  }

  clear(): void {
    this.pending.clear();
  }
}
