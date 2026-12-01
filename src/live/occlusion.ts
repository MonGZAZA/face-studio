/**
 * Occlusion mask for the live mirror: what covers the face (hands, hair, glasses) must NOT be warped
 * with it. MediaPipe's multi-class selfie segmenter (selfie_multiclass_256x256.tflite, Apache-2.0)
 * labels each pixel: 0 background, 1 hair, 2 body skin (hands, neck), 3 face skin, 4 clothes,
 * 5 others (accessories). Inside the face oval, anything that is not face skin is an occluder; the
 * shader then shows the frame there unwarped. Runs on a small copy of the frame every other frame.
 */
import { ImageSegmenter } from '@mediapipe/tasks-vision';
import { fetchWithProgress, visionFileset } from '../scan/detector';
import { makeRunGuard, type GuardState, type GuardStorage } from '../runGuard';

export const SELFIE_MULTICLASS_URL = '/models/selfie_multiclass_256x256.tflite';

/** Classes that count as covering the face (hair, body skin = hands, accessories). */
export const OCCLUDER_CLASSES = [1, 2, 5] as const;

/**
 * Occluder confidence per pixel from the per-class confidence masks: sum of the occluder classes,
 * scaled to 0..255. Pure, unit-tested.
 */
export function occluderMask(classMasks: ArrayLike<number>[], out?: Uint8Array): Uint8Array {
  const n = classMasks[0]?.length ?? 0;
  const o = out && out.length === n ? out : new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (const k of OCCLUDER_CLASSES) c += classMasks[k]?.[i] ?? 0;
    o[i] = Math.max(0, Math.min(255, Math.round(c * 255)));
  }
  return o;
}

/**
 * Same from the segmenter's single category mask (one class index per pixel): 255 where the class
 * covers the face. One read-back instead of six confidence masks (the GPU read-back dominates).
 */
export function occluderFromCategories(cat: ArrayLike<number>, out?: Uint8Array): Uint8Array {
  const o = out && out.length === cat.length ? out : new Uint8Array(cat.length);
  for (let i = 0; i < cat.length; i++) { const c = cat[i]; o[i] = c === 1 || c === 2 || c === 5 ? 255 : 0; }
  return o;
}

/** Hands (and any bare skin that is not the face: class 2) from the category mask, 255 = hand. The virtual accessories are erased there. Pure. */
export function handsFromCategories(cat: ArrayLike<number>, out?: Uint8Array): Uint8Array {
  const o = out && out.length === cat.length ? out : new Uint8Array(cat.length);
  for (let i = 0; i < cat.length; i++) o[i] = cat[i] === 2 ? 255 : 0;
  return o;
}

/**
 * Glasses frames are thin "accessory" (class 5) structures that sit ON the face and move with it, so they must be warped with the skin: if
 * they are classed as occluders the frames stay frozen while the face behind them changes, which tears the picture along the rims. A hand
 * or a mask is a thick blob. This relabels accessory pixels that do not survive a morphological opening of `radius` cells (thin parts:
 * frames, temples, a chain) as face skin (3), in place, and leaves thick accessories (hand-held objects, a mask, a big hat) alone.
 * Pure, unit-tested.
 */
export function dropThinAccessories(cat: Uint8Array, width: number, height: number, radius = 3): Uint8Array {
  const n = width * height;
  let any = false;
  for (let i = 0; i < n; i++) if (cat[i] === 5) { any = true; break; }
  if (!any || radius < 1) return cat;
  const a = new Uint8Array(n), b = new Uint8Array(n);
  for (let i = 0; i < n; i++) a[i] = cat[i] === 5 ? 1 : 0;
  // Separable box min (erode) / max (dilate); out-of-frame counts as "not accessory" for erosion.
  const pass = (src: Uint8Array, dst: Uint8Array, horizontal: boolean, erode: boolean) => {
    const len = horizontal ? width : height, lines = horizontal ? height : width;
    for (let l = 0; l < lines; l++) {
      for (let k = 0; k < len; k++) {
        let v = erode ? 1 : 0;
        for (let d = -radius; d <= radius; d++) {
          const kk = k + d;
          const s = kk < 0 || kk >= len ? 0 : src[horizontal ? l * width + kk : kk * width + l];
          if (erode ? !s : s) { v = erode ? 0 : 1; break; }
        }
        dst[horizontal ? l * width + k : k * width + l] = v;
      }
    }
  };
  pass(a, b, true, true); pass(b, a, false, true);   // erode
  pass(a, b, true, false); pass(b, a, false, false); // dilate: `a` is now the opened accessory mask
  for (let i = 0; i < n; i++) if (cat[i] === 5 && !a[i]) cat[i] = 3;
  return cat;
}

/**
 * "Person" (anything that is not background: hair, skin, clothes, accessories) from the category mask, 255 = person, grown by
 * `grow` cells so the segmenter's slightly-off outline never leaves a sliver of the person classed as background. The live
 * warp lets the background keep still and only bends what belongs to the person. Pure, unit-tested.
 */
export function personFromCategories(cat: ArrayLike<number>, width: number, height: number, grow = 2, out?: Uint8Array): Uint8Array {
  const n = width * height;
  const o = out && out.length === n ? out : new Uint8Array(n);
  const tmp = new Uint8Array(n);
  for (let y = 0; y < height; y++) {            // horizontal pass
    for (let x = 0; x < width; x++) {
      let v = 0;
      for (let k = -grow; k <= grow && !v; k++) { const xx = x + k; if (xx >= 0 && xx < width && cat[y * width + xx] !== 0) v = 255; }
      tmp[y * width + x] = v;
    }
  }
  for (let y = 0; y < height; y++) {            // vertical pass
    for (let x = 0; x < width; x++) {
      let v = 0;
      for (let k = -grow; k <= grow && !v; k++) { const yy = y + k; if (yy >= 0 && yy < height && tmp[yy * width + x]) v = 255; }
      o[y * width + x] = v;
    }
  }
  return o;
}

/** How much wider than the face the segmentation crop is: the warp's ring band reaches ~1 face radius beyond the face outline. */
export const SEGMENT_CROP = 2.2;

export interface CropRect { sx: number; sy: number; size: number }

/** The square (video pixels) around the face that is fed to the segmenter: SEGMENT_CROP times the larger side of the face box (0..1 fractions of the frame). */
export function cropAround(box: { x0: number; y0: number; x1: number; y1: number }, vw: number, vh: number, k = SEGMENT_CROP): CropRect {
  const size = Math.max((box.x1 - box.x0) * vw, (box.y1 - box.y0) * vh) * k;
  return { sx: ((box.x0 + box.x1) / 2) * vw - size / 2, sy: ((box.y0 + box.y1) / 2) * vh - size / 2, size };
}

/**
 * Category mask of a face crop (cw x ch cells) laid back onto the whole-frame grid (gw x gh) the shader samples. Outside the crop nothing
 * is known, so it counts as face skin (class 3): not an occluder, and "person" (the background is not frozen there; the warp does not reach it).
 * Pure, unit-tested.
 */
export function cropToFrameGrid(cat: ArrayLike<number>, cw: number, ch: number, crop: CropRect, vw: number, vh: number, gw: number, gh: number, out?: Uint8Array): Uint8Array {
  const o = out && out.length === gw * gh ? out : new Uint8Array(gw * gh);
  for (let y = 0; y < gh; y++) {
    const v = Math.floor((((y + 0.5) / gh) * vh - crop.sy) / crop.size * ch);
    for (let x = 0; x < gw; x++) {
      const u = Math.floor((((x + 0.5) / gw) * vw - crop.sx) / crop.size * cw);
      o[y * gw + x] = u >= 0 && u < cw && v >= 0 && v < ch ? cat[v * cw + u] : 3;
    }
  }
  return o;
}

/**
 * True when a mask grid still fits a frame of vw x vh: after the video size changes (a phone turned sideways, another camera) a mask made for
 * the old shape would sit in the wrong place until the next pass, so it is dropped instead. Pure, unit-tested.
 */
export function maskFitsFrame(mask: { width: number; height: number } | null, vw: number, vh: number): boolean {
  return !mask || (mask.height > 0 && vh > 0 && Math.abs(mask.width / mask.height - vw / vh) <= 0.05 * (vw / vh));
}

/** A segmentation pass slower than this (ms, smoothed) switches the mask off: smooth video wins. */
export const MAX_SEGMENT_MS = 160;

/**
 * Frames to wait before the next segmentation so it costs at most `budget` of the time: a 35 ms pass
 * at 33 ms frames runs every 5th frame, an 85 ms pass every 11th. Clamped to 2..12 frames.
 */
export function segmentInterval(costMs: number, frameMs: number, budget = 0.25): number {
  if (!(costMs > 0) || !(frameMs > 0)) return 2;
  return Math.max(2, Math.min(12, Math.ceil(costMs / (budget * frameMs))));
}

export { GUARD_EXPIRY_MS, type GuardStorage } from '../runGuard';
export type MaskGuardState = GuardState;

/** The hand / hair mask's crash guard: see runGuard.ts. `?mask=1` forces it on, `?mask=0` off. */
export function makeMaskGuard(storage: GuardStorage | null, search = '', now: () => number = Date.now) {
  return makeRunGuard('chom.liveMask', 'mask', storage, search, now);
}

export interface OcclusionMask { data: Uint8Array; width: number; height: number }
/** Same shape; 255 = person, 0 = background. */
export type PersonMask = OcclusionMask;

export class OcclusionTracker {
  private seg: ImageSegmenter | null = null;
  private loading: Promise<void> | null = null;
  private canvas = document.createElement('canvas');
  private ctx = this.canvas.getContext('2d', { willReadFrequently: true });
  private lastTs = 0;
  private wait = 0;
  private grid: Uint8Array | null = null;
  mask: OcclusionMask | null = null;
  person: PersonMask | null = null;
  /** Hand mask on the same grid (255 = hand); null until a pass has run. */
  hands: OcclusionMask | null = null;
  failed = false;
  /** Smoothed cost of one segmentation pass (ms); 0 until measured. */
  costMs = 0;
  /** Successful segmentation passes so far. */
  passes = 0;
  /** True when it switched itself off for being too slow (as opposed to failing to load). */
  tooSlow = false;
  delegate: 'GPU' | 'CPU' | null = null;

  /** `onProgress`: the model download (fraction known) and then the start-up (the GPU warm-up blocks for a moment). */
  private listeners = new Set<(p: { phase: 'download' | 'init'; fraction: number }) => void>();
  private lastProgress: { phase: 'download' | 'init'; fraction: number } | null = null;

  load(onProgress?: (p: { phase: 'download' | 'init'; fraction: number }) => void): Promise<void> {
    // Every caller gets progress, not just the first (re-opening the mirror while the model still loads).
    const emit = (p: { phase: 'download' | 'init'; fraction: number }) => { this.lastProgress = p; for (const l of this.listeners) l(p); };
    if (onProgress) { this.listeners.add(onProgress); if (this.lastProgress) onProgress(this.lastProgress); }
    this.loading ??= (async () => {
      try {
        emit({ phase: 'download', fraction: 0 });
        const [fileset, buf] = await Promise.all([
          visionFileset(),
          fetchWithProgress(SELFIE_MULTICLASS_URL, (n, total) => emit({ phase: 'download', fraction: total > 0 ? Math.min(1, n / total) : 0 })),
        ]);
        emit({ phase: 'init', fraction: 1 });
        const make = (delegate: 'GPU' | 'CPU') => ImageSegmenter.createFromOptions(fileset, {
          baseOptions: { modelAssetBuffer: buf, delegate },
          runningMode: 'VIDEO', outputCategoryMask: true, outputConfidenceMasks: false,
        });
        // GPU is ~10x faster than CPU for this model (34 vs 340 ms measured) but its first call compiles
        // shaders (seconds): do that here, during loading, not in the middle of the live picture.
        try { this.seg = await make('GPU'); this.delegate = 'GPU'; } catch { this.seg = await make('CPU'); this.delegate = 'CPU'; }
        this.warmUp();
      } catch (err) {
        console.warn('[live] occlusion mask unavailable', err);
        this.failed = true;
      }
    })();
    return this.loading;
  }

  private warmUp(): void {
    if (!this.seg) return;
    try {
      const c = document.createElement('canvas'); c.width = 256; c.height = 144;
      const r = this.seg.segmentForVideo(c, ++this.lastTs);
      r.categoryMask?.getAsUint8Array();
      r.close();
    } catch { /* the first real frame will tell */ }
  }

  /** Updates the mask from the video (every `every`-th call). Cheap no-op until the model is ready. */
  update(video: HTMLVideoElement, nowMs: number, frameMs = 33, faceBox?: { x0: number; y0: number; x1: number; y1: number } | null): void {
    if (!this.seg || !this.ctx) return;
    if (this.wait > 0) { this.wait--; return; }
    this.wait = segmentInterval(this.costMs, frameMs) - 1;
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh) return;
    if (!maskFitsFrame(this.mask, vw, vh) || !maskFitsFrame(this.person, vw, vh)) { this.mask = null; this.person = null; this.hands = null; }
    // The mask handed to the shader is a whole-frame grid: 256 cells wide as before, or 512 when a face crop was segmented (the crop holds
    // far more detail than a 256-wide frame grid can show: a face 18% of the frame height measured IoU 0.84 at 256 and higher at 512).
    const gw = faceBox ? 512 : 256, gh = Math.max(2, Math.round((gw * vh) / vw));
    // With a face found, the segmenter sees a square crop around it (the model works at 256 x 256 whatever the input, so a small face in a wide
    // frame gets only a few dozen cells: occluder IoU 0.67 at a face 18% of the frame height; the crop gives 0.94, at the same ~28 ms a pass).
    const crop = faceBox && faceBox.x1 > faceBox.x0 && faceBox.y1 > faceBox.y0 ? cropAround(faceBox, vw, vh) : null;
    const w = crop ? 256 : gw, h = crop ? 256 : gh;
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    if (crop) { this.ctx.fillStyle = '#505860'; this.ctx.fillRect(0, 0, w, h); this.ctx.drawImage(video, crop.sx, crop.sy, crop.size, crop.size, 0, 0, w, h); }
    else this.ctx.drawImage(video, 0, 0, w, h);
    const ts = Math.max(Math.round(nowMs), this.lastTs + 1);
    this.lastTs = ts;
    try {
      const t0 = performance.now();
      const res = this.seg.segmentForVideo(this.canvas, ts);
      try {
        const cat = res.categoryMask;
        if (!cat) return;
        const cats = cat.getAsUint8Array();
        const grid = crop ? cropToFrameGrid(cats, cat.width, cat.height, crop, vw, vh, gw, gh, this.grid ?? undefined) : cats;
        if (crop) this.grid = grid;
        dropThinAccessories(grid as Uint8Array, crop ? gw : cat.width, crop ? gh : cat.height, crop ? 3 : 1); // glasses frames move with the face
        const mw = crop ? gw : cat.width, mh = crop ? gh : cat.height;
        this.mask = { data: occluderFromCategories(grid, this.mask?.data), width: mw, height: mh };
        this.person = { data: personFromCategories(grid, mw, mh, crop ? 3 : 2, this.person?.data), width: mw, height: mh };
        this.hands = { data: handsFromCategories(grid, this.hands?.width === mw && this.hands.height === mh ? this.hands.data : undefined), width: mw, height: mh };
      } finally { res.close(); }
      const cost = performance.now() - t0;
      this.passes++;
      this.costMs = this.costMs ? this.costMs * 0.7 + cost * 0.3 : cost;
      if (this.costMs > MAX_SEGMENT_MS) {
        // Too slow here (older phone / CPU fallback): a choppy picture is worse than no hand mask.
        console.warn(`[live] occlusion mask off: ${this.costMs.toFixed(0)} ms per pass on ${this.delegate}`);
        this.failed = true; this.tooSlow = true; this.mask = null; this.person = null; this.hands = null; this.dispose();
      }
    } catch (err) {
      console.warn('[live] segmentation failed', err);
      this.failed = true;
      this.dispose();
    }
  }

  /**
   * Frees the segmenter (its WASM memory). `loading` is reset so a later `load()` really starts again, and the stale
   * mask is dropped; a "too slow" verdict stays (this device cannot run it), other failures may be retried.
   */
  dispose(): void {
    try { this.seg?.close(); } catch { /* already closed */ }
    this.seg = null;
    this.loading = null;
    this.mask = null;
    this.person = null;
    this.hands = null;
    this.wait = 0;
    if (!this.tooSlow) this.failed = false;
  }
}

/**
 * ONE segmenter for the whole page: loading it costs ~27 s on a phone the first time (16 MB model + GPU shader
 * warm-up, measured from the dev-phone log), so closing and re-opening the mirror must not pay that again. It is
 * freed when a scan starts (a phone cannot hold two vision engines next to the face tracker).
 */
let shared: OcclusionTracker | null = null;
/**
 * Warms the HTTP / service-worker cache with the 16 MB hand-and-hair model (download only, no GPU work) so the first "See it live" does not
 * wait for it: on a real connection that download is the longest part of the cold start. Never throws.
 */
export function prefetchSegmenterModel(): void {
  void fetch(SELFIE_MULTICLASS_URL).then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => { /* fetched again when the mirror opens */ });
}

/** Mirrors currently showing the shared engine's picture: it is never freed under one of them. */
let holders = 0;
export function holdOcclusion(): () => void { holders++; let done = false; return () => { if (!done) { done = true; holders = Math.max(0, holders - 1); } }; }

/** How long the tab stays hidden, with no mirror open, before the segmenter's GPU graph is given back. */
export const HIDDEN_RELEASE_MS = 30_000;
let hiddenTimer: ReturnType<typeof setTimeout> | null = null;
let hookInstalled = false;
/**
 * A tab that sits in the background with the mirror closed should not keep the segmenter's GPU graph (measured: ~440 textures, ~66 shader programs,
 * ~19 MB of JS heap; a reload costs 0.4 s with the model cached). Freed after HIDDEN_RELEASE_MS hidden and no mirror open; it reloads on the next open.
 */
function installHiddenRelease(): void {
  if (hookInstalled || typeof document === 'undefined') return;
  hookInstalled = true;
  document.addEventListener('visibilitychange', () => {
    if (hiddenTimer) { clearTimeout(hiddenTimer); hiddenTimer = null; }
    if (document.visibilityState === 'hidden') {
      hiddenTimer = setTimeout(() => { hiddenTimer = null; if (holders === 0 && document.visibilityState === 'hidden') disposeOcclusion(); }, HIDDEN_RELEASE_MS);
    }
  });
}

export function getOcclusion(): OcclusionTracker { installHiddenRelease(); return (shared ??= new OcclusionTracker()); }
export function disposeOcclusion(): void { shared?.dispose(); }

/** How long the loading screen waits for the hand mask before the mirror goes live without it (it joins when ready). */
export const MASK_WAIT_MS = 6000;
