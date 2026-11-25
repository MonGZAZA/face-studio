/**
 * Occlusion mask for the live mirror: what covers the face (hands, hair, glasses) must NOT be warped
 * with it. MediaPipe's multi-class selfie segmenter (selfie_multiclass_256x256.tflite, Apache-2.0)
 * labels each pixel: 0 background, 1 hair, 2 body skin (hands, neck), 3 face skin, 4 clothes,
 * 5 others (accessories). Inside the face oval, anything that is not face skin is an occluder; the
 * shader then shows the frame there unwarped. Runs on a small copy of the frame every other frame.
 */
import { ImageSegmenter } from '@mediapipe/tasks-vision';
import { visionFileset } from '../scan/detector';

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

export interface OcclusionMask { data: Uint8Array; width: number; height: number }

export class OcclusionTracker {
  private seg: ImageSegmenter | null = null;
  private loading: Promise<void> | null = null;
  private canvas = document.createElement('canvas');
  private ctx = this.canvas.getContext('2d', { willReadFrequently: true });
  private lastTs = 0;
  private frame = 0;
  mask: OcclusionMask | null = null;
  failed = false;

  load(): Promise<void> {
    this.loading ??= (async () => {
      try {
        const [fileset, buf] = await Promise.all([
          visionFileset(),
          fetch(SELFIE_MULTICLASS_URL).then((r) => { if (!r.ok) throw new Error(`segmenter HTTP ${r.status}`); return r.arrayBuffer(); }),
        ]);
        this.seg = await ImageSegmenter.createFromOptions(fileset, {
          baseOptions: { modelAssetBuffer: new Uint8Array(buf), delegate: 'CPU' },
          runningMode: 'VIDEO', outputCategoryMask: false, outputConfidenceMasks: true,
        });
      } catch (err) {
        console.warn('[live] occlusion mask unavailable', err);
        this.failed = true;
      }
    })();
    return this.loading;
  }

  /** Updates the mask from the video (every `every`-th call). Cheap no-op until the model is ready. */
  update(video: HTMLVideoElement, nowMs: number, every = 2): void {
    if (!this.seg || !this.ctx || this.frame++ % every) return;
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh) return;
    const w = 256, h = Math.max(2, Math.round((256 * vh) / vw));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    this.ctx.drawImage(video, 0, 0, w, h);
    const ts = Math.max(Math.round(nowMs), this.lastTs + 1);
    this.lastTs = ts;
    try {
      const res = this.seg.segmentForVideo(this.canvas, ts);
      try {
        const masks = res.confidenceMasks ?? [];
        if (masks.length < 6) return;
        const arrays = masks.map((mk) => mk.getAsFloat32Array());
        const mw = masks[0].width, mh = masks[0].height;
        this.mask = { data: occluderMask(arrays, this.mask?.data), width: mw, height: mh };
      } finally { res.close(); }
    } catch (err) {
      console.warn('[live] segmentation failed', err);
      this.failed = true;
      this.dispose();
    }
  }

  dispose(): void {
    try { this.seg?.close(); } catch { /* already closed */ }
    this.seg = null;
  }
}
