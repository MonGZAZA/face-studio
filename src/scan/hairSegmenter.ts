/**
 * MediaPipe hair segmentation (browser only): per-pixel hair confidence for a few scan frames, used to
 * fit the 3D hair to the person's real hair (volume, hairline, colour).
 *
 * Model: MediaPipe HairSegmenter (hair_segmenter.tflite, 782 KB, Apache-2.0), served from /models.
 * It shares the vision WASM engine already downloaded for face tracking. CPU delegate: it runs a few
 * times after the scan (not live), and the GPU delegate next to FaceLandmarker can stall older iPhones.
 */
import { ImageSegmenter } from '@mediapipe/tasks-vision';
import type { RGBAImage } from '../core/image';
import { visionFileset } from './detector';
import { publicUrl } from '../basePath';

export const HAIR_MODEL_URL = publicUrl('models/hair_segmenter.tflite');

let loading: Promise<ImageSegmenter> | null = null;

function load(): Promise<ImageSegmenter> {
  loading ??= (async () => {
    const [fileset, buf] = await Promise.all([
      visionFileset(),
      fetch(HAIR_MODEL_URL).then((r) => { if (!r.ok) throw new Error(`hair model HTTP ${r.status}`); return r.arrayBuffer(); }),
    ]);
    return ImageSegmenter.createFromOptions(fileset, {
      baseOptions: { modelAssetBuffer: new Uint8Array(buf), delegate: 'CPU' },
      runningMode: 'IMAGE',
      outputCategoryMask: false,
      outputConfidenceMasks: true,
    });
  })();
  loading.catch(() => { loading = null; });
  return loading;
}

/** Frees the segmenter (its WASM memory): call before a live scan, phones can't hold two engines well. */
export async function disposeHairSegmenter(): Promise<void> {
  const l = loading;
  loading = null;
  if (!l) return;
  try { (await l).close(); } catch { /* never loaded */ }
}

export interface HairMask { mask: Float32Array; width: number; height: number }

/** Hair confidence 0..1 per pixel of `img` (same size as the image). */
export async function segmentHair(img: RGBAImage): Promise<HairMask> {
  const seg = await load();
  const data = new ImageData(new Uint8ClampedArray(img.data), img.width, img.height);
  const res = seg.segment(data);
  try {
    const masks = res.confidenceMasks ?? [];
    const hair = masks[masks.length - 1]; // [background, hair]
    if (!hair) throw new Error('hair segmenter returned no mask');
    const raw = hair.getAsFloat32Array();
    let mask: Float32Array = raw.slice();
    const w = hair.width, h = hair.height;
    if (w !== img.width || h !== img.height) mask = resample(mask, w, h, img.width, img.height);
    return { mask, width: img.width, height: img.height };
  } finally {
    res.close();
  }
}

function resample(src: Float32Array, sw: number, sh: number, dw: number, dh: number): Float32Array {
  const out = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) for (let x = 0; x < dw; x++) {
    out[y * dw + x] = src[Math.min(sh - 1, Math.floor((y * sh) / dh)) * sw + Math.min(sw - 1, Math.floor((x * sw) / dw))];
  }
  return out;
}
