/**
 * Browser step after reconstruction: segment the person in the scan's side views (MediaPipe
 * multi-class selfie segmenter, the same model the live mirror uses) and refine the profile depth so
 * the 3D nose / lips / chin outline matches the photos (see silhouette.ts).
 *
 * Runs on the main thread (the segmenter needs WebGL / WASM there), on at most 4 small images, and
 * frees the segmenter afterwards (phones struggle with two vision engines held at once).
 */
import { ImageSegmenter } from '@mediapipe/tasks-vision';
import type { FaceModel } from '../core/types';
import { visionFileset } from '../scan/detector';
import { refineWithSilhouettes, type SilhouetteView } from './silhouette';
import { publicUrl } from '../basePath';

const MODEL_URL = publicUrl('models/selfie_multiclass_256x256.tflite');

export interface ProfileFitStats { views: number; maxCorrectionMm: number }

/** Person probability (1 - background) per pixel from the multi-class masks. Pure. */
export function personMask(background: ArrayLike<number>): Float32Array {
  const out = new Float32Array(background.length);
  for (let i = 0; i < out.length; i++) out[i] = 1 - background[i];
  return out;
}

export async function refineProfile(model: FaceModel, signal?: AbortSignal): Promise<ProfileFitStats | null> {
  // Prefer the full-resolution profile crops (new scans); fall back to the small hair views.
  type Src = { image: FaceModel['texture']; sim: SilhouetteView['sim']; yawDeg: number; distanceCm?: number; landmarks?: Float32Array; principal?: [number, number] };
  const pool: Src[] = model.profileViews?.length ? model.profileViews : (model.hairViews ?? []);
  const side = pool.filter((v) => Math.abs(v.yawDeg) >= 25)
    .sort((a, b) => Math.abs(b.yawDeg) - Math.abs(a.yawDeg)).slice(0, 4);
  if (!side.length) return { views: 0, maxCorrectionMm: 0 }; // nothing to fit (partial scan): not a failure
  let seg: ImageSegmenter | null = null;
  try {
    const [fileset, buf] = await Promise.all([
      visionFileset(),
      fetch(MODEL_URL).then((r) => { if (!r.ok) throw new Error(`segmenter HTTP ${r.status}`); return r.arrayBuffer(); }),
    ]);
    seg = await ImageSegmenter.createFromOptions(fileset, {
      baseOptions: { modelAssetBuffer: new Uint8Array(buf), delegate: 'CPU' },
      runningMode: 'IMAGE', outputCategoryMask: false, outputConfidenceMasks: true,
    });
    const views: SilhouetteView[] = [];
    for (const v of side) {
      const img = new ImageData(new Uint8ClampedArray(v.image.data), v.image.width, v.image.height);
      const res = seg.segment(img);
      try {
        const bg = res.confidenceMasks?.[0];
        if (!bg) continue;
        views.push({
          sim: v.sim, mask: personMask(bg.getAsFloat32Array()), maskWidth: bg.width, maskHeight: bg.height,
          width: v.image.width, height: v.image.height, yawDeg: v.yawDeg, distanceCm: v.distanceCm,
          landmarks: v.landmarks, principal: v.principal,
        });
      } finally { res.close(); }
    }
    if (signal?.aborted) return null;
    const r = refineWithSilhouettes(model.positions, views, { triangles: model.triangles });
    if (r.viewsUsed === 0) return { views: 0, maxCorrectionMm: 0 };
    if (signal?.aborted) return null;
    model.positions = r.positions;
    if (import.meta.env.DEV) {
      console.info('[profile] views', r.viewsUsed, 'max correction mm', r.maxCorrectionMm.toFixed(2),
        Object.fromEntries([...r.corrections].map(([k, d]) => [k, +(d * 10).toFixed(2)])));
    }
    return { views: r.viewsUsed, maxCorrectionMm: r.maxCorrectionMm };
  } catch (err) {
    console.warn('[profile] silhouette refinement skipped', err);
    return null;
  } finally {
    try { seg?.close(); } catch { /* closed */ }
  }
}
