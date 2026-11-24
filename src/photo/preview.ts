/**
 * Reduced-resolution photo renderer for live slider drags.
 *
 * A full-resolution warp of a 720x1280 frame costs ~15-20 ms on a desktop and 3-5x that on a phone,
 * which is most of the drag throttle window. While a slider moves the studio renders this preview
 * (the frontal photo box-filtered down by an integer factor, so ~1/4 of the pixels at factor 2) and
 * draws it scaled up; the full-resolution render runs once on release.
 */
import type { FaceModel } from '../core/types';
import { createImage, type RGBAImage } from '../core/image';
import { createPhotoRenderer, type DetailedPhotoRenderer } from './renderer';

/** Box-filter downscale by an integer factor (edge pixels average what is available). */
export function downscaleImage(img: RGBAImage, factor: number): RGBAImage {
  const f = Math.max(1, Math.floor(factor));
  const w = Math.max(1, Math.floor(img.width / f)), h = Math.max(1, Math.floor(img.height / f));
  const out = createImage(w, h);
  const s = img.data, d = out.data, W = img.width;
  const inv = 1 / (f * f);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let r = 0, g = 0, b = 0, a = 0;
      for (let dy = 0; dy < f; dy++) {
        let i = ((y * f + dy) * W + x * f) * 4;
        for (let dx = 0; dx < f; dx++, i += 4) { r += s[i]; g += s[i + 1]; b += s[i + 2]; a += s[i + 3]; }
      }
      const o = (y * w + x) * 4;
      d[o] = r * inv; d[o + 1] = g * inv; d[o + 2] = b * inv; d[o + 3] = a * inv;
    }
  }
  return out;
}

/**
 * Photo renderer at roughly `maxPixels` (default ~0.25 Mpx), or null when the model has no frontal
 * photo. Landmarks are normalised, so only the image changes. Returns the full renderer when the
 * photo is already small.
 */
export function createPreviewPhotoRenderer(model: FaceModel, maxPixels = 260_000): DetailedPhotoRenderer | null {
  const fr = model.frontal;
  if (!fr) return null;
  const px = fr.image.width * fr.image.height;
  const factor = Math.ceil(Math.sqrt(px / maxPixels));
  if (factor <= 1) return createPhotoRenderer(model);
  return createPhotoRenderer({ ...model, frontal: { image: downscaleImage(fr.image, factor), landmarks: fr.landmarks } });
}
