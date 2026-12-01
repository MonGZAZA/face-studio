/** Single-photo "scan" (upload fallback). Browser-only: decoding + MediaPipe IMAGE mode. */
import { fromSource, type RGBAImage } from '../core/image';
import type { ScanResult } from '../core/types';
import { detectImage, unpackResult } from './detector';
import { MAX_FRAME_SIDE } from './frameGrab';
import { estimatePose } from './pose';
import { cropResize, faceRect, measureFace, QUALITY_CROP_SIDE } from './quality';
import { makeCapturedView, makeScanResult } from './views';

/** The file is not an image this browser can read (a renamed PDF, a corrupt file, HEIC in a browser without support). */
export class PhotoDecodeError extends Error {
  constructor() { super('photo could not be decoded'); this.name = 'PhotoDecodeError'; }
}

/** Decode honouring EXIF orientation (phone photos), downscaled so the longer side <= MAX_FRAME_SIDE. */
async function decode(file: Blob): Promise<RGBAImage> {
  if (typeof createImageBitmap === 'function') {
    try {
      const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
      try { return fromSource(bmp, bmp.width, bmp.height, { maxSide: MAX_FRAME_SIDE }); } finally { bmp.close(); }
    } catch { /* fall through to <img> (older Safari, unusual formats) */ }
  }
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.decoding = 'async';
    img.src = url;
    await img.decode();
    return fromSource(img, img.naturalWidth, img.naturalHeight, { maxSide: MAX_FRAME_SIDE });
  } catch { throw new PhotoDecodeError(); } finally {
    URL.revokeObjectURL(url);
  }
}

export interface PhotoOptions {
  /** Not something the user is waiting on right now: never take the tracker from a live scan. */
  background?: boolean;
  /** Landmarks computed earlier for exactly this photo (the demo face): skips the tracker entirely. */
  known?: { landmarks: Float32Array; transform: Float32Array | null };
}

/** Detect a face in a photo and wrap it as a one-view ScanResult (source 'photo'); null when no face is found. */
export async function detectPhoto(file: Blob, opts: PhotoOptions = {}): Promise<ScanResult | null> {
  const image = await decode(file);
  const { landmarks, transform } = opts.known ?? unpackResult(await detectImage(
    // ImageData over the same pixels: no second full-size canvas copy (a 12 MP phone photo is ~8 MB at the 1920 cap).
    new ImageData(image.data as Uint8ClampedArray<ArrayBuffer>, image.width, image.height), { background: opts.background }));
  if (!landmarks) return null;
  const pose = estimatePose(landmarks, image.width, image.height, transform);
  const q = measureFace(cropResize(image, faceRect(landmarks, image.width, image.height), QUALITY_CROP_SIDE));
  const view = makeCapturedView({
    tag: 'photo', image, landmarks, transform, pose, sharpness: q.sharpness, brightness: q.brightness, timestamp: Date.now(),
  });
  return makeScanResult([view], 'photo');
}
