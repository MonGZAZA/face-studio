/** Single-photo "scan" (upload fallback). Browser-only: decoding + MediaPipe IMAGE mode. */
import { fromSource, toCanvas, type RGBAImage } from '../core/image';
import type { ScanResult } from '../core/types';
import { detectImage, unpackResult } from './detector';
import { MAX_FRAME_SIDE } from './frameGrab';
import { estimatePose } from './pose';
import { cropResize, faceRect, measureFace, QUALITY_CROP_SIDE } from './quality';
import { makeCapturedView, makeScanResult } from './views';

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
  } finally {
    URL.revokeObjectURL(url);
  }
}

/** Detect a face in a photo and wrap it as a one-view ScanResult (source 'photo'); null when no face is found. */
export async function detectPhoto(file: Blob): Promise<ScanResult | null> {
  const image = await decode(file);
  const res = await detectImage(toCanvas(image));
  const { landmarks, transform } = unpackResult(res);
  if (!landmarks) return null;
  const pose = estimatePose(landmarks, image.width, image.height, transform);
  const q = measureFace(cropResize(image, faceRect(landmarks, image.width, image.height), QUALITY_CROP_SIDE));
  const view = makeCapturedView({
    tag: 'photo', image, landmarks, transform, pose, sharpness: q.sharpness, brightness: q.brightness, timestamp: Date.now(),
  });
  return makeScanResult([view], 'photo');
}
