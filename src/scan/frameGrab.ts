/** Browser-only pixel grabbing from the live <video>. Keep logic in the pure modules. */
import { fromSource, type RGBAImage } from '../core/image';
import { cropSize, type Rect } from './quality';

/** Captured frames are downscaled so the longer side is at most this (bounds memory: ~8 MB per view at 1080p). */
export const MAX_FRAME_SIDE = 1920;

let cropCanvas: HTMLCanvasElement | null = null;
let cropCtx: CanvasRenderingContext2D | null = null;

/** Face crop (pixel rect of the unmirrored frame), downscaled like quality.cropResize, as an RGBAImage. */
export function grabCrop(video: HTMLVideoElement, rect: Rect, maxSide: number): RGBAImage | null {
  if (rect.w < 8 || rect.h < 8) return null;
  const { w, h } = cropSize(rect, maxSide);
  if (!cropCanvas) {
    cropCanvas = document.createElement('canvas');
    cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });
  }
  if (!cropCtx) return null;
  if (cropCanvas.width !== w) cropCanvas.width = w;
  if (cropCanvas.height !== h) cropCanvas.height = h;
  cropCtx.imageSmoothingEnabled = true;
  cropCtx.imageSmoothingQuality = 'medium';
  cropCtx.drawImage(video, rect.x, rect.y, rect.w, rect.h, 0, 0, w, h);
  const d = cropCtx.getImageData(0, 0, w, h);
  return { width: w, height: h, data: d.data };
}

/** The current UNMIRRORED video frame, longer side <= MAX_FRAME_SIDE. */
export function grabFrame(video: HTMLVideoElement): RGBAImage {
  return fromSource(video, video.videoWidth, video.videoHeight, { maxSide: MAX_FRAME_SIDE });
}

/** Shape-only extra views keep just a thumbnail (the landmarks carry the geometry): longer side <= this. */
export const THUMB_SIDE = 160;

/** A small copy of the current UNMIRRORED frame for shape-only extra views (~100 kB instead of ~8 MB). */
export function grabThumb(video: HTMLVideoElement): RGBAImage {
  return fromSource(video, video.videoWidth, video.videoHeight, { maxSide: THUMB_SIDE });
}
