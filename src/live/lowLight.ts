/**
 * Low-light denoising before face detection (live mirror).
 *
 * Measured with the real FaceLandmarker on a public demo face darkened and noised like a dim room (see the Loop log in
 * docs/RESEARCH_NOTES.md, note 19): the tracker is very robust to darkness alone (landmark error 1.5 px at 15% brightness, no failure),
 * but dark AND noisy frames lose it: at 25% brightness with sigma-40 noise it failed on every frame, and at 15% with sigma 20 the error
 * was 10 px. A 1 px blur before detection removed the failures (0/4 instead of 4/4) and cut the error 10.1 -> 7.7 px. Brightening alone made
 * it worse (it amplifies the noise: 4.2 -> 6.6 px), and on mild noise the blur is neutral to slightly worse (4.2 -> 4.6), so it is only
 * switched on when the skin is dark, with hysteresis so it does not flicker. Pure decision here; the canvas lives in LiveMirror.
 */

/** Skin luma (0..1) below which the denoised copy of the frame is used for detection / above which it is dropped again. */
export const DENOISE_ON_BELOW = 0.13;
export const DENOISE_OFF_ABOVE = 0.2;

export function denoiseWanted(skinLuma: number, wasOn: boolean): boolean {
  if (!Number.isFinite(skinLuma)) return wasOn;
  return wasOn ? skinLuma < DENOISE_OFF_ABOVE : skinLuma < DENOISE_ON_BELOW;
}

/** A canvas copy of the video frame with a 1 px blur (when the browser supports canvas filters; otherwise a plain copy). */
export function createDenoiser() {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  const supported = !!ctx && 'filter' in ctx;
  return {
    supported,
    frame(video: HTMLVideoElement, w: number, h: number): HTMLCanvasElement | HTMLVideoElement {
      if (!ctx) return video;
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      ctx.filter = supported ? 'blur(1px)' : 'none';
      ctx.drawImage(video, 0, 0, w, h);
      return canvas;
    },
  };
}
