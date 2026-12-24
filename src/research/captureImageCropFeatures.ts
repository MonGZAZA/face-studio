import type { CapturedView } from '../core/types';

const PATCH_SIZE = 8;

function grayAt(view: CapturedView, x: number, y: number): number {
  const px = Math.max(0, Math.min(view.image.width - 1, x));
  const py = Math.max(0, Math.min(view.image.height - 1, y));
  const x0 = Math.floor(px), y0 = Math.floor(py);
  const x1 = Math.min(view.image.width - 1, x0 + 1), y1 = Math.min(view.image.height - 1, y0 + 1);
  const fx = px - x0, fy = py - y0;
  const luminance = (ix: number, iy: number) => {
    const at = (iy * view.image.width + ix) * 4;
    const data = view.image.data;
    return .299 * data[at] + .587 * data[at + 1] + .114 * data[at + 2];
  };
  const top = luminance(x0, y0) * (1 - fx) + luminance(x1, y0) * fx;
  const bottom = luminance(x0, y1) * (1 - fx) + luminance(x1, y1) * fx;
  return (top * (1 - fy) + bottom * fy) / 255;
}

function patch(view: CapturedView, centerX: number, centerY: number, size: number): number[] {
  const values: number[] = [];
  for (let y = 0; y < PATCH_SIZE; y++) {
    for (let x = 0; x < PATCH_SIZE; x++) {
      const px = (centerX - size / 2 + (x + .5) * size / PATCH_SIZE) * view.image.width;
      const py = centerY * view.image.height - size * view.image.width / 2 +
        (y + .5) * size * view.image.width / PATCH_SIZE;
      values.push(grayAt(view, px, py));
    }
  }
  return values;
}

/** Low-resolution luminance patches directly from the five captured photos. */
export function captureImageCropFeatures(views: readonly CapturedView[]): number[] {
  if (views.length !== 5) throw new Error('image crop features expect five captured views');
  const byYaw = [...views].sort((a, b) => a.yawDeg - b.yawDeg);
  return byYaw.flatMap(view => {
    const lm = view.landmarks;
    const horizontal = lm[33 * 3] - lm[263 * 3];
    const vertical = (lm[33 * 3 + 1] - lm[263 * 3 + 1]) * view.image.height / view.image.width;
    const span = Math.max(.08, Math.hypot(horizontal, vertical));
    const nose = patch(view, lm[4 * 3], lm[4 * 3 + 1], .62 * span);
    const eyeX = (lm[133 * 3] + lm[362 * 3]) / 2;
    const eyeY = (lm[133 * 3 + 1] + lm[362 * 3 + 1]) / 2;
    const eyes = patch(view, eyeX, eyeY, .9 * span);
    return [...nose, ...eyes];
  });
}
