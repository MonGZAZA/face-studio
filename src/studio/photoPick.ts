/**
 * Tap-to-select in the Photo view: maps a tap on an `object-fit: contain` canvas back to photo
 * pixels, then to the nearest face landmark (vertex 0..467). Pure, so it is unit-tested.
 */

export interface Rect { left: number; top: number; width: number; height: number }

/** Client point -> image pixel for an image drawn with object-fit: contain in `rect`. Null if outside the image. */
export function containToImage(rect: Rect, imgW: number, imgH: number, clientX: number, clientY: number): { x: number; y: number } | null {
  if (rect.width <= 0 || rect.height <= 0 || imgW <= 0 || imgH <= 0) return null;
  const s = Math.min(rect.width / imgW, rect.height / imgH);
  const dw = imgW * s, dh = imgH * s;
  const ox = rect.left + (rect.width - dw) / 2, oy = rect.top + (rect.height - dh) / 2;
  const x = (clientX - ox) / s, y = (clientY - oy) / s;
  if (x < 0 || y < 0 || x > imgW || y > imgH) return null;
  return { x, y };
}

/**
 * Nearest mesh landmark (0..467) to an image pixel, or null if the tap is further than `maxFrac` of
 * the face width from every landmark (i.e. a tap on hair or background).
 */
export function nearestLandmark(landmarks: ArrayLike<number>, imgW: number, imgH: number, x: number, y: number, maxFrac = 0.08): number | null {
  let best = -1, bestD = Infinity, minX = Infinity, maxX = -Infinity;
  for (let i = 0; i < 468; i++) {
    const lx = landmarks[i * 3] * imgW, ly = landmarks[i * 3 + 1] * imgH;
    minX = Math.min(minX, lx); maxX = Math.max(maxX, lx);
    const d = (lx - x) ** 2 + (ly - y) ** 2;
    if (d < bestD) { bestD = d; best = i; }
  }
  const faceW = maxX - minX;
  if (best < 0 || Math.sqrt(bestD) > maxFrac * faceW) return null;
  return best;
}
