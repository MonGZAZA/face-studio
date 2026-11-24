import { describe, expect, it } from 'vitest';
import { containToImage, nearestLandmark } from './photoPick';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';

describe('photo tap picking', () => {
  it('maps through object-fit: contain letterboxing', () => {
    // 1000x500 image in a 500x500 box: drawn 500x250, centred vertically (offset 125).
    const r = { left: 10, top: 20, width: 500, height: 500 };
    expect(containToImage(r, 1000, 500, 10, 145)).toEqual({ x: 0, y: 0 });
    expect(containToImage(r, 1000, 500, 260, 270)).toEqual({ x: 500, y: 250 });
    expect(containToImage(r, 1000, 500, 260, 50)).toBeNull(); // in the letterbox bar
  });

  it('finds the nearest landmark and ignores taps far from the face', () => {
    // Synthetic frontal landmarks: canonical face projected into a 1000x1000 image.
    const lm = new Float32Array(478 * 3);
    for (let i = 0; i < 468; i++) {
      lm[i * 3] = 0.5 + CANONICAL_POSITIONS[i * 3] / 40;
      lm[i * 3 + 1] = 0.5 - CANONICAL_POSITIONS[i * 3 + 1] / 40;
    }
    const tip = { x: lm[1 * 3] * 1000, y: lm[1 * 3 + 1] * 1000 };
    const hit = nearestLandmark(lm, 1000, 1000, tip.x + 1, tip.y + 1);
    expect(hit).not.toBeNull();
    // Nearest is the tip or one of its immediate neighbours (all within ~2 px here).
    const d = Math.hypot(lm[hit! * 3] * 1000 - tip.x, lm[hit! * 3 + 1] * 1000 - tip.y);
    expect(d).toBeLessThan(10);
    expect(nearestLandmark(lm, 1000, 1000, 20, 20)).toBeNull();
  });
});
