import { describe, expect, it } from 'vitest';
import { SEGMENT_CROP, cropAround, cropToFrameGrid, occluderFromCategories, personFromCategories } from './occlusion';

describe('segmentation crop around the face', () => {
  it('is a square SEGMENT_CROP times the larger side of the face box, centred on it', () => {
    const c = cropAround({ x0: 0.4, y0: 0.3, x1: 0.6, y1: 0.7 }, 1280, 720); // face 256 x 288 px: the height is the larger side
    expect(c.size).toBeCloseTo(288 * SEGMENT_CROP, 5);
    expect(c.sx + c.size / 2).toBeCloseTo(640, 5);
    expect(c.sy + c.size / 2).toBeCloseTo(360, 5);
  });

  it('lays the crop back where it came from, and calls everything outside it face skin (no occluder, still "person")', () => {
    // a 4x4 crop whose left half is hair (class 1) and right half face skin (3); the crop covers the middle half of an 8x8-cell frame grid
    const cat = new Uint8Array(16); for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) cat[y * 4 + x] = x < 2 ? 1 : 3;
    const vw = 800, vh = 800;
    const crop = { sx: 200, sy: 200, size: 400 };
    const grid = cropToFrameGrid(cat, 4, 4, crop, vw, vh, 8, 8);
    const at = (x: number, y: number) => grid[y * 8 + x];
    expect(at(2, 3)).toBe(1);    // inside the crop, left half: hair
    expect(at(5, 3)).toBe(3);    // inside the crop, right half: face skin
    expect(at(0, 0)).toBe(3);    // outside the crop
    expect(at(7, 7)).toBe(3);
    const occluder = occluderFromCategories(grid);
    expect(occluder[3 * 8 + 2]).toBe(255);
    expect(occluder[0]).toBe(0);
    expect(personFromCategories(grid, 8, 8, 0)[0]).toBe(255);   // outside the crop is treated as person: the background is not frozen there
  });

  it('a crop that sticks out of the frame still maps every frame cell', () => {
    const cat = new Uint8Array(16).fill(1);
    const grid = cropToFrameGrid(cat, 4, 4, { sx: -300, sy: -300, size: 1000 }, 400, 400, 8, 8);
    expect(grid.every((v) => v === 1)).toBe(true); // the whole frame lies inside this crop
  });
});
