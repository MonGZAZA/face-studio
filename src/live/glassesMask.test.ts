import { describe, expect, it } from 'vitest';
import { dropThinAccessories, occluderFromCategories } from './occlusion';

const W = 64, H = 48;
const grid = () => new Uint8Array(W * H).fill(3);

describe('glasses frames in the occluder mask', () => {
  it('thin accessory strokes (frames) stop being occluders, thick ones (a held object) stay', () => {
    const cat = grid();
    for (let x = 10; x < 54; x++) for (let y = 20; y < 23; y++) cat[y * W + x] = 5; // a 3-cell-thick rim
    for (let x = 4; x < 18; x++) for (let y = 30; y < 44; y++) cat[y * W + x] = 5;  // a 14 x 14 blob
    dropThinAccessories(cat, W, H, 3);
    const occ = occluderFromCategories(cat);
    expect(occ[21 * W + 30]).toBe(0);       // frame: warped with the face
    expect(occ[37 * W + 10]).toBe(255);     // thick accessory: still protected
  });
  it('leaves hair and hands (classes 1, 2) alone and is a no-op without accessories', () => {
    const cat = grid();
    for (let x = 10; x < 54; x++) for (let y = 20; y < 23; y++) cat[y * W + x] = 2;
    const before = new Uint8Array(cat);
    dropThinAccessories(cat, W, H, 3);
    expect(cat).toEqual(before);
  });
});
