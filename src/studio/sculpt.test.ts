import { describe, expect, it } from 'vitest';
import { PX_PER_UNIT, sculptParams } from './sculpt';

const CHIN_Y = -9.4;

describe('drag-to-sculpt mapping', () => {
  it('dragging a nostril outward widens the nose on either side', () => {
    const left = sculptParams({}, 'nose', { x: 1.6, y: -1 }, CHIN_Y, 0, 40, 0);
    const right = sculptParams({}, 'nose', { x: -1.6, y: -1 }, CHIN_Y, 0, -40, 0);
    expect(left.params['nose.width']).toBeCloseTo(40 / PX_PER_UNIT, 5);
    expect(right.params['nose.width']).toBeCloseTo(40 / PX_PER_UNIT, 5);
    const inward = sculptParams({}, 'nose', { x: 1.6, y: -1 }, CHIN_Y, 0, -40, 0);
    expect(inward.params['nose.width']).toBeLessThan(0);
  });

  it('dragging up raises eyes / brows / mouth, dragging the chin down lengthens it', () => {
    expect(sculptParams({}, 'eyes', { x: 3, y: 2.6 }, CHIN_Y, 0, 0, -30).params['eyes.height']).toBeGreaterThan(0);
    expect(sculptParams({}, 'brows', { x: 3, y: 4 }, CHIN_Y, 0, 0, -30).params['brows.height']).toBeGreaterThan(0);
    expect(sculptParams({}, 'lips', { x: 0, y: -4.5 }, CHIN_Y, 0, 0, -30).params['lips.position']).toBeGreaterThan(0);
    expect(sculptParams({}, 'jaw', { x: 0, y: -9 }, CHIN_Y, 0, 0, 30).params['chin.length']).toBeGreaterThan(0);
  });

  it('in profile, dragging toward the face front projects the chin / nose tip', () => {
    // Camera on the subject's left (yaw +90): the face front (+Z) is screen-left.
    const chin = sculptParams({}, 'jaw', { x: 0, y: -9 }, CHIN_Y, 90, -50, 0);
    expect(chin.params['chin.projection']).toBeGreaterThan(0);
    expect(chin.params['chin.width'] ?? 0).toBeCloseTo(0, 2);
    const nose = sculptParams({}, 'nose', { x: 0, y: -1 }, CHIN_Y, -90, 50, 0);
    expect(nose.params['nose.tipProjection']).toBeGreaterThan(0);
  });

  it('jaw corners sculpt the jaw, not the chin', () => {
    const r = sculptParams({}, 'jaw', { x: 6, y: -5 }, CHIN_Y, 0, 30, 0);
    expect(r.touched).toContain('jaw.width');
    expect(r.touched).not.toContain('chin.width');
  });

  it('builds on the starting value and clamps to the slider range', () => {
    const r = sculptParams({ 'lips.width': 0.9, 'nose.bridge': 0.3 }, 'lips', { x: 2.4, y: -4.3 }, CHIN_Y, 0, 400, 0);
    expect(r.params['lips.width']).toBe(1);
    expect(r.params['nose.bridge']).toBe(0.3);
  });

  it('a tiny jitter changes nothing', () => {
    expect(sculptParams({}, 'nose', { x: 1.6, y: -1 }, CHIN_Y, 0, 0.05, 0.05).touched).toEqual([]);
  });
});
