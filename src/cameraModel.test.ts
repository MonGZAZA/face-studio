import { afterEach, describe, expect, it } from 'vitest';
import { DEFAULT_VFOV_DEG, focalPxForHeight, getAssumedVfovDeg, loadCameraProfile, profileFor, saveCameraProfile, setAssumedVfovDeg } from './cameraModel';
import { assumedFocalPx, photoDistanceCm } from './photo/projection';
import { distanceFromIris } from './reconstruct/fusion';

afterEach(() => setAssumedVfovDeg(undefined));

describe('camera model', () => {
  it('defaults to MediaPipe 63 degrees and rejects values no lens can have', () => {
    expect(getAssumedVfovDeg()).toBe(DEFAULT_VFOV_DEG);
    for (const bad of [0, 10, 34, 111, 180, NaN, Infinity, null, undefined]) { setAssumedVfovDeg(75); setAssumedVfovDeg(bad as number); expect(getAssumedVfovDeg()).toBe(63); }
    setAssumedVfovDeg(80); expect(getAssumedVfovDeg()).toBe(80);
  });
  it('focal length follows the field of view', () => {
    expect(focalPxForHeight(720)).toBeCloseTo(720 / 2 / Math.tan((63 * Math.PI) / 360), 6);
    setAssumedVfovDeg(90); expect(assumedFocalPx(720)).toBeCloseTo(360, 6);
  });
  it('distances from the iris use the measured lens (a wider lens means a nearer face for the same iris size)', () => {
    const lm = new Float32Array(478 * 3);
    // Iris 20 px wide in a 720 px frame, on both eyes: centre 468 / 473, contour points 1-4 after it.
    for (const c of [468, 473]) {
      const cx = c === 468 ? 0.4 : 0.6;
      [[0, 0], [-10, 0], [0, -10], [10, 0], [0, 10]].forEach(([dx, dy], k) => { lm[(c + k) * 3] = cx + dx / 1280; lm[(c + k) * 3 + 1] = 0.4 + dy / 720; });
    }
    const d63 = photoDistanceCm(lm, 1280, 720)!, f63 = distanceFromIris(lm, 1280, 720)!;
    expect(d63).toBeCloseTo(f63, 6);
    setAssumedVfovDeg(90);
    expect(photoDistanceCm(lm, 1280, 720)!).toBeLessThan(d63 * 0.7); // tan(45) / tan(31.5) = 1.63: the focal length is 1.63x shorter
    expect(distanceFromIris(lm, 1280, 720)!).toBeLessThan(f63 * 0.7);
  });
  it('a saved profile is used only for the camera it was measured with', () => {
    const mem = new Map<string, string>();
    const storage = { get: (k: string) => mem.get(k) ?? null, set: (k: string, v: string) => { mem.set(k, v); } };
    expect(loadCameraProfile(storage)).toBeNull();
    saveCameraProfile(storage, { vfovDeg: 78, label: 'Front Camera' });
    const saved = loadCameraProfile(storage);
    expect(saved).toEqual({ vfovDeg: 78, label: 'Front Camera' });
    expect(profileFor('Front Camera', saved)).toBe(78);
    expect(profileFor('USB Webcam', saved)).toBe(63);
    expect(profileFor('', saved)).toBe(63);
    expect(profileFor('Front Camera', null)).toBe(63);
  });
  it('never throws on broken or hostile storage', () => {
    expect(loadCameraProfile({ get: () => '{not json' })).toBeNull();
    expect(loadCameraProfile({ get: () => JSON.stringify({ vfovDeg: 500, label: 'x' }) })).toBeNull();
    expect(loadCameraProfile({ get: () => JSON.stringify({ vfovDeg: '70', label: 'x' }) })).toBeNull();
    expect(loadCameraProfile({ get: () => { throw new Error('blocked'); } })).toBeNull();
    expect(() => saveCameraProfile({ set: () => { throw new Error('full'); } }, { vfovDeg: 70, label: 'x' })).not.toThrow();
    expect(loadCameraProfile(null)).toBeNull();
  });
});
