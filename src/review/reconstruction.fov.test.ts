/**
 * REVIEW: the camera's field of view from the scan itself (reconstruct/focal.ts, note 84). Scans are rendered through independent pinhole
 * cameras with different true lenses (the synthetic landmarks carry no matrix, like a tracker that assumes 63 degrees): the estimate must
 * follow the lens, a camera at the 63 degree default must stay at the default (no harm), and an untrustworthy curve must not change anything.
 */
import { describe, expect, it } from 'vitest';
import { setAssumedVfovDeg, getAssumedVfovDeg } from '../cameraModel';
import { estimateFov } from '../reconstruct/focal';
import { reconstruct } from '../reconstruct/reconstruct';
import { ARC_POSES, makeScan, similarityError, trueFace, with478, type Camera } from './reconstructionSynth';

const FACE = trueFace(), F478 = with478(FACE);
const H = 640;
const camera = (vfov: number, dist: number): Camera => ({ width: 480, height: H, focalPx: H / 2 / Math.tan((vfov * Math.PI) / 360), distanceCm: dist });
const POSES = [...ARC_POSES, [-50, 0], [50, 0]] as [number, number][];
const scanFor = (vfov: number, dist: number, noise: number) =>
  makeScan(F478, POSES.map(([yaw, pitch]) => ({ yaw, pitch, noiseXY: noise, noiseZ: noise * 3 })), 0, camera(vfov, dist));
const viewsOf = (s: ReturnType<typeof scanFor>) => s.views.map((v) => ({ landmarks: v.landmarks, width: v.image.width, height: v.image.height, yawDeg: v.yawDeg }));

describe('review: field of view from the scan', () => {
  it('follows the lens: 50 / 63 / 75 / 90 degree cameras at 35 cm and 0.5 px noise land within 6 degrees and are trusted', () => {
    for (const vfov of [50, 63, 75, 90]) {
      const e = estimateFov(viewsOf(scanFor(vfov, 35, 0.5)))!;
      expect(e, `vfov ${vfov}`).not.toBeNull();
      expect(Math.abs(e.vfovDeg - vfov), `vfov ${vfov}: ${e.vfovDeg.toFixed(1)}`).toBeLessThan(6);
      expect(e.trusted, `vfov ${vfov}`).toBe(true);
    }
  });
  it('holds at other distances (28 and 50 cm) and 1 px noise', () => {
    for (const [dist, vfov] of [[28, 63], [28, 75], [50, 50], [50, 63]] as const) {
      const e = estimateFov(viewsOf(scanFor(vfov, dist, 1)))!;
      if (e.trusted) expect(Math.abs(e.vfovDeg - vfov), `dist ${dist} vfov ${vfov}: ${e.vfovDeg.toFixed(1)}`).toBeLessThan(9);
    }
  });
  it('the ordering is right: a wider lens never reads narrower than a tighter one', () => {
    const est = [50, 63, 75, 90].map((v) => estimateFov(viewsOf(scanFor(v, 35, 1)))!.vfovDeg);
    for (let i = 1; i < est.length; i++) expect(est[i]).toBeGreaterThan(est[i - 1]);
  });
  it('needs real parallax: a frontal-only scan, or too few views, gives no answer (the default stays)', () => {
    const s = scanFor(63, 35, 0.5);
    expect(estimateFov(viewsOf(s).slice(0, 4))).toBeNull();
    expect(estimateFov(viewsOf(s).filter((v) => Math.abs(v.yawDeg) < 12))).toBeNull();
  });
  it('is cheap: a full scan is estimated in seconds at most (about 0.7 s when the machine is idle)', () => {
    const v = viewsOf(scanFor(75, 35, 1));
    estimateFov(v);
    // Best of three: the whole suite runs on many workers at once, and a single timing under that load is noise.
    let best = Infinity;
    for (let i = 0; i < 3; i++) { const t = performance.now(); estimateFov(v); best = Math.min(best, performance.now() - t); }
    expect(best).toBeLessThan(10_000); // measured 0.7 s idle, 4-5 s after the heavy tests of this file on a busy PC; the bound only catches a blow-up // ~0.7 s on the dev PC for 13 views x 13 candidates; the reconstruction worker runs it off the main thread
  });
  it('reconstruct() records a trusted field of view and uses it; a 63 degree camera is left at the default', async () => {
    const wide = await reconstruct(scanFor(80, 35, 0.5), undefined, { textureSize: 128, delight: false });
    expect(wide.stats.cameraVfovDeg).toBeGreaterThan(70);
    expect(getAssumedVfovDeg()).toBeCloseTo(wide.stats.cameraVfovDeg!, 5);
    const normal = await reconstruct(scanFor(63, 35, 0.5), undefined, { textureSize: 128, delight: false });
    expect(Math.abs((normal.stats.cameraVfovDeg ?? 63) - 63)).toBeLessThan(6);
    setAssumedVfovDeg(undefined);
  }, 120_000);
  it('without a matrix (distances from the iris) the measured lens fixes the shape of a tight camera, and never hurts a 63 degree one', async () => {
    const noMatrix = (s: ReturnType<typeof scanFor>) => ({ ...s, views: s.views.map((v) => ({ ...v, transform: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]) })) });
    const err = async (vfov: number, measure: boolean) => {
      const m = await reconstruct(noMatrix(scanFor(vfov, 35, 1)), undefined, { textureSize: 64, delight: false, measureFov: measure });
      setAssumedVfovDeg(undefined);
      return similarityError(m.positions, FACE).mean * 10; // mm
    };
    const tightDefault = await err(50, false), tightMeasured = await err(50, true);
    expect(tightMeasured).toBeLessThan(tightDefault * 0.6); // 1.02 -> 0.33 mm measured
    const normalDefault = await err(63, false), normalMeasured = await err(63, true);
    expect(normalMeasured).toBeLessThan(normalDefault + 0.1);
  }, 180_000);
  it('a mis-tracked view does not move the answer: the halves must agree, otherwise the default stays', () => {
    const s = scanFor(75, 35, 0.5);
    const clean = estimateFov(viewsOf(s))!;
    const bad = viewsOf(s).map((v, k) => (k === 6 ? { ...v, landmarks: Float32Array.from(v.landmarks, (x, i) => x + ((i * 7919) % 13) / 13 * 0.04) } : v));
    const e = estimateFov(bad)!;
    expect(e.trusted === false || Math.abs(e.vfovDeg - clean.vfovDeg) < 5).toBe(true);
  });
});
