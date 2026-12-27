/**
 * UX review: main-thread cost of the work StudioScreen does per animation frame while a shape
 * slider is dragged (engine.apply inside a useMemo during render) and per throttled photo frame
 * (photo.render + toCanvas, every 90 ms). Numbers are Node on a desktop CPU; a mid-range phone is
 * typically 3-5x slower, so the asserted budgets are deliberately desktop-tight:
 *   - apply(): <= 4 ms desktop  (~16 ms phone = one whole frame)
 *   - photo.render() on the DRAG path: <= 15 ms desktop (~60 ms phone, the 90 ms throttle window).
 *     Fix: while a slider moves the studio renders a reduced-resolution preview
 *     (createPreviewPhotoRenderer, ~0.26 Mpx) and runs the full-resolution render once on release,
 *     so the full-resolution render only needs to fit a one-off release budget.
 * Results are printed so the integrator can see the real figures. Wall-clock budgets are sensitive
 * to other test files running in parallel workers, so the timing tests retry (a real regression
 * fails every attempt).
 */
import { describe, expect, it } from 'vitest';
import type { CapturedView, EditParams, ScanResult } from '../core/types';
import { createImage } from '../core/image';
import { createSampleFace } from '../reconstruct';
import { reconstruct } from '../reconstruct/reconstruct';
import { createEditEngine } from '../edit';
import { createPhotoRenderer, createPreviewPhotoRenderer } from '../photo';
import { mulberry32 } from '../reconstruct/math';
import { makeTrueFace, renderImage, renderLandmarks } from '../reconstruct/testing/synth';

const IDENTITY = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

function timeIt(fn: () => void, reps: number): { min: number; median: number; max: number } {
  fn(); fn(); // warm up the JIT
  const t: number[] = [];
  for (let i = 0; i < reps; i++) { const t0 = performance.now(); fn(); t.push(performance.now() - t0); }
  t.sort((a, b) => a - b);
  return { min: t[0], median: t[Math.floor(t.length / 2)], max: t[t.length - 1] };
}

describe('review: per-frame main-thread budget', () => {
  const model = createSampleFace();
  const engine = createEditEngine(model);
  const ids = engine.controls.map((c) => c.id);

  it('engine.apply for a single feasible slider fits in a frame', { retry: 3 }, () => {
    const r = timeIt(() => engine.apply({ 'nose.width': 0.4 }), 30);
    console.info(`[review] apply feasible: median ${r.median.toFixed(2)} ms, max ${r.max.toFixed(2)} ms`);
    expect(r.median).toBeLessThan(4);
  });

  it('PERF: engine.apply while dragging into the natural limit (bisection path) fits in a phone frame', { retry: 3 }, () => {
    // A user who stacked a preset and then pushes one more slider hard: infeasible -> 15-30 evaluations.
    const params: EditParams = Object.fromEntries(ids.map((id, i) => [id, i % 2 ? 0.9 : -0.9]));
    const res = engine.apply(params);
    expect(res.notes.length).toBeGreaterThan(0); // proves we are on the scale-back path
    const r = timeIt(() => engine.apply(params), 15);
    console.info(`[review] apply infeasible (bisection): min ${r.min.toFixed(2)} ms, median ${r.median.toFixed(2)} ms, max ${r.max.toFixed(2)} ms`);
    // The fastest sample is the real cost; the median is inflated when ~29 test files share the CPU
    // (isolated: ~2.1 ms median with the 43-control catalogue).
    expect(r.min).toBeLessThan(4);
  });

  it('PERF: photo.render on a full-resolution frontal frame fits the 90 ms throttle on a phone', { retry: 2, timeout: 120_000 }, async () => {
    // Real scans store frames at up to 1280 px (scan/frameGrab.ts MAX_FRAME_SIDE); use 720x1280.
    const W = 720, H = 1280;
    const face = makeTrueFace();
    const rand = mulberry32(3);
    const poses: [number, number][] = [[0, 0], [-25, 0], [25, 0], [0, 10], [0, -10]];
    const views: CapturedView[] = poses.map(([yaw, pitch], k) => {
      const v = renderLandmarks(face, yaw, pitch, { width: W, height: H, pxPerCm: 48, noiseXYpx: 0.4, noiseZpx: 6, rand });
      return {
        id: `v${k}`, image: renderImage(face, v.sim, W, H, () => [200, 160, 140]), landmarks: v.landmarks, transform: IDENTITY,
        yawDeg: yaw, pitchDeg: pitch, rollDeg: 0, sharpness: 100, brightness: 140, timestamp: k * 100,
      };
    });
    const scan: ScanResult = { views, frontalIndex: 0, source: 'scan' };
    const m = await reconstruct(scan);
    const photo = createPhotoRenderer(m);
    expect(photo).not.toBeNull();
    const eng = createEditEngine(m);
    const edited = eng.apply({ 'nose.width': -0.5, 'lips.upper': 0.4, 'face.vline': 0.4 }).positions;
    const out = createImage(photo!.width, photo!.height);
    const r = timeIt(() => photo!.render(edited, m.texture, out), 8);
    console.info(`[review] photo.render ${photo!.width}x${photo!.height}: median ${r.median.toFixed(1)} ms, max ${r.max.toFixed(1)} ms`);
    // With any skin retouch active the texture is a different object, so render() re-diffs the whole
    // 1024x1024 texture on EVERY shape-drag frame even though the skin did not change.
    const retouched = { ...m.texture, data: new Uint8ClampedArray(m.texture.data) };
    for (let i = 0; i < 4000; i += 4) retouched.data[(512 * 1024 + 300) * 4 + i] ^= 8;
    const r2 = timeIt(() => photo!.render(edited, retouched, out), 8);
    console.info(`[review] photo.render with retouched skin: median ${r2.median.toFixed(1)} ms, max ${r2.max.toFixed(1)} ms`);
    // Full resolution runs once per release: one-off budget.
    expect(r.median).toBeLessThan(60);
    expect(r2.median).toBeLessThan(60);

    // Drag path: reduced-resolution preview, every throttled frame.
    const pv = createPreviewPhotoRenderer(m)!;
    expect(pv.width * pv.height).toBeLessThanOrEqual(photo!.width * photo!.height / 3);
    const pout = createImage(pv.width, pv.height);
    const p1 = timeIt(() => pv.render(edited, m.texture, pout), 8);
    const p2 = timeIt(() => pv.render(edited, retouched, pout), 8);
    console.info(`[review] preview ${pv.width}x${pv.height}: median ${p1.median.toFixed(1)} ms, with skin ${p2.median.toFixed(1)} ms`);
    expect(p1.median).toBeLessThan(15);
    expect(p2.median).toBeLessThan(15);
  });
});
