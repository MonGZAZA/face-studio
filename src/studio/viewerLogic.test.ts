/**
 * Tests for the pure logic behind the clinic-style viewer features (the three.js drawing itself is
 * checked in the browser): change-map colours, face-only edge fade, measurement overlay geometry,
 * and the generated head's proportions.
 */
import { describe, expect, it } from 'vitest';
import { BOUNDARY_LOOPS, CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { distanceToLoop, edgeFade, faceOnlyFade, heatColor } from './meshUtils';
import { computeMetrics, measureOverlay } from '../analysis/metrics';
import { buildHead } from './head';

describe('change map colours', () => {
  it('is neutral grey for no change, red for added, blue for removed, and saturates at the scale', () => {
    const [r0, g0, b0] = heatColor(0);
    expect(Math.abs(r0 - g0)).toBeLessThan(1e-9);
    expect(Math.abs(g0 - b0)).toBeLessThan(1e-9);
    const up = heatColor(3), down = heatColor(-3);
    expect(up[0]).toBeGreaterThan(up[2]);     // red > blue
    expect(down[2]).toBeGreaterThan(down[0]); // blue > red
    expect(heatColor(10)).toEqual(heatColor(4)); // clamped at ±4 mm
    expect(heatColor(-10)).toEqual(heatColor(-4));
    // Monotonic: more change = more saturated.
    expect(heatColor(2)[0]).toBeLessThan(heatColor(3)[0]);
  });
});

describe('face-only edge fade', () => {
  const n = CANONICAL_POSITIONS.length / 3;
  const dist = distanceToLoop(CANONICAL_POSITIONS, CANONICAL_TRIANGLES, n, BOUNDARY_LOOPS.silhouette.filter((i) => i < n));
  const mouthY = (CANONICAL_POSITIONS[LM.mouthCornerLeft * 3 + 1] + CANONICAL_POSITIONS[LM.mouthCornerRight * 3 + 1]) / 2;
  const face = faceOnlyFade(dist, CANONICAL_POSITIONS, mouthY);
  const head = edgeFade(dist, 2.2);

  it('keeps the chin under the mouth visible (regression: it used to fade away)', () => {
    for (const i of [175, 199, 200, 18]) expect(face[i], `chin vertex ${i}`).toBeGreaterThan(0.9);
    // The wide head-mode fade is what erased it.
    expect(Math.min(...[175, 199, 200].map((i) => head[i]))).toBeLessThan(face[175]);
  });

  it('still fades exactly at the silhouette and keeps the inner face opaque', () => {
    for (const i of BOUNDARY_LOOPS.silhouette) expect(face[i]).toBeLessThan(0.05);
    for (const i of [1, 4, 6, 168, 13, 14, 159, 386]) expect(face[i]).toBeGreaterThan(0.99);
  });
});

describe('measurement overlay geometry', () => {
  const m = measureOverlay(CANONICAL_POSITIONS);
  const metrics = computeMetrics(CANONICAL_POSITIONS);

  it('uses the same (calibrated) values as the Analysis tab', () => {
    expect(m.angles.find((a) => a.id === 'nasolabial')!.value).toBeCloseTo(metrics.find((x) => x.id === 'nasolabial')!.value, 6);
    expect(m.angles.find((a) => a.id === 'nasofrontal')!.value).toBeCloseTo(metrics.find((x) => x.id === 'nasofrontal')!.value, 6);
    expect(m.eline.value).toBeCloseTo(metrics.find((x) => x.id === 'eline')!.value, 6);
  });

  it('drops the E-line foot perpendicularly onto the nose-tip-to-chin line (sagittal plane)', () => {
    const { from, to, lip, foot } = m.eline;
    const dy = to[1] - from[1], dz = to[2] - from[2];
    const fy = lip[1] - foot[1], fz = lip[2] - foot[2];
    expect(Math.abs(dy * fy + dz * fz)).toBeLessThan(1e-6);
    // Foot lies on the line.
    const cross = (foot[1] - from[1]) * dz - (foot[2] - from[2]) * dy;
    expect(Math.abs(cross)).toBeLessThan(1e-6);
  });

  it('reports plausible adult widths (mm) and ordered facial thirds', () => {
    const w = Object.fromEntries(m.widths.map((x) => [x.id, x.mm]));
    expect(w.icd).toBeGreaterThan(25); expect(w.icd).toBeLessThan(45);
    expect(w.alar).toBeGreaterThan(25); expect(w.alar).toBeLessThan(50);
    expect(w.mouth).toBeGreaterThan(w.alar);
    expect(m.thirds.y[0]).toBeGreaterThan(m.thirds.y[1]);
    expect(m.thirds.y[1]).toBeGreaterThan(m.thirds.y[2]);
  });

  it('follows edits: a higher bridge raises the nasofrontal angle', () => {
    const p = new Float32Array(CANONICAL_POSITIONS);
    p[LM.noseBridgeTop * 3 + 2] += 0.3; // radix forward 3 mm
    const after = measureOverlay(p).angles.find((a) => a.id === 'nasofrontal')!.value;
    expect(after).toBeGreaterThan(m.angles.find((a) => a.id === 'nasofrontal')!.value);
  });
});

describe('generated head proportions', () => {
  const rig = buildHead(CANONICAL_POSITIONS, CANONICAL_TRIANGLES, 'short');
  it('has a cephalic index typical of East / Southeast Asian heads (length ~1.2 x breadth)', () => {
    const breadth = 2 * rig.frame.a, length = rig.frame.cFront + rig.frame.cBack;
    expect(length / breadth).toBeGreaterThan(1.1);
    expect(length / breadth).toBeLessThan(1.35);
  });
  it('has a broad, rounded crown rather than a pointed top', () => {
    // Shell width just below the crown vs at mid height: a bullet top would be much narrower.
    const C = rig.frame.center;
    const widthAt = (yTarget: number) => {
      let mn = Infinity, mx = -Infinity;
      for (let k = 0; k < rig.shell.length / 3; k++) {
        if (Math.abs(rig.shell[k * 3 + 1] - yTarget) > 0.4 || rig.shell[k * 3 + 2] > C[2]) continue;
        mn = Math.min(mn, rig.shell[k * 3]); mx = Math.max(mx, rig.shell[k * 3]);
      }
      return mx - mn;
    };
    expect(widthAt(C[1] + 0.75 * rig.frame.bUp) / widthAt(C[1])).toBeGreaterThan(0.72);
  });
});

describe('Goode ratio (nose tip projection / length)', () => {
  it('is calibrated to the typical range on the average face and follows tip edits', async () => {
    const { createEditEngine } = await import('../edit');
    const goodeOf = (p: ArrayLike<number>) => computeMetrics(p).find((m) => m.id === 'goode')!.value;
    const g0 = goodeOf(CANONICAL_POSITIONS);
    expect(g0).toBeGreaterThanOrEqual(0.55);
    expect(g0).toBeLessThanOrEqual(0.6);
    const engine = createEditEngine({ positions: new Float32Array(CANONICAL_POSITIONS), uvs: new Float32Array(936), triangles: CANONICAL_TRIANGLES,
      texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) }, coverage: new Uint8Array(1), source: 'sample',
      stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 } } as never);
    expect(goodeOf(engine.apply({ 'nose.tipProjection': 1 }, { natural: false }).positions)).toBeGreaterThan(g0 + 0.01);
    expect(goodeOf(engine.apply({ 'nose.tipProjection': -1 }, { natural: false }).positions)).toBeLessThan(g0 - 0.01);
    // The overlay carries the same value.
    expect(measureOverlay(CANONICAL_POSITIONS).goode.value).toBeCloseTo(g0, 6);
  });
});
