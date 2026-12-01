import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { computeMetrics } from '../analysis/metrics';
import { findCrossing, maskSampler, refineWithSilhouettes, type SilhouetteView } from './silhouette';

const base = new Float32Array(CANONICAL_POSITIONS.subarray(0, 468 * 3));
const W = 640, H = 640, S = 24;

function simFor(yawDeg: number) {
  const a = (yawDeg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
  // Rotation about y; image centre at (W/2, H/2). py = -(s*(R1.p)+t1) => t1 = -H/2.
  return { s: S, R: [c, 0, s, 0, 1, 0, -s, 0, c], t: [W / 2, -H / 2, 0] };
}

/** Person mask of a mesh seen through `sim` (filled triangles, 1 = person); perspective at distance D. */
function rasterMask(pos: Float32Array, sim: ReturnType<typeof simFor>, D?: number): Float32Array {
  const m = new Float32Array(W * H);
  const P = (i: number): [number, number] => {
    const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2], R = sim.R;
    let px = sim.s * (R[0] * x + R[1] * y + R[2] * z) + sim.t[0], py = -(sim.s * (R[3] * x + R[4] * y + R[5] * z) + sim.t[1]);
    if (D) { const rho = 1 - (R[6] * x + R[7] * y + R[8] * z) / D; px = W / 2 + (px - W / 2) / rho; py = H / 2 + (py - H / 2) / rho; }
    return [px, py];
  };
  for (let t = 0; t < CANONICAL_TRIANGLES.length; t += 3) {
    const [a, b, c] = [P(CANONICAL_TRIANGLES[t]), P(CANONICAL_TRIANGLES[t + 1]), P(CANONICAL_TRIANGLES[t + 2])];
    const x0 = Math.max(0, Math.floor(Math.min(a[0], b[0], c[0]))), x1 = Math.min(W - 1, Math.ceil(Math.max(a[0], b[0], c[0])));
    const y0 = Math.max(0, Math.floor(Math.min(a[1], b[1], c[1]))), y1 = Math.min(H - 1, Math.ceil(Math.max(a[1], b[1], c[1])));
    const area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    if (Math.abs(area) < 1e-9) continue;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const px = x + 0.5, py = y + 0.5;
      const w0 = ((b[0] - px) * (c[1] - py) - (c[0] - px) * (b[1] - py)) / area;
      const w1 = ((c[0] - px) * (a[1] - py) - (a[0] - px) * (c[1] - py)) / area;
      if (w0 >= 0 && w1 >= 0 && 1 - w0 - w1 >= 0) m[y * W + x] = 1;
    }
  }
  return m;
}

function view(truth: Float32Array, yaw: number, D?: number): SilhouetteView {
  const sim = simFor(yaw);
  return { sim, mask: rasterMask(truth, sim, D), maskWidth: W, maskHeight: H, width: W, height: H, yawDeg: yaw, distanceCm: D };
}

/** "Truth": the canonical face with a more projected nose (bridge to tip) and chin. */
function truthFace(noseCm: number, chinCm: number): Float32Array {
  const t = new Float32Array(base);
  for (let i = 0; i < 468; i++) {
    const x = t[i * 3], y = t[i * 3 + 1];
    const nose = y < 3.4 && y > -2.2 ? Math.exp(-(x * x) / (2 * 0.5 * 0.5)) : 0;
    const chin = y < -6.2 ? Math.exp(-(x * x) / (2 * 1.5 * 1.5)) : 0;
    t[i * 3 + 2] += noseCm * nose + chinCm * chin;
  }
  return t;
}

describe('profile silhouette refinement', () => {
  it('finds sub-pixel edges in a soft mask', () => {
    const mask = new Float32Array(100 * 10);
    for (let y = 0; y < 10; y++) for (let x = 0; x < 100; x++) mask[y * 100 + x] = Math.max(0, Math.min(1, (60.3 - x)));
    const sample = maskSampler({ mask, maskWidth: 100, maskHeight: 10, width: 100, height: 10 });
    const r = findCrossing(sample, 55, 5, 1, 0, 15)!;
    expect(r).not.toBeNull();
    expect(Math.abs(55 + r.offsetPx - 60.3)).toBeLessThan(0.6);
  });

  it('changes nothing when the mesh already matches the outline', () => {
    const r = refineWithSilhouettes(base, [view(base, 70), view(base, -70)]);
    expect(r.viewsUsed).toBe(2);
    expect(r.maxCorrectionMm).toBeLessThan(0.4);
  });

  it('recovers a more projected nose (to ~0.7 mm) and chin (most of it) from side views', () => {
    const truth = truthFace(0.3, 0.3);
    const r = refineWithSilhouettes(base, [view(truth, 72), view(truth, -72), view(truth, 55), view(truth, 0)]);
    const err = (i: number) => Math.abs(r.positions[i * 3 + 2] - truth[i * 3 + 2]);
    const before = (i: number) => Math.abs(base[i * 3 + 2] - truth[i * 3 + 2]);
    for (const i of [LM.noseTip, 4, 195, 197]) {
      expect(before(i), `vertex ${i} before`).toBeGreaterThan(0.2);
      expect(err(i), `nose vertex ${i}`).toBeLessThan(0.07);
    }
    // The chin is harder (at ~70 deg the far cheek is often the outline at chin height): most of the 3 mm.
    for (const i of [175, 199]) expect(err(i), `chin vertex ${i}`).toBeLessThan(0.35 * before(i));
    // Width-type geometry is untouched (only depth changes), far parts too.
    expect(r.positions[LM.alaLeft * 3]).toBe(base[LM.alaLeft * 3]);
    expect(r.positions[LM.eyeOuterLeft * 3 + 2]).toBeCloseTo(base[LM.eyeOuterLeft * 3 + 2], 2);
    // And the clinic measurement moves toward the truth.
    const g = (p: Float32Array) => computeMetrics(p).find((m) => m.id === 'goode')!.value;
    expect(Math.abs(g(r.positions) - g(truth))).toBeLessThan(Math.abs(g(base) - g(truth)) * 0.4);
  });

  it('also pulls a too-projected nose back', () => {
    const truth = truthFace(-0.25, 0);
    const r = refineWithSilhouettes(base, [view(truth, 70), view(truth, -68)]);
    expect(r.positions[LM.noseTip * 3 + 2]).toBeLessThan(base[LM.noseTip * 3 + 2] - 0.15);
  });

  it('accounts for selfie-distance perspective (a magnified nose is not a longer nose)', () => {
    // Photos taken at 30 cm: the nose looks bigger. With the distance known, no false correction...
    const withD = refineWithSilhouettes(base, [view(base, 65, 30), view(base, -60, 30)]);
    expect(withD.maxCorrectionMm).toBeLessThan(0.5);
    // ...whereas ignoring perspective would wrongly "find" a more projected nose.
    const noD = refineWithSilhouettes(base, [{ ...view(base, 65, 30), distanceCm: undefined }, { ...view(base, -60, 30), distanceCm: undefined }]);
    expect(noD.maxCorrectionMm).toBeGreaterThan(1);
    // And a real difference is still moved toward the truth under perspective (conservatively: the smallest of the
    // corrections implied by the plausible camera distances, so it never overshoots).
    const truth = truthFace(0.3, 0);
    const r = refineWithSilhouettes(base, [view(truth, 65, 30), view(truth, -60, 30)]);
    const gain = r.positions[LM.noseTip * 3 + 2] - base[LM.noseTip * 3 + 2];
    expect(gain).toBeGreaterThan(0.03);
    expect(gain).toBeLessThan(0.31);
  });

  it('never applies more than the most favourable plausible camera distance justifies', () => {
    // The photos were taken at 30 cm, but the distance estimate (iris size under an assumed field of view) says 40 cm:
    // the sort of error a phone with a different field of view causes. A face with NO difference must stay put.
    const wrongDistance = [view(base, 65, 30), view(base, -60, 30)].map((v) => ({ ...v, distanceCm: 40 }));
    const single = refineWithSilhouettes(base, wrongDistance, { perspectiveSensitivity: false });
    const robust = refineWithSilhouettes(base, wrongDistance);
    expect(single.maxCorrectionMm).toBeGreaterThan(1.5);                        // the single estimate is fooled
    expect(robust.maxCorrectionMm).toBeLessThan(single.maxCorrectionMm * 0.5);  // the guard keeps most of that out
    // A real 3 mm difference is still found, in the right direction, and not overshot while the true distance (30 cm)
    // is inside the plausible range of the estimate (x0.8 .. x1.25): estimates of 30 and 36 cm.
    const truth = truthFace(0.3, 0);
    for (const D of [30, 36]) {
      const views = [view(truth, 65, 30), view(truth, -60, 30)].map((v) => ({ ...v, distanceCm: D }));
      const r = refineWithSilhouettes(base, views);
      const gained = r.positions[LM.noseTip * 3 + 2] - base[LM.noseTip * 3 + 2];
      expect(gained, `D ${D}`).toBeGreaterThan(0.03);
      expect(gained, `D ${D}`).toBeLessThan(0.31);
    }
  });

  it('applies nothing when the two sides disagree (real scans: pose error swings single views)', () => {
    const r = refineWithSilhouettes(base, [view(truthFace(0.3, 0.3), 55), view(base, -55)]);
    expect(r.maxCorrectionMm).toBeLessThan(0.3);
  });

  it('ignores frontal views and junk masks, and caps corrections', () => {
    const truth = truthFace(0.3, 0.3);
    expect(refineWithSilhouettes(base, [view(truth, 5), view(truth, -10)]).viewsUsed).toBe(0);
    const solid: SilhouetteView = { ...view(truth, 70), mask: new Float32Array(W * H).fill(1) };
    const empty: SilhouetteView = { ...view(truth, -70), mask: new Float32Array(W * H) };
    expect(refineWithSilhouettes(base, [solid, empty]).maxCorrectionMm).toBe(0);
    const huge = truthFace(2, 0); // 2 cm off: not trustworthy, never applied beyond the cap
    const r = refineWithSilhouettes(base, [view(huge, 72), view(huge, -72)]);
    expect(r.maxCorrectionMm).toBeLessThanOrEqual(6 + 1e-6);
  });
});
