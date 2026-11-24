import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, VERTEX_COUNT } from '../data/canonicalFace';
import { DEFAULT_IPD_CM, LM } from '../core/landmarks';
import { applySim, hornSimilarity, robustSimilarity, type Similarity } from './align';
import { fuseShape, poseFromRotation, type ViewObservation } from './fusion';
import { mulberry32 } from './math';
import { alignedError, irisCentres, makeTrueFace, poseRotation, renderLandmarks } from './testing/synth';

const N = VERTEX_COUNT;
const W = 720, H = 960;
const allOnes = new Float64Array(N).fill(1);
const similarityAll = (a: ArrayLike<number>, b: ArrayLike<number>): Similarity => hornSimilarity(a, b, allOnes);

function makeViews(seed: number, poses: [number, number][]): ViewObservation[] {
  const rand = mulberry32(seed);
  const truth = makeTrueFace();
  return poses.map(([yaw, pitch], k) => {
    const v = renderLandmarks(truth, yaw, pitch, {
      width: W, height: H, pxPerCm: 26 + (k % 3), noiseXYpx: 1.2, noiseZpx: 9, rand,
      offset: [((k * 37) % 41) - 20, ((k * 53) % 31) - 15],
    }, ((k * 7) % 5) - 2);
    return { landmarks: v.landmarks, width: W, height: H };
  });
}

const POSES: [number, number][] = [
  [0, 0], [-40, 0], [-30, 0], [-20, 0], [-10, 0], [10, 0], [20, 0], [30, 0], [40, 0], [0, 15], [0, -12],
];

describe('align', () => {
  it('recovers an exact similarity, including under anisotropic weighting', () => {
    const src = Float64Array.from(CANONICAL_POSITIONS);
    const truth: Similarity = { s: 23.5, R: poseRotation(27, -11, 6), t: [312, -455, 17] };
    const dst = new Float64Array(N * 3);
    for (let i = 0; i < N; i++) { const q = applySim(truth, src, i); dst.set(q, i * 3); }
    const { sim } = robustSimilarity(src, dst, allOnes, { depthWeight: 0.25 });
    expect(sim.s).toBeCloseTo(truth.s, 6);
    for (let j = 0; j < 9; j++) expect(sim.R[j]).toBeCloseTo(truth.R[j], 6);
    for (let j = 0; j < 3; j++) expect(sim.t[j]).toBeCloseTo(truth.t[j], 3);
  });

  it('reports pose angles with the documented signs', () => {
    const p = poseFromRotation(poseRotation(25, 10));
    expect(p.yawDeg).toBeCloseTo(25, 4);
    expect(p.pitchDeg).toBeCloseTo(10, 4);
  });
});

describe('fuseShape', () => {
  const truth = makeTrueFace();
  const canon = Float64Array.from(CANONICAL_POSITIONS);
  // How far the true face is from the canonical shape, after removing pose and scale.
  const perturbation = alignedError(canon, truth, similarityAll);

  it('fuses 11 noisy views into the true shape, far better than one frontal view', () => {
    const views = makeViews(1234, POSES);
    const fused = fuseShape(views);
    const single = fuseShape([views[0]]);

    const errFused = alignedError(fused.positions, truth, similarityAll);
    const errSingle = alignedError(single.positions, truth, similarityAll);

    expect(perturbation).toBeGreaterThan(0.15);
    expect(errFused).toBeLessThan(perturbation * 0.3);
    expect(errFused).toBeLessThan(errSingle * 0.6);
    expect(fused.alignments).toHaveLength(views.length);
    expect(fused.meanResidualCm).toBeGreaterThan(0);
    expect(fused.meanResidualCm).toBeLessThan(0.25);
    // Recovered yaw follows the synthetic poses.
    for (let k = 0; k < POSES.length; k++) expect(Math.abs(fused.alignments[k].yawDeg - POSES[k][0])).toBeLessThan(3);
    console.info(`[fusion] perturbation ${perturbation.toFixed(3)} cm, fused error ${errFused.toFixed(3)} cm, single-view error ${errSingle.toFixed(3)} cm, residual ${fused.meanResidualCm.toFixed(3)} cm`);
  });

  it('produces metric scale from the iris, centred and facing +Z', () => {
    const fused = fuseShape(makeViews(99, POSES));
    expect(fused.scaleSource).toBe('iris');
    const iris = irisCentres(truth);
    const trueIpd = Math.hypot(iris.left[0] - iris.right[0], iris.left[1] - iris.right[1], iris.left[2] - iris.right[2]);
    const expected = Float64Array.from(truth, (v) => (v * DEFAULT_IPD_CM) / trueIpd);
    const sim = similarityAll(fused.positions, expected);
    expect(sim.s).toBeGreaterThan(0.97);
    expect(sim.s).toBeLessThan(1.03);
    expect(Math.abs(fused.positions[LM.noseBridgeTop * 3])).toBeLessThan(1e-4);
    // Orientation: nose tip in front (+Z), forehead up (+Y), subject's left eye at +X.
    const p = fused.positions;
    expect(p[LM.noseTip * 3 + 2]).toBeGreaterThan(p[LM.noseBridgeTop * 3 + 2]);
    expect(p[LM.foreheadTop * 3 + 1]).toBeGreaterThan(p[LM.chin * 3 + 1]);
    expect(p[LM.eyeOuterLeft * 3]).toBeGreaterThan(0);
    // Rotation part of the alignment to the expected shape is ~identity.
    expect(sim.R[0]).toBeGreaterThan(0.995);
    expect(sim.R[4]).toBeGreaterThan(0.995);
    expect(sim.R[8]).toBeGreaterThan(0.995);
  });

  it('is robust to a blink and mouth movement in some views', () => {
    const views = makeViews(7, POSES);
    // Corrupt eyelids and lower lip in 3 views by 4 mm (in pixels at ~26 px/cm) vertically.
    for (const k of [2, 5, 7]) {
      for (const i of [...LM.eyeLeft, ...LM.eyeRight, 14, 17, 84, 314, 87, 317]) views[k].landmarks[i * 3 + 1] += (0.4 * 26) / H;
    }
    const fused = fuseShape(views);
    const err = alignedError(fused.positions, truth, similarityAll);
    expect(err).toBeLessThan(perturbation * 0.35);
  });

  it('single photo falls back gracefully (depth blended toward the canonical profile)', () => {
    const [front] = makeViews(5, [[0, 0]]);
    const fused = fuseShape([front]);
    expect(fused.positions.length).toBe(N * 3);
    for (const v of fused.positions) expect(Number.isFinite(v)).toBe(true);
    const err = alignedError(fused.positions, truth, similarityAll);
    expect(err).toBeLessThan(perturbation); // still closer to the person than the generic face
  });

  it('uses face width when iris landmarks are missing', () => {
    const views = makeViews(3, POSES).map((v) => ({ ...v, landmarks: v.landmarks.slice(0, 468 * 3) }));
    const fused = fuseShape(views);
    expect(fused.scaleSource).toBe('faceWidth');
    const width = fused.positions[454 * 3] - fused.positions[234 * 3];
    expect(width).toBeGreaterThan(13);
    expect(width).toBeLessThan(18);
  });
});
