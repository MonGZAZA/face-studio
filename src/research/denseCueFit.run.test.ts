/**
 * Synthetic cue ablation for denseCueFit.ts.
 *
 * This is a solver sanity experiment, not a real-image benchmark: AST-Face
 * registered meshes provide the target shape, then controlled x/y/depth noise
 * and visibility confidence simulate an imperfect dense predictor. It verifies
 * that the fitting layer behaves sensibly before a gated Pixel3DMM/RealDenseFace
 * checkpoint is available.
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { similarityError } from '../review/reconstructionSynth';
import { buildShapeModel } from './shapeModel';
import { fitConfidenceWeightedShape } from './denseCueFit';

const FILE = path.resolve(__dirname, '../../research-data/ast-face/registered.f32');
const have = fs.existsSync(FILE);
const N = 468, N3 = N * 3;
const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / a.length;
function rng(seed: number): () => number { let x = seed >>> 0; return () => { x = (Math.imul(x ^ (x >>> 15), 1 | x) + 0x6d2b79f5) >>> 0; let t = x; t = Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function gaussian(u: () => number): number { return Math.sqrt(-2 * Math.log(Math.max(1e-9, u()))) * Math.cos(2 * Math.PI * u()); }

describe.skipIf(!have)('research: dense cue solver sanity ablation', () => {
  it('compares uniform and confidence-weighted noisy dense targets', () => {
    const b = fs.readFileSync(FILE), all = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
    const count = all.length / N3, rng01 = rng(20261218), rows: Record<string, number[]> = { uniform: [], confidenceWeighted: [], calibratedConfidence: [] };
    for (let held = 0; held < count; held++) {
      const truth = Float64Array.from(all.subarray(held * N3, (held + 1) * N3));
      const train = Array.from({ length: count }, (_, j) => j).filter((j) => j !== held).map((j) => Float64Array.from(all.subarray(j * N3, (j + 1) * N3)));
      const model = buildShapeModel(train, 30), target = Float64Array.from(truth), confidence = new Float64Array(N), calibrated = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        // x/y cues are tighter than relative-depth cues, as in a dense image predictor.
        const ex = 0.05 * gaussian(rng01), ey = 0.05 * gaussian(rng01), ez = 0.14 * gaussian(rng01);
        target[i * 3] += ex; target[i * 3 + 1] += ey; target[i * 3 + 2] += ez;
        confidence[i] = 0.35 + 0.65 * rng01();
        calibrated[i] = 1 / (1 + 5 * Math.hypot(ex, ey, ez));
      }
      const uniform = fitConfidenceWeightedShape(model, target, new Float64Array(N).fill(1), { depthWeight: 0.25, regularization: 1 });
      const weighted = fitConfidenceWeightedShape(model, target, confidence, { depthWeight: 0.25, regularization: 1 });
      const calibratedFit = fitConfidenceWeightedShape(model, target, calibrated, { depthWeight: 0.25, regularization: 1 });
      rows.uniform.push(similarityError(uniform, truth).mean * 10);
      rows.confidenceWeighted.push(similarityError(weighted, truth).mean * 10);
      rows.calibratedConfidence.push(similarityError(calibratedFit, truth).mean * 10);
    }
    const out = {
      dataset: 'AST-Face registered meshes with injected dense-cue noise',
      protocol: 'leave-one-subject-out; xy sigma 0.5 mm; depth sigma 1.4 mm; random confidence 0.35..1.0',
      rows: Object.fromEntries(Object.entries(rows).map(([method, values]) => [method, { subjects: values.length, meanVertexMm: mean(values) }])),
    };
    fs.mkdirSync(path.resolve(__dirname, '../../research-data/single-image'), { recursive: true });
    fs.writeFileSync(path.resolve(__dirname, '../../research-data/single-image/dense-cue-sanity.json'), JSON.stringify(out, null, 2));
    console.info(`[dense-cue-sanity] ${JSON.stringify(out)}`);
    expect(rows.uniform).toHaveLength(count);
    expect(rows.confidenceWeighted).toHaveLength(count);
  }, 900_000);
});
