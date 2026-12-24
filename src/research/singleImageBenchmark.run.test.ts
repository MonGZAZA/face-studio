/**
 * Single-image geometry benchmark on the AST-Face registered 468-point meshes.
 *
 * This is deliberately a subject-held-out experiment: one detector sample is
 * evaluated for every subject, while all five samples from the other subjects
 * are available to the PCA/ridge correction. It measures what the current
 * landmark lift can recover from one image and whether a learned shape prior
 * improves geometry without seeing the test identity.
 *
 * AST-Face here is a registered landmark mesh rather than a dense scan. The
 * results are therefore a landmark-geometry benchmark, not a claim about dense
 * surface reconstruction.
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { applySim, hornSimilarity } from '../reconstruct/align';
import { similarityError } from '../review/reconstructionSynth';
import { correctSingleImage, trainSingleImageCorrection } from './singleImageCorrection';
import { fitConfidenceWeightedShape } from './denseCueFit';

const DIR = path.resolve(__dirname, '../../research-data');
const TRUTH_FILE = path.join(DIR, 'ast-face/registered.f32');
const DET_FILE = path.join(DIR, 'detector_samples_0_98.f32');
const META_FILE = path.join(DIR, 'detector_meta_0_98.json');
const have = fs.existsSync(TRUTH_FILE) && fs.existsSync(DET_FILE) && fs.existsSync(META_FILE);
const N = 468, N3 = N * 3;
const FOLDS = 7;

const mean = (xs: number[]): number => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
const group = {
  nose: [...LM.noseDorsum, LM.subnasale, LM.alaRight, LM.alaLeft, LM.nostrilRight, LM.nostrilLeft],
  eyes: [...LM.eyeRight, ...LM.eyeLeft],
  lowerFace: [...LM.chinFront, LM.jawAngleRight, LM.jawAngleLeft, LM.jawRight, LM.jawLeft],
};

function readF32(file: string): Float32Array {
  const b = fs.readFileSync(file);
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
}

function alignDetector(det: ArrayLike<number>): Float64Array {
  const w = new Float64Array(N);
  for (const i of LM.rigid) if (i < N) w[i] = 1;
  const sim = hornSimilarity(det, CANONICAL_POSITIONS, w);
  const out = new Float64Array(N3);
  for (let i = 0; i < N; i++) out.set(applySim(sim, det, i), i * 3);
  return out;
}

function regionError(pred: ArrayLike<number>, truth: ArrayLike<number>, ids: number[], scale: number): number {
  return mean(ids.map((i) => Math.hypot(pred[i * 3] - truth[i * 3], pred[i * 3 + 1] - truth[i * 3 + 1], pred[i * 3 + 2] - truth[i * 3 + 2]) * scale * 10));
}

function vertexNormals(p: ArrayLike<number>): Float64Array {
  const n = new Float64Array(N3);
  for (let t = 0; t < CANONICAL_TRIANGLES.length; t += 3) {
    const a = CANONICAL_TRIANGLES[t], b = CANONICAL_TRIANGLES[t + 1], c = CANONICAL_TRIANGLES[t + 2];
    const ax = p[a * 3], ay = p[a * 3 + 1], az = p[a * 3 + 2];
    const bx = p[b * 3], by = p[b * 3 + 1], bz = p[b * 3 + 2];
    const cx = p[c * 3], cy = p[c * 3 + 1], cz = p[c * 3 + 2];
    const ux = bx - ax, uy = by - ay, uz = bz - az, vx = cx - ax, vy = cy - ay, vz = cz - az;
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const i of [a, b, c]) { n[i * 3] += nx; n[i * 3 + 1] += ny; n[i * 3 + 2] += nz; }
  }
  for (let i = 0; i < N; i++) { const l = Math.hypot(n[i * 3], n[i * 3 + 1], n[i * 3 + 2]) || 1; n[i * 3] /= l; n[i * 3 + 1] /= l; n[i * 3 + 2] /= l; }
  return n;
}

function surfaceMetrics(pred: ArrayLike<number>, truth: ArrayLike<number>): { chamferL1Mm: number; chamferL2Mm: number; normalSimilarity: number } {
  const weights = new Float64Array(N); weights.fill(1);
  const sim = hornSimilarity(pred, truth, weights);
  const aligned = new Float64Array(N3);
  for (let i = 0; i < N; i++) aligned.set(applySim(sim, pred, i), i * 3);
  const nearest = (p: ArrayLike<number>, q: ArrayLike<number>): number[] => {
    const out: number[] = [];
    for (let i = 0; i < N; i++) { let best = Infinity; for (let j = 0; j < N; j++) { const dx = p[i * 3] - q[j * 3], dy = p[i * 3 + 1] - q[j * 3 + 1], dz = p[i * 3 + 2] - q[j * 3 + 2]; best = Math.min(best, Math.hypot(dx, dy, dz)); } out.push(best); }
    return out;
  };
  const d = nearest(aligned, truth).concat(nearest(truth, aligned));
  const pn = vertexNormals(aligned), tn = vertexNormals(truth);
  const ns = mean(Array.from({ length: N }, (_, i) => pn[i * 3] * tn[i * 3] + pn[i * 3 + 1] * tn[i * 3 + 1] + pn[i * 3 + 2] * tn[i * 3 + 2]));
  return { chamferL1Mm: mean(d) * 10, chamferL2Mm: Math.sqrt(mean(d.map((x) => x * x))) * 10, normalSimilarity: ns };
}

function seeded(seed: number): () => number { let x = seed >>> 0; return () => { x = (Math.imul(x ^ (x >>> 15), 1 | x) + 0x6d2b79f5) >>> 0; return ((x ^ (x >>> 13)) >>> 0) / 4294967296; }; }

describe.skipIf(!have)('research: single-image AST-Face geometry benchmark', () => {
  it('evaluates landmark lift, population mean, and held-out learned shape correction', () => {
    const truthAll = readF32(TRUTH_FILE), detAll = readF32(DET_FILE);
    const meta: { face: number }[] = JSON.parse(fs.readFileSync(META_FILE, 'utf8'));
    const count = truthAll.length / N3;
    const samplesByFace = Array.from({ length: count }, () => [] as number[]);
    meta.forEach((m, s) => { if (m.face < count) samplesByFace[m.face].push(s); });
    const methods: Record<string, { vertex: number[]; nose: number[]; eyes: number[]; lowerFace: number[]; chamferL1: number[]; chamferL2: number[]; normal: number[] }> = {};
    const add = (name: string, pred: ArrayLike<number>, truth: ArrayLike<number>): void => {
      const a = methods[name] ??= { vertex: [], nose: [], eyes: [], lowerFace: [], chamferL1: [], chamferL2: [], normal: [] };
      const e = similarityError(pred, truth);
      a.vertex.push(e.mean * 10);
      a.nose.push(regionError(pred, truth, group.nose, e.scale));
      a.eyes.push(regionError(pred, truth, group.eyes, e.scale));
      a.lowerFace.push(regionError(pred, truth, group.lowerFace, e.scale));
      const s = surfaceMetrics(pred, truth);
      a.chamferL1.push(s.chamferL1Mm); a.chamferL2.push(s.chamferL2Mm); a.normal.push(s.normalSimilarity);
    };
    const subjectErrors: { baseline?: number; learned?: number }[] = Array.from({ length: count }, () => ({}));

    for (let fold = 0; fold < FOLDS; fold++) {
      const trainFaces = Array.from({ length: count }, (_, j) => j).filter((j) => j % FOLDS !== fold);
      const trainTruth = trainFaces.map((j) => Float64Array.from(truthAll.subarray(j * N3, (j + 1) * N3)));
      const trainX: Float64Array[] = [], trainY: Float64Array[] = [];
      for (const j of trainFaces) for (const s of samplesByFace[j]) {
        trainX.push(alignDetector(detAll.subarray(s * N3, (s + 1) * N3)));
        trainY.push(trainTruth[trainFaces.indexOf(j)]);
      }
      const correction = trainSingleImageCorrection(trainX, trainY, 30, 1);
      const model = correction.shape;
      const bootHeads = Array.from({ length: 5 }, (_, k) => {
        const u = seeded(1000 + fold * 17 + k), bx: Float64Array[] = [], by: Float64Array[] = [];
        for (let r = 0; r < trainX.length; r++) { const q = Math.floor(u() * trainX.length); bx.push(trainX[q]); by.push(trainY[q]); }
        return trainSingleImageCorrection(bx, by, 30, 1);
      });
      // Calibrate a per-vertex reliability profile from training-fold detector
      // residuals only. This is deliberately identity-held-out.
      const residual = new Float64Array(N);
      for (let r = 0; r < trainX.length; r++) for (let i = 0; i < N; i++) {
        const dx = trainX[r][i * 3] - trainY[r][i * 3], dy = trainX[r][i * 3 + 1] - trainY[r][i * 3 + 1], dz = trainX[r][i * 3 + 2] - trainY[r][i * 3 + 2];
        residual[i] += Math.hypot(dx, dy, dz) / trainX.length;
      }
      const confidence = new Float64Array(N);
      for (let i = 0; i < N; i++) confidence[i] = 1 / (1 + 4 * residual[i]);
      for (let j = 0; j < count; j++) {
        if (j % FOLDS !== fold || !samplesByFace[j].length) continue;
        const s = samplesByFace[j][0];
        const x = alignDetector(detAll.subarray(s * N3, (s + 1) * N3));
        const truth = truthAll.subarray(j * N3, (j + 1) * N3);
        const baselineErr = similarityError(x, truth).mean * 10;
        add('landmark lift', x, truth); subjectErrors[j].baseline = baselineErr;
        add('population mean', model.mean, truth);
        const k = model.comps.length, a = new Float64Array(k);
        for (let c = 0; c < k; c++) for (let d = 0; d < N3; d++) a[c] += model.comps[c][d] * (x[d] - model.mean[d]);
        const projected = Float64Array.from(model.mean);
        for (let c = 0; c < k; c++) for (let d = 0; d < N3; d++) projected[d] += a[c] * model.comps[c][d];
        add('PCA projection only', projected, truth);
        add('calibrated dense-cue fit', fitConfidenceWeightedShape(model, x, confidence, { depthWeight: 0.25, regularization: 1 }), truth);
        const pred = correctSingleImage(correction, x);
        const ensemble = new Float64Array(N3);
        for (const head of bootHeads) { const q = correctSingleImage(head, x); for (let d = 0; d < N3; d++) ensemble[d] += q[d] / bootHeads.length; }
        add('bootstrap ensemble correction', ensemble, truth);
        const learnedErr = similarityError(pred, truth).mean * 10;
        add('learned shape correction', pred, truth); subjectErrors[j].learned = learnedErr;
      }
    }

    const paired = subjectErrors.filter((x): x is { baseline: number; learned: number } => x.baseline !== undefined && x.learned !== undefined);
    const rng = (() => { let x = 0x9e3779b9; return () => { x = Math.imul(x ^ (x >>> 16), 0x21f0aaad); x = Math.imul(x ^ (x >>> 13), 0x735a2d97); return ((x ^ (x >>> 16)) >>> 0) / 4294967296; }; })();
    const boot: number[] = [];
    for (let b = 0; b < 2000; b++) { let s = 0; for (let i = 0; i < paired.length; i++) { const q = paired[Math.floor(rng() * paired.length)]; s += q.baseline - q.learned; } boot.push(s / paired.length); }
    boot.sort((a, b) => a - b);
    const delta = mean(paired.map((x) => x.baseline - x.learned));
    const quantile = (xs: number[], q: number): number => { const a = [...xs].sort((x, y) => x - y); return a[Math.min(a.length - 1, Math.max(0, Math.floor(q * (a.length - 1))))]; };
    const subjectSummary = {
      baselineMedianMm: quantile(paired.map((x) => x.baseline), 0.5), baselineP90Mm: quantile(paired.map((x) => x.baseline), 0.9),
      learnedMedianMm: quantile(paired.map((x) => x.learned), 0.5), learnedP90Mm: quantile(paired.map((x) => x.learned), 0.9),
      worstLearned: paired.map((x, i) => ({ subject: i, errorMm: x.learned, baselineMm: x.baseline })).sort((a, b) => b.errorMm - a.errorMm).slice(0, 10),
    };
    const rows = Object.entries(methods).map(([name, a]) => ({
      method: name, subjects: a.vertex.length,
      vertexMeanMm: mean(a.vertex), noseMm: mean(a.nose), eyesMm: mean(a.eyes), lowerFaceMm: mean(a.lowerFace),
      chamferL1Mm: mean(a.chamferL1), chamferL2Mm: mean(a.chamferL2), normalSimilarity: mean(a.normal),
    }));
    const out = { dataset: 'AST-Face registered 468-point meshes', protocol: 'one detector image per held-out subject; 7 folds by subject; all five images from training subjects', rows, subjectSummary, pairedVertexGainMm: delta, pairedVertexGainPct: 100 * delta / mean(paired.map((x) => x.baseline)), bootstrap95VertexGainMm: [boot[50], boot[1949]], bootstrapSamples: 2000 };
    fs.mkdirSync(path.join(DIR, 'single-image'), { recursive: true });
    fs.writeFileSync(path.join(DIR, 'single-image', 'benchmark.json'), JSON.stringify(out, null, 2));
    console.info(`[single-image] ${JSON.stringify(out)}`);
    expect(rows).toHaveLength(6);
  }, 900_000);
});
