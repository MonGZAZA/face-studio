/**
 * Ratio-level evaluation of the single-image correction.
 *
 * This uses the same subject-held-out folds as singleImageBenchmark, but scores
 * anatomical proportions rather than only vertex distances.  All five detector
 * samples are evaluated for each held-out identity so a result cannot depend on
 * one favourable frame.  Ratios are computed after the same similarity alignment
 * used by the geometry benchmark; the correction never sees the held-out truth.
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { LM } from '../core/landmarks';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { applySim, hornSimilarity } from '../reconstruct/align';
import { correctSingleImage, trainSingleImageCorrection } from './singleImageCorrection';

const DIR = path.resolve(__dirname, '../../research-data');
const TRUTH_FILE = path.join(DIR, 'ast-face/registered.f32');
const DET_FILE = path.join(DIR, 'detector_samples_0_98.f32');
const META_FILE = path.join(DIR, 'detector_meta_0_98.json');
const have = fs.existsSync(TRUTH_FILE) && fs.existsSync(DET_FILE) && fs.existsSync(META_FILE);
const N = 468, N3 = N * 3, FOLDS = 7;

type RatioKey = 'noseIcd' | 'mouthNose' | 'eyeIcd' | 'thirds' | 'lowerSplit' | 'goode' | 'noseProjection';
type Ratios = Record<RatioKey, number>;
const keys: RatioKey[] = ['noseIcd', 'mouthNose', 'eyeIcd', 'thirds', 'lowerSplit', 'goode', 'noseProjection'];
function emptyRatios(): Record<RatioKey, number[]> {
  return { noseIcd: [], mouthNose: [], eyeIcd: [], thirds: [], lowerSplit: [], goode: [], noseProjection: [] };
}

function readF32(file: string): Float32Array {
  const b = fs.readFileSync(file);
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
}
const v = (p: ArrayLike<number>, i: number): [number, number, number] => [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]];
const d = (p: ArrayLike<number>, a: number, b: number): number => {
  const A = v(p, a), B = v(p, b);
  return Math.hypot(A[0] - B[0], A[1] - B[1], A[2] - B[2]);
};
const mean = (xs: number[]): number => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);

function alignDetector(det: ArrayLike<number>): Float64Array {
  const w = new Float64Array(N);
  for (const i of LM.rigid) if (i < N) w[i] = 1;
  const sim = hornSimilarity(det, CANONICAL_POSITIONS, w);
  const out = new Float64Array(N3);
  for (let i = 0; i < N; i++) out.set(applySim(sim, det, i), i * 3);
  return out;
}

function alignPair(pred: ArrayLike<number>, truth: ArrayLike<number>): Float64Array {
  const w = new Float64Array(N); w.fill(1);
  const sim = hornSimilarity(pred, truth, w);
  const out = new Float64Array(N3);
  for (let i = 0; i < N; i++) out.set(applySim(sim, pred, i), i * 3);
  return out;
}

function ratios(p: ArrayLike<number>): Ratios {
  const y = (i: number) => p[i * 3 + 1];
  const z = (i: number) => p[i * 3 + 2];
  const icd = d(p, LM.eyeInnerLeft, LM.eyeInnerRight) || 1e-9;
  const alar = d(p, LM.alaLeft, LM.alaRight) || 1e-9;
  const mouth = d(p, LM.mouthCornerLeft, LM.mouthCornerRight) || 1e-9;
  const eyeW = (d(p, LM.eyeInnerLeft, LM.eyeOuterLeft) + d(p, LM.eyeInnerRight, LM.eyeOuterRight)) / 2;
  const middle = y(LM.glabella) - y(LM.subnasale);
  const lower = y(LM.subnasale) - y(LM.chin);
  const stomion = (y(LM.upperLipInner) + y(LM.lowerLipInner)) / 2;
  const upperLower = (y(LM.subnasale) - stomion) / ((stomion - y(LM.chin)) || 1e-9);
  const prn = v(p, LM.noseTipLower), nas = v(p, LM.noseBridgeTop);
  const acL = v(p, LM.alaLeft), acR = v(p, LM.alaRight);
  const acY = (acL[1] + acR[1]) / 2, acZ = (acL[2] + acR[2]) / 2;
  const noseLen = Math.hypot(prn[1] - nas[1], prn[2] - nas[2]) || 1e-9;
  const goode = Math.hypot(prn[1] - acY, prn[2] - acZ) / noseLen;
  const alarZ = (z(LM.alaLeft) + z(LM.alaRight)) / 2;
  return {
    noseIcd: alar / icd,
    mouthNose: mouth / alar,
    eyeIcd: eyeW / icd,
    thirds: middle / (lower || 1e-9),
    lowerSplit: upperLower,
    goode,
    noseProjection: (z(LM.noseTipLower) - alarZ) / (icd || 1e-9),
  };
}

describe.skipIf(!have)('research: single-image anatomical ratio benchmark', () => {
  it('compares landmark lift with learned correction on all five samples', () => {
    const truthAll = readF32(TRUTH_FILE), detAll = readF32(DET_FILE);
    const meta: { face: number }[] = JSON.parse(fs.readFileSync(META_FILE, 'utf8'));
    const count = truthAll.length / N3;
    const samplesByFace = Array.from({ length: count }, () => [] as number[]);
    meta.forEach((m, s) => { if (m.face < count) samplesByFace[m.face].push(s); });
    const absErrors: Record<'baseline' | 'learned', Record<RatioKey, number[]>> = { baseline: emptyRatios(), learned: emptyRatios() };
    const truthValues: Record<RatioKey, number[]> = emptyRatios();
    const foldRows: { fold: number; samples: number; baselineMeanPct: number; learnedMeanPct: number }[] = [];

    for (let fold = 0; fold < FOLDS; fold++) {
      const trainFaces = Array.from({ length: count }, (_, j) => j).filter((j) => j % FOLDS !== fold);
      const trainX: Float64Array[] = [], trainY: Float64Array[] = [];
      for (const j of trainFaces) {
        const truth = Float64Array.from(truthAll.subarray(j * N3, (j + 1) * N3));
        for (const s of samplesByFace[j]) { trainX.push(alignDetector(detAll.subarray(s * N3, (s + 1) * N3))); trainY.push(truth); }
      }
      const correction = trainSingleImageCorrection(trainX, trainY, 30, 1);
      let n = 0, b = 0, l = 0;
      for (let j = 0; j < count; j++) {
        if (j % FOLDS !== fold) continue;
        const truth = truthAll.subarray(j * N3, (j + 1) * N3);
        for (const s of samplesByFace[j]) {
          const x = alignDetector(detAll.subarray(s * N3, (s + 1) * N3));
          const truthR = ratios(truth);
          const baseR = ratios(alignPair(x, truth));
          const learnedR = ratios(alignPair(correctSingleImage(correction, x), truth));
          for (const k of keys) {
            const denom = Math.max(Math.abs(truthR[k]), 1e-6);
            absErrors.baseline[k].push(100 * Math.abs(baseR[k] - truthR[k]) / denom);
            absErrors.learned[k].push(100 * Math.abs(learnedR[k] - truthR[k]) / denom);
            truthValues[k].push(truthR[k]);
            b += Math.abs(baseR[k] - truthR[k]) / denom; l += Math.abs(learnedR[k] - truthR[k]) / denom;
          }
          n++;
        }
      }
      foldRows.push({ fold, samples: n, baselineMeanPct: 100 * b / (n * keys.length), learnedMeanPct: 100 * l / (n * keys.length) });
    }
    const rows = keys.map((k) => ({
      ratio: k,
      samples: absErrors.baseline[k].length,
      baselineMeanAbsolutePercent: mean(absErrors.baseline[k]),
      learnedMeanAbsolutePercent: mean(absErrors.learned[k]),
      absoluteImprovementPercent: mean(absErrors.baseline[k]) - mean(absErrors.learned[k]),
      relativeErrorReductionPercent: 100 * (mean(absErrors.baseline[k]) - mean(absErrors.learned[k])) / Math.max(mean(absErrors.baseline[k]), 1e-9),
      truthMean: mean(truthValues[k]),
    }));
    const overallBaseline = mean(keys.flatMap((k) => absErrors.baseline[k]));
    const overallLearned = mean(keys.flatMap((k) => absErrors.learned[k]));
    const out = { dataset: 'AST-Face registered 468-point meshes', protocol: '7 subject folds; all five detector samples per held-out subject; similarity alignment before ratio scoring', rows, overall: { baselineMeanAbsolutePercent: overallBaseline, learnedMeanAbsolutePercent: overallLearned, relativeErrorReductionPercent: 100 * (overallBaseline - overallLearned) / overallBaseline }, foldRows };
    fs.mkdirSync(path.join(DIR, 'single-image'), { recursive: true });
    fs.writeFileSync(path.join(DIR, 'single-image', 'ratio-benchmark.json'), JSON.stringify(out, null, 2));
    console.info(`[single-image-ratio] ${JSON.stringify(out)}`);
    expect(rows).toHaveLength(keys.length);
  }, 900_000);
});
