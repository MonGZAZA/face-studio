/**
 * RESEARCH RUNNER. Score the actual five-view Face Studio fusion output on the
 * same frozen AST-Face detector replay used by the official dense-model ratio
 * comparison. Compare raw fusion with a subject-held-out, scan-supervised
 * whole-shape correction. The reference is the registered 468-point mesh, so
 * this is a correspondence-based mesh benchmark, not a dense scanner claim.
 *
 * Run explicitly with:
 *   $env:FACE_STUDIO_MESH_BENCHMARK='1'; npm test -- src/research/fiveViewMeshBenchmark.run.test.ts --reporter=verbose
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { LM } from '../core/landmarks';
import { applySim, hornSimilarity } from '../reconstruct/align';
import { solveLinear } from '../reconstruct/math';
import type { Mat3, Vec3 } from '../reconstruct/math';
import { fuseShape, type ViewObservation } from '../reconstruct/fusion';
import { correctSingleImage, trainSingleImageCorrection } from './singleImageCorrection';
import { correctAlarWidth, trainAlarWidthCorrection } from './alarWidthCorrection';
import { correctNasalPatch, trainNasalPatchCorrection } from './nasalPatchCorrection';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';

const DATA = path.resolve(__dirname, '../../research-data');
const REPLAY = path.join(DATA, 'ast-face-five-photo-ratio-replay.json');
const TRUTH = path.join(DATA, 'ast-face/registered.f32');
const N = 468;
const N3 = N * 3;
const IMAGE_SIZE = 640;
const DISTANCE_CM = 35;
const ALIGNMENT = [LM.eyeOuterRight, LM.eyeInnerRight, LM.eyeOuterLeft, LM.eyeInnerLeft,
  LM.subnasale, LM.mouthCornerRight, LM.mouthCornerLeft];
const NOSE = [...LM.noseDorsum, LM.subnasale, LM.alaRight, LM.alaLeft, LM.nostrilRight, LM.nostrilLeft];
const EYES = [...LM.eyeRight, ...LM.eyeLeft];
const LOWER = [...LM.chinFront, LM.jawAngleRight, LM.jawAngleLeft, LM.jawRight, LM.jawLeft];
const NASAL_ALPHA = [0, 0.25, 0.5, 0.75, 1] as const;
const NASAL_SIGMA_CM = [0.25, 0.45, 0.65, 0.9] as const;
function makeNasalWeights(sigma: number): Float64Array {
  const out = new Float64Array(N);
  const anchors = NOSE.map(index => [CANONICAL_POSITIONS[index * 3], CANONICAL_POSITIONS[index * 3 + 1], CANONICAL_POSITIONS[index * 3 + 2]]);
  for (let i = 0; i < N; i++) {
    let d2 = Infinity;
    for (const a of anchors) d2 = Math.min(d2, (CANONICAL_POSITIONS[i * 3] - a[0]) ** 2 + (CANONICAL_POSITIONS[i * 3 + 1] - a[1]) ** 2 + (CANONICAL_POSITIONS[i * 3 + 2] - a[2]) ** 2);
    out[i] = Math.exp(-d2 / (2 * sigma ** 2));
  }
  return out;
}
const nasalWeights = makeNasalWeights(0.45);

interface ReplayRow { subject: number; sha256: string[]; landmarks?: number[][]; missing?: number[] }
interface Replay { manifestSha256: string; rows: ReplayRow[] }

function mean(values: number[]): number { return values.reduce((sum, value) => sum + value, 0) / values.length; }
function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}
function distance(a: ArrayLike<number>, b: ArrayLike<number>, i: number, j: number): number {
  return Math.hypot(a[i * 3] - b[j * 3], a[i * 3 + 1] - b[j * 3 + 1], a[i * 3 + 2] - b[j * 3 + 2]);
}
function alarRatio(points: ArrayLike<number>): number {
  return distance(points, points, LM.alaRight, LM.alaLeft) / distance(points, points, LM.eyeInnerRight, LM.eyeInnerLeft);
}
type RatioStackRow = { shape: number; uv: number; truth: number };
function fitLogRatioStacker(rows: RatioStackRow[]): Float64Array | null {
  const gram = new Float64Array(9), rhs = new Float64Array(3);
  for (const row of rows) {
    const x = [1, Math.log(row.shape), Math.log(row.uv)], y = Math.log(row.truth);
    for (let i = 0; i < 3; i++) {
      rhs[i] += x[i] * y;
      for (let j = 0; j < 3; j++) gram[i * 3 + j] += x[i] * x[j];
    }
  }
  return solveLinear(gram, rhs, 3);
}
function predictLogRatioStacker(beta: ArrayLike<number>, shape: number, uv: number): number {
  return Math.exp(beta[0] + beta[1] * Math.log(shape) + beta[2] * Math.log(uv));
}

/** One global seven-point rigid transform; rotation and translation only. */
function rigidAlignSeven(prediction: ArrayLike<number>, reference: ArrayLike<number>): Float64Array {
  const weights = new Float64Array(N);
  for (const index of ALIGNMENT) weights[index] = 1;
  const fit = hornSimilarity(prediction, reference, weights);
  const cp: Vec3 = [0, 0, 0], cr: Vec3 = [0, 0, 0];
  for (const index of ALIGNMENT) for (let axis = 0; axis < 3; axis++) {
    cp[axis] += prediction[index * 3 + axis] / ALIGNMENT.length;
    cr[axis] += reference[index * 3 + axis] / ALIGNMENT.length;
  }
  const R: Mat3 = fit.R;
  const t: Vec3 = [
    cr[0] - (R[0] * cp[0] + R[1] * cp[1] + R[2] * cp[2]),
    cr[1] - (R[3] * cp[0] + R[4] * cp[1] + R[5] * cp[2]),
    cr[2] - (R[6] * cp[0] + R[7] * cp[1] + R[8] * cp[2]),
  ];
  const out = new Float64Array(N3);
  const rigid = { s: 1, R, t };
  for (let i = 0; i < N; i++) out.set(applySim(rigid, prediction, i), i * 3);
  return out;
}

function regionErrorMm(prediction: ArrayLike<number>, reference: ArrayLike<number>, indices: number[]): number {
  return mean(indices.map(index => distance(prediction, reference, index, index) * 10));
}

/** Smoothly retain raw fusion around the nasal landmarks while keeping the global correction elsewhere. */
function smoothNasalBlend(raw: ArrayLike<number>, corrected: ArrayLike<number>, alpha: number, weights = nasalWeights): Float64Array {
  const out = Float64Array.from(corrected);
  for (let i = 0; i < N; i++) {
    const rawWeight = (1 - alpha) * weights[i];
    for (let axis = 0; axis < 3; axis++) {
      const d = i * 3 + axis;
      out[d] += rawWeight * (raw[d] - corrected[d]);
    }
  }
  return out;
}

/** Apply a ratio target as a smooth, local alar-width deformation of the mesh. */
function adjustAlarWidthToRatio(points: ArrayLike<number>, targetRatio: number, sigmaCm = 0.15): Float64Array {
  const out = Float64Array.from(points);
  const right = LM.alaRight * 3, left = LM.alaLeft * 3;
  const eyeRight = LM.eyeInnerRight * 3, eyeLeft = LM.eyeInnerLeft * 3;
  const currentWidth = Math.hypot(out[left] - out[right], out[left + 1] - out[right + 1], out[left + 2] - out[right + 2]);
  const eyeWidth = Math.hypot(out[eyeLeft] - out[eyeRight], out[eyeLeft + 1] - out[eyeRight + 1], out[eyeLeft + 2] - out[eyeRight + 2]);
  if (!(targetRatio > 0) || !(currentWidth > 0) || !(eyeWidth > 0) || !(sigmaCm > 0)) return out;
  const targetWidth = targetRatio * eyeWidth;
  const axis = [(out[left] - out[right]) / currentWidth, (out[left + 1] - out[right + 1]) / currentWidth,
    (out[left + 2] - out[right + 2]) / currentWidth];
  const halfDelta = (targetWidth - currentWidth) / 2;
  const rightDelta = axis.map(value => -value * halfDelta);
  const leftDelta = axis.map(value => value * halfDelta);
  const sigma2 = 2 * sigmaCm * sigmaCm;
  for (let i = 0; i < N; i++) {
    const offset = i * 3;
    const dr2 = (out[offset] - out[right]) ** 2 + (out[offset + 1] - out[right + 1]) ** 2 + (out[offset + 2] - out[right + 2]) ** 2;
    const dl2 = (out[offset] - out[left]) ** 2 + (out[offset + 1] - out[left + 1]) ** 2 + (out[offset + 2] - out[left + 2]) ** 2;
    const wr = Math.exp(-dr2 / sigma2), wl = Math.exp(-dl2 / sigma2);
    for (let axisIndex = 0; axisIndex < 3; axisIndex++) out[offset + axisIndex] += wr * rightDelta[axisIndex] + wl * leftDelta[axisIndex];
  }
  const center = [(points[right] + points[left]) / 2, (points[right + 1] + points[left + 1]) / 2,
    (points[right + 2] + points[left + 2]) / 2];
  for (let axisIndex = 0; axisIndex < 3; axisIndex++) {
    out[right + axisIndex] = center[axisIndex] - axis[axisIndex] * targetWidth / 2;
    out[left + axisIndex] = center[axisIndex] + axis[axisIndex] * targetWidth / 2;
  }
  return out;
}

function score(prediction: ArrayLike<number>, reference: ArrayLike<number>) {
  const aligned = rigidAlignSeven(prediction, reference);
  const vertexMm = mean(Array.from({ length: N }, (_, index) => distance(aligned, reference, index, index) * 10));
  const alarMm = distance(aligned, aligned, LM.alaRight, LM.alaLeft) * 10;
  const icdMm = distance(aligned, aligned, LM.eyeInnerRight, LM.eyeInnerLeft) * 10;
  const refAlarMm = distance(reference, reference, LM.alaRight, LM.alaLeft) * 10;
  const refIcdMm = distance(reference, reference, LM.eyeInnerRight, LM.eyeInnerLeft) * 10;
  const noseLengthMm = distance(aligned, aligned, LM.noseBridgeTop, LM.noseTipLower) * 10;
  const refNoseLengthMm = distance(reference, reference, LM.noseBridgeTop, LM.noseTipLower) * 10;
  const noseHeightMm = distance(aligned, aligned, LM.noseBridgeTop, LM.subnasale) * 10;
  const refNoseHeightMm = distance(reference, reference, LM.noseBridgeTop, LM.subnasale) * 10;
  return {
    vertexMm,
    noseRegionMm: regionErrorMm(aligned, reference, NOSE),
    eyeRegionMm: regionErrorMm(aligned, reference, EYES),
    lowerFaceRegionMm: regionErrorMm(aligned, reference, LOWER),
    alarWidthMm: alarMm,
    alarWidthAbsErrorMm: Math.abs(alarMm - refAlarMm),
    innerEyeDistanceMm: icdMm,
    innerEyeDistanceAbsErrorMm: Math.abs(icdMm - refIcdMm),
    noseLengthMm,
    noseLengthAbsErrorMm: Math.abs(noseLengthMm - refNoseLengthMm),
    noseHeightMm,
    noseHeightAbsErrorMm: Math.abs(noseHeightMm - refNoseHeightMm),
    ratio: alarMm / icdMm,
    referenceRatio: refAlarMm / refIcdMm,
    ratioAbsRelativeErrorPercent: Math.abs((alarMm / icdMm) / (refAlarMm / refIcdMm) - 1) * 100,
  };
}

function summarize(rows: Record<string, number>[]) {
  const keys = Object.keys(rows[0]);
  return Object.fromEntries(keys.map(key => [key, mean(rows.map(row => row[key]))]));
}

function pairedBootstrapDelta(baseline: Record<string, number>[], candidate: Record<string, number>[], key: string) {
  const delta = baseline.map((row, index) => candidate[index][key] - row[key]);
  let state = 20261222;
  const random = () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 4294967296; };
  const draws = new Float64Array(20_000);
  for (let draw = 0; draw < draws.length; draw++) {
    let sum = 0;
    for (let i = 0; i < delta.length; i++) sum += delta[Math.floor(random() * delta.length)];
    draws[draw] = sum / delta.length;
  }
  draws.sort();
  return { meanDelta: mean(delta), ci95: [draws[Math.floor(draws.length * 0.025)], draws[Math.floor(draws.length * 0.975)]] };
}

function pairedRatioComparison(prediction: number[], baseline: number[], truth: number[]) {
  const candidateErrors = prediction.map((value, i) => Math.abs(value / truth[i] - 1) * 100);
  const baselineErrors = baseline.map((value, i) => Math.abs(value / truth[i] - 1) * 100);
  const delta = candidateErrors.map((value, i) => value - baselineErrors[i]);
  let state = 20261223;
  const random = () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 4294967296; };
  const draws = new Float64Array(20_000);
  for (let draw = 0; draw < draws.length; draw++) {
    let sum = 0;
    for (let i = 0; i < delta.length; i++) sum += delta[Math.floor(random() * delta.length)];
    draws[draw] = sum / delta.length;
  }
  draws.sort();
  return {
    candidateMapePercent: mean(candidateErrors),
    baselineMapePercent: mean(baselineErrors),
    candidateMinusBaselinePp: mean(delta),
    pairedSubjectBootstrapCi95Pp: [draws[Math.floor(draws.length * 0.025)], draws[Math.floor(draws.length * 0.975)]],
  };
}

const enabled = process.env.FACE_STUDIO_MESH_BENCHMARK === '1' && fs.existsSync(REPLAY) && fs.existsSync(TRUTH);

describe.runIf(enabled)('research: exact-frame five-view mesh benchmark', () => {
  it('compares current fusion and a subject-held-out shape correction', () => {
    const replay = JSON.parse(fs.readFileSync(REPLAY, 'utf8')) as Replay;
    const bytes = fs.readFileSync(TRUTH);
    const allTruth = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / Float32Array.BYTES_PER_ELEMENT);
    const subjectCount = allTruth.length / N3;
    const denseRatioResult = JSON.parse(fs.readFileSync(path.join(DATA, 'dense-benchmark/all/results.json'), 'utf8')) as {
      uvfacefusion: { subjects: number[]; predictions: number[] };
    };
    const uvRatioMap = new Map(denseRatioResult.uvfacefusion.subjects.map((subject, index) => [subject, denseRatioResult.uvfacefusion.predictions[index]]));
    if (!Number.isInteger(subjectCount)) throw new Error('registered AST-Face array has invalid length');
    const usable = replay.rows.filter(row => {
      const landmarks = row.landmarks;
      return landmarks?.length === 5 && landmarks.every(view => view.length === N3);
    });
    if (new Set(replay.rows.map(row => row.subject)).size !== replay.rows.length || usable.length < 90) {
      throw new Error('exact-frame replay must have unique subject IDs and a substantial five-view intersection');
    }
    const inputs = new Map<number, Float64Array>();
    for (const row of usable) {
      if (row.subject < 0 || row.subject >= subjectCount || row.sha256.length !== 5) throw new Error(`invalid replay metadata for ${row.subject}`);
      const landmarks = row.landmarks!;
      const observations: ViewObservation[] = landmarks.map((values, index) => ({
        landmarks: Float32Array.from(values), width: IMAGE_SIZE, height: IMAGE_SIZE,
        distanceCm: DISTANCE_CM, weight: index === 0 ? 1.5 : 1,
      }));
      inputs.set(row.subject, Float64Array.from(fuseShape(observations).positions));
    }

    const baseline: Record<string, number>[] = [];
    const corrected: Record<string, number>[] = [];
    const alarCorrected: Record<string, number>[] = [];
    const smoothCorrected: Record<string, number>[] = [];
    const jointNasalCorrected: Record<string, number>[] = [];
    const learnedNasalCorrected: Record<string, number>[] = [];
    const ratioMeshCorrected: Record<string, number>[] = [];
    const stackedRatioMeshCorrected: Record<string, number>[] = [];
    const meshPredictions: { subject: number; currentFiveViewFusion: number[]; heldOutShapeCorrection: number[]; ratioCalibratedMeshCorrection: number[]; stackedRatioMeshCorrection: number[] }[] = [];
    const subjectErrors: { subject: number; selectedRank: number; selectedLambda: number; selectedRatioRank: number; selectedRatioLambda: number; selectedAlarLambda: number; selectedNasalAlpha: number; selectedJointNasalAlpha: number; selectedJointNasalSigmaCm: number; selectedPatchLambda: number; selectedPatchStrength: number; selectedPatchSigmaCm: number; selectedMeshRatioBlend: number; uvRatioMultiplier: number; shapeCorrectionRmsMm: number; shapeCorrectionGateThresholdMm: number; shapeCorrectionGateAccepted: boolean; baseline: ReturnType<typeof score>; corrected: ReturnType<typeof score>; displacementGated: ReturnType<typeof score>; ratioOptimized: ReturnType<typeof score>; measurementAware: ReturnType<typeof score>; smoothNasal: ReturnType<typeof score>; jointNasal: ReturnType<typeof score>; learnedNasal: ReturnType<typeof score>; ratioCalibratedMesh: ReturnType<typeof score>; stackedRatioMesh: ReturnType<typeof score> }[] = [];
    const folds = 7;
    for (let fold = 0; fold < folds; fold++) {
      const trainIds = usable.map(row => row.subject).filter(subject => subject % folds !== fold);
      const testIds = usable.map(row => row.subject).filter(subject => subject % folds === fold);
      if (!testIds.length) continue;
      const candidates = [
        { rank: 10, lambda: 0.1 }, { rank: 10, lambda: 1 }, { rank: 10, lambda: 10 },
        { rank: 20, lambda: 0.1 }, { rank: 20, lambda: 1 }, { rank: 20, lambda: 10 },
        { rank: 30, lambda: 0.1 }, { rank: 30, lambda: 1 }, { rank: 30, lambda: 10 },
      ];
      const innerScore = new Map(candidates.map(candidate => [`${candidate.rank}/${candidate.lambda}`, [] as number[]]));
      const innerRatioScore = new Map(candidates.map(candidate => [`${candidate.rank}/${candidate.lambda}`, [] as number[]]));
      for (let innerFold = 0; innerFold < 5; innerFold++) {
        const innerTrain = trainIds.filter(subject => subject % 5 !== innerFold);
        const innerValidation = trainIds.filter(subject => subject % 5 === innerFold);
        if (!innerValidation.length) continue;
        const trainObserved = innerTrain.map(subject => inputs.get(subject)!);
        const trainTruth = innerTrain.map(subject => Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3)));
        for (const candidate of candidates) {
          const model = trainSingleImageCorrection(trainObserved, trainTruth, candidate.rank, candidate.lambda);
          const errors = innerValidation.map(subject => {
            const reference = Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3));
            const result = score(correctSingleImage(model, inputs.get(subject)!), reference);
            innerRatioScore.get(`${candidate.rank}/${candidate.lambda}`)!.push(result.ratioAbsRelativeErrorPercent);
            return result.vertexMm;
          });
          innerScore.get(`${candidate.rank}/${candidate.lambda}`)!.push(...errors);
        }
      }
      const selected = candidates.reduce((best, candidate) => {
        const key = `${candidate.rank}/${candidate.lambda}`;
        const bestKey = `${best.rank}/${best.lambda}`;
        return mean(innerScore.get(key)!) < mean(innerScore.get(bestKey)!) ? candidate : best;
      });
      const selectedRatio = candidates.reduce((best, candidate) => {
        const key = `${candidate.rank}/${candidate.lambda}`;
        const bestKey = `${best.rank}/${best.lambda}`;
        return mean(innerRatioScore.get(key)!) < mean(innerRatioScore.get(bestKey)!) ? candidate : best;
      });
      const nasalValidation = new Map(NASAL_ALPHA.map(alpha => [alpha, [] as number[]]));
      for (let innerFold = 0; innerFold < 5; innerFold++) {
        const innerTrain = trainIds.filter(subject => subject % 5 !== innerFold);
        const innerValidation = trainIds.filter(subject => subject % 5 === innerFold);
        if (!innerValidation.length) continue;
        const innerModel = trainSingleImageCorrection(
          innerTrain.map(subject => inputs.get(subject)!),
          innerTrain.map(subject => Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3))),
          selected.rank, selected.lambda,
        );
        for (const subject of innerValidation) {
          const raw = inputs.get(subject)!;
          const prediction = correctSingleImage(innerModel, raw);
          const reference = Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3));
          for (const alpha of NASAL_ALPHA) {
            const metrics = score(smoothNasalBlend(raw, prediction, alpha), reference);
            nasalValidation.get(alpha)!.push(metrics.noseRegionMm + metrics.alarWidthAbsErrorMm);
          }
        }
      }
      const selectedNasalAlpha = NASAL_ALPHA.reduce((best, alpha) =>
        mean(nasalValidation.get(alpha)!) < mean(nasalValidation.get(best)!) ? alpha : best);
      const jointNasalCandidates = NASAL_SIGMA_CM.flatMap(sigma => NASAL_ALPHA.map(alpha => ({ sigma, alpha })));
      const jointNasalValidation = new Map(jointNasalCandidates.map(candidate => [`${candidate.sigma}/${candidate.alpha}`, [] as number[]]));
      for (let innerFold = 0; innerFold < 5; innerFold++) {
        const innerTrain = trainIds.filter(subject => subject % 5 !== innerFold);
        const innerValidation = trainIds.filter(subject => subject % 5 === innerFold);
        if (!innerValidation.length) continue;
        const innerModel = trainSingleImageCorrection(
          innerTrain.map(subject => inputs.get(subject)!),
          innerTrain.map(subject => Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3))),
          selected.rank, selected.lambda,
        );
        for (const subject of innerValidation) {
          const raw = inputs.get(subject)!;
          const prediction = correctSingleImage(innerModel, raw);
          const reference = Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3));
          for (const candidate of jointNasalCandidates) {
            const blended = score(smoothNasalBlend(raw, prediction, candidate.alpha, makeNasalWeights(candidate.sigma)), reference);
            // Equal-weight component objective, with every term reported in mm.
            const objective = blended.noseRegionMm + blended.alarWidthAbsErrorMm +
              blended.noseLengthAbsErrorMm + blended.noseHeightAbsErrorMm;
            jointNasalValidation.get(`${candidate.sigma}/${candidate.alpha}`)!.push(objective);
          }
        }
      }
      const selectedJointNasal = jointNasalCandidates.reduce((best, candidate) =>
        mean(jointNasalValidation.get(`${candidate.sigma}/${candidate.alpha}`)!) <
        mean(jointNasalValidation.get(`${best.sigma}/${best.alpha}`)!) ? candidate : best);
      const patchLambdas = [0.1, 1, 10, 100];
      const patchStrengths = [0, 0.25, 0.5, 0.75, 1];
      const patchSigmas = [0.15, 0.20, 0.30, 0.45, 0.65, 0.90];
      const patchCandidates = patchLambdas.flatMap(lambda => patchSigmas.flatMap(sigma => patchStrengths.map(strength => ({ lambda, sigma, strength }))));
      const patchValidation = new Map(patchCandidates.map(candidate => [`${candidate.lambda}/${candidate.sigma}/${candidate.strength}`, [] as number[]]));
      for (let innerFold = 0; innerFold < 5; innerFold++) {
        const innerTrain = trainIds.filter(subject => subject % 5 !== innerFold);
        const innerValidation = trainIds.filter(subject => subject % 5 === innerFold);
        if (!innerValidation.length) continue;
        const innerObserved = innerTrain.map(subject => inputs.get(subject)!);
        const innerTruth = innerTrain.map(subject => Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3)));
        const innerGlobal = trainSingleImageCorrection(innerObserved, innerTruth, selected.rank, selected.lambda);
        const localModels = new Map(patchLambdas.flatMap(lambda => patchSigmas.map(sigma => [`${lambda}/${sigma}`,
          trainNasalPatchCorrection(innerObserved, innerTruth, selected.rank, lambda, sigma)] as const)));
        for (const subject of innerValidation) {
          const raw = inputs.get(subject)!;
          const base = correctSingleImage(innerGlobal, raw);
          const reference = Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3));
          for (const candidate of patchCandidates) {
            const local = correctNasalPatch(localModels.get(`${candidate.lambda}/${candidate.sigma}`)!, raw, base, candidate.strength);
            const metrics = score(local, reference);
            const objective = metrics.noseRegionMm + metrics.alarWidthAbsErrorMm +
              metrics.noseLengthAbsErrorMm + metrics.noseHeightAbsErrorMm;
            patchValidation.get(`${candidate.lambda}/${candidate.sigma}/${candidate.strength}`)!.push(objective);
          }
        }
      }
      const selectedPatch = patchCandidates.reduce((best, candidate) =>
        mean(patchValidation.get(`${candidate.lambda}/${candidate.sigma}/${candidate.strength}`)!) <
        mean(patchValidation.get(`${best.lambda}/${best.sigma}/${best.strength}`)!) ? candidate : best);
      // Cross-fit a ratio ensemble against the competing UVFaceFusion readout.
      // Every inner prediction and calibration multiplier is fit without that
      // subject; the selected blend is then frozen for the outer fold.
      const ratioBlendCandidates = [0, 0.25, 0.5, 0.75, 1];
      const ratioBlendValidation = new Map(ratioBlendCandidates.map(alpha => [alpha, [] as number[]]));
      const ratioStackRows: RatioStackRow[] = [];
      const trueRatio = (subject: number) => alarRatio(allTruth.subarray(subject * N3, (subject + 1) * N3));
      for (let innerFold = 0; innerFold < 5; innerFold++) {
        const innerTrain = trainIds.filter(subject => subject % 5 !== innerFold);
        const innerValidation = trainIds.filter(subject => subject % 5 === innerFold);
        if (!innerValidation.length) continue;
        const innerModelScores = new Map(candidates.map(candidate => [`${candidate.rank}/${candidate.lambda}`, [] as number[]]));
        for (let nestedFold = 0; nestedFold < 5; nestedFold++) {
          const nestedTrain = innerTrain.filter(subject => subject % 5 !== nestedFold);
          const nestedValidation = innerTrain.filter(subject => subject % 5 === nestedFold);
          if (!nestedValidation.length) continue;
          const nestedObserved = nestedTrain.map(subject => inputs.get(subject)!);
          const nestedTruth = nestedTrain.map(subject => Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3)));
          for (const candidate of candidates) {
            const nestedModel = trainSingleImageCorrection(nestedObserved, nestedTruth, candidate.rank, candidate.lambda);
            for (const subject of nestedValidation) {
              const reference = Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3));
              innerModelScores.get(`${candidate.rank}/${candidate.lambda}`)!.push(
                score(correctSingleImage(nestedModel, inputs.get(subject)!), reference).vertexMm,
              );
            }
          }
        }
        const innerSelected = candidates.reduce((best, candidate) =>
          mean(innerModelScores.get(`${candidate.rank}/${candidate.lambda}`)!) <
          mean(innerModelScores.get(`${best.rank}/${best.lambda}`)!) ? candidate : best);
        const innerModel = trainSingleImageCorrection(
          innerTrain.map(subject => inputs.get(subject)!),
          innerTrain.map(subject => Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3))),
          innerSelected.rank, innerSelected.lambda,
        );
        const uvMultiplier = Math.exp(median(innerTrain.map(subject => Math.log(trueRatio(subject) / uvRatioMap.get(subject)!))));
        for (const subject of innerValidation) {
          const reference = Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3));
          const shapeRatio = alarRatio(correctSingleImage(innerModel, inputs.get(subject)!));
          const uvRatio = uvRatioMap.get(subject)! * uvMultiplier;
          const target = trueRatio(subject);
          ratioStackRows.push({ shape: shapeRatio, uv: uvRatio, truth: target });
          for (const alpha of ratioBlendCandidates) {
            ratioBlendValidation.get(alpha)!.push(Math.abs((alpha * shapeRatio + (1 - alpha) * uvRatio) / target - 1) * 100);
          }
        }
      }
      const selectedMeshRatioBlend = ratioBlendCandidates.reduce((best, alpha) =>
        mean(ratioBlendValidation.get(alpha)!) < mean(ratioBlendValidation.get(best)!) ? alpha : best);
      const ratioStacker = fitLogRatioStacker(ratioStackRows) ?? Float64Array.from([0, 0, 1]);
      const observed = trainIds.map(subject => inputs.get(subject)!);
      const truth = trainIds.map(subject => Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3)));
      const model = trainSingleImageCorrection(observed, truth, selected.rank, selected.lambda);
      const uvRatioMultiplier = Math.exp(median(trainIds.map(subject => Math.log(trueRatio(subject) / uvRatioMap.get(subject)!))));
      // Training-only support threshold: each outer fold derives its gate from
      // correction magnitudes on that fold's training inputs, without test labels.
      const shapeCorrectionGateThresholdMm = Math.max(...observed.map(raw => {
        const prediction = correctSingleImage(model, raw);
        let squared = 0;
        for (let i = 0; i < N3; i++) squared += (prediction[i] - raw[i]) ** 2;
        return Math.sqrt(squared / N) * 10;
      }));
      const patchModel = trainNasalPatchCorrection(observed, truth, selected.rank, selectedPatch.lambda, selectedPatch.sigma);
      const ratioModel = trainSingleImageCorrection(observed, truth, selectedRatio.rank, selectedRatio.lambda);
      const alarLambdas = [0.1, 1, 10, 100];
      const alarValidation = new Map(alarLambdas.map(lambda => [lambda, [] as number[]]));
      for (let innerFold = 0; innerFold < 5; innerFold++) {
        const innerTrain = trainIds.filter(subject => subject % 5 !== innerFold);
        const innerValidation = trainIds.filter(subject => subject % 5 === innerFold);
        if (!innerValidation.length) continue;
        const trainX = innerTrain.map(subject => inputs.get(subject)!);
        const trainY = innerTrain.map(subject => Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3)));
        const global = trainSingleImageCorrection(trainX, trainY, selected.rank, selected.lambda);
        for (const lambda of alarLambdas) {
          const local = trainAlarWidthCorrection(trainX, trainY, selected.rank, lambda);
          for (const subject of innerValidation) {
            const raw = inputs.get(subject)!;
            const globalPrediction = correctSingleImage(global, raw);
            const prediction = correctAlarWidth(local, raw, globalPrediction);
            const reference = Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3));
            alarValidation.get(lambda)!.push(score(prediction, reference).alarWidthAbsErrorMm);
          }
        }
      }
      const selectedAlarLambda = alarLambdas.reduce((best, lambda) =>
        mean(alarValidation.get(lambda)!) < mean(alarValidation.get(best)!) ? lambda : best);
      const alarModel = trainAlarWidthCorrection(observed, truth, selected.rank, selectedAlarLambda);
      for (const subject of testIds) {
        const reference = Float64Array.from(allTruth.subarray(subject * N3, (subject + 1) * N3));
        const rawScore = score(inputs.get(subject)!, reference);
        const fixedPrediction = correctSingleImage(model, inputs.get(subject)!);
        const ratioPrediction = correctSingleImage(ratioModel, inputs.get(subject)!);
        const correctedScore = score(fixedPrediction, reference);
        const ratioOptimizedScore = score(ratioPrediction, reference);
        const measurementAwareScore = score(correctAlarWidth(alarModel, inputs.get(subject)!, fixedPrediction), reference);
        const smoothNasalScore = score(smoothNasalBlend(inputs.get(subject)!, fixedPrediction, selectedNasalAlpha), reference);
        const jointNasalScore = score(smoothNasalBlend(inputs.get(subject)!, fixedPrediction,
          selectedJointNasal.alpha, makeNasalWeights(selectedJointNasal.sigma)), reference);
        const learnedNasalScore = score(correctNasalPatch(patchModel, inputs.get(subject)!, fixedPrediction,
          selectedPatch.strength), reference);
        const uvCalibratedRatio = uvRatioMap.get(subject)! * uvRatioMultiplier;
        const hybridRatioTarget = selectedMeshRatioBlend * correctedScore.ratio + (1 - selectedMeshRatioBlend) * uvCalibratedRatio;
        const ratioMeshPrediction = adjustAlarWidthToRatio(fixedPrediction, hybridRatioTarget);
        const ratioMeshScore = score(ratioMeshPrediction, reference);
        const stackedRatioTarget = predictLogRatioStacker(ratioStacker, correctedScore.ratio, uvCalibratedRatio);
        const stackedRatioMeshPrediction = adjustAlarWidthToRatio(fixedPrediction, stackedRatioTarget);
        const stackedRatioMeshScore = score(stackedRatioMeshPrediction, reference);
        let correctionSquared = 0;
        for (let i = 0; i < N3; i++) correctionSquared += (fixedPrediction[i] - inputs.get(subject)![i]) ** 2;
        const shapeCorrectionRmsMm = Math.sqrt(correctionSquared / N) * 10;
        const shapeCorrectionGateAccepted = shapeCorrectionRmsMm <= shapeCorrectionGateThresholdMm;
        const displacementGatedScore = shapeCorrectionGateAccepted ? correctedScore : rawScore;
        baseline.push(rawScore);
        corrected.push(correctedScore);
        alarCorrected.push(measurementAwareScore);
        smoothCorrected.push(smoothNasalScore);
        jointNasalCorrected.push(jointNasalScore);
        learnedNasalCorrected.push(learnedNasalScore);
        ratioMeshCorrected.push(ratioMeshScore);
        stackedRatioMeshCorrected.push(stackedRatioMeshScore);
        meshPredictions.push({ subject, currentFiveViewFusion: Array.from(inputs.get(subject)!), heldOutShapeCorrection: Array.from(fixedPrediction), ratioCalibratedMeshCorrection: Array.from(ratioMeshPrediction), stackedRatioMeshCorrection: Array.from(stackedRatioMeshPrediction) });
        subjectErrors.push({ subject, selectedRank: selected.rank, selectedLambda: selected.lambda, selectedRatioRank: selectedRatio.rank, selectedRatioLambda: selectedRatio.lambda, selectedAlarLambda, selectedNasalAlpha, selectedJointNasalAlpha: selectedJointNasal.alpha, selectedJointNasalSigmaCm: selectedJointNasal.sigma, selectedPatchLambda: selectedPatch.lambda, selectedPatchStrength: selectedPatch.strength, selectedPatchSigmaCm: selectedPatch.sigma, selectedMeshRatioBlend, uvRatioMultiplier, shapeCorrectionRmsMm, shapeCorrectionGateThresholdMm, shapeCorrectionGateAccepted, baseline: rawScore, corrected: correctedScore, displacementGated: displacementGatedScore, ratioOptimized: ratioOptimizedScore, measurementAware: measurementAwareScore, smoothNasal: smoothNasalScore, jointNasal: jointNasalScore, learnedNasal: learnedNasalScore, ratioCalibratedMesh: ratioMeshScore, stackedRatioMesh: stackedRatioMeshScore });
      }
    }
    const summary = {
      dataset: 'AST-Face registered 468-point meshes',
      input: 'Same five exact-frame detector replays used in the official UVFaceFusion/VGGTFace benchmark',
      subjects: usable.length,
      availableRegisteredSubjects: subjectCount,
      replayRows: replay.rows.length,
      excludedForMissingDetectorView: replay.rows.filter(row => !row.landmarks || row.landmarks.length !== 5).map(row => ({ subject: row.subject, missingViews: row.missing ?? [] })),
      split: `${folds}-fold subject-disjoint outer test; rank {10,20,30} and lambda {0.1,1,10} selected by inner five-fold CV using training subjects only`,
      alignment: 'NoW seven semantic anchors; one rigid transform; scale preserved; no ICP or per-region alignment',
      primaryGeometryMetric: 'mean corresponding-vertex Euclidean error after seven-point rigid alignment, mm',
      referenceCaveat: 'registered 468-point mesh, not an independent dense physical scan',
      methods: {
        currentFiveViewFusion: summarize(baseline),
        heldOutShapeCorrection: summarize(corrected),
        displacementGatedShapeCorrection: summarize(subjectErrors.map(row => row.displacementGated)),
        ratioCalibratedMeshCorrection: summarize(ratioMeshCorrected),
        stackedRatioMeshCorrection: summarize(stackedRatioMeshCorrected),
        ratioSelectedShapeCorrection: summarize(subjectErrors.map(row => row.ratioOptimized)),
        measurementAwareAlarCorrection: summarize(alarCorrected),
        smoothNasalBlend: summarize(smoothCorrected),
        jointNasalComponentBlend: summarize(jointNasalCorrected),
        learnedNasalPatchCorrection: summarize(learnedNasalCorrected),
      },
      pairedDeltaCorrectionMinusFusion: {
        vertexMm: pairedBootstrapDelta(baseline, corrected, 'vertexMm'),
        noseRegionMm: pairedBootstrapDelta(baseline, corrected, 'noseRegionMm'),
        ratioMapePercent: pairedBootstrapDelta(baseline, corrected, 'ratioAbsRelativeErrorPercent'),
      },
      pairedDeltaRatioCalibratedMeshMinusShapeCorrection: {
        vertexMm: pairedBootstrapDelta(corrected, ratioMeshCorrected, 'vertexMm'),
        noseRegionMm: pairedBootstrapDelta(corrected, ratioMeshCorrected, 'noseRegionMm'),
        alarWidthAbsErrorMm: pairedBootstrapDelta(corrected, ratioMeshCorrected, 'alarWidthAbsErrorMm'),
        ratioMapePercent: pairedBootstrapDelta(corrected, ratioMeshCorrected, 'ratioAbsRelativeErrorPercent'),
      },
      pairedDeltaStackedRatioMeshMinusShapeCorrection: {
        vertexMm: pairedBootstrapDelta(corrected, stackedRatioMeshCorrected, 'vertexMm'),
        noseRegionMm: pairedBootstrapDelta(corrected, stackedRatioMeshCorrected, 'noseRegionMm'),
        alarWidthAbsErrorMm: pairedBootstrapDelta(corrected, stackedRatioMeshCorrected, 'alarWidthAbsErrorMm'),
        ratioMapePercent: pairedBootstrapDelta(corrected, stackedRatioMeshCorrected, 'ratioAbsRelativeErrorPercent'),
      },
      pairedDeltaMeasurementAwareMinusShapeCorrection: {
        vertexMm: pairedBootstrapDelta(corrected, alarCorrected, 'vertexMm'),
        noseRegionMm: pairedBootstrapDelta(corrected, alarCorrected, 'noseRegionMm'),
        alarWidthAbsErrorMm: pairedBootstrapDelta(corrected, alarCorrected, 'alarWidthAbsErrorMm'),
        ratioMapePercent: pairedBootstrapDelta(corrected, alarCorrected, 'ratioAbsRelativeErrorPercent'),
      },
      pairedDeltaSmoothNasalBlendMinusShapeCorrection: {
        vertexMm: pairedBootstrapDelta(corrected, smoothCorrected, 'vertexMm'),
        noseRegionMm: pairedBootstrapDelta(corrected, smoothCorrected, 'noseRegionMm'),
        alarWidthAbsErrorMm: pairedBootstrapDelta(corrected, smoothCorrected, 'alarWidthAbsErrorMm'),
        ratioMapePercent: pairedBootstrapDelta(corrected, smoothCorrected, 'ratioAbsRelativeErrorPercent'),
      },
      pairedDeltaJointNasalComponentBlendMinusShapeCorrection: {
        vertexMm: pairedBootstrapDelta(corrected, jointNasalCorrected, 'vertexMm'),
        noseRegionMm: pairedBootstrapDelta(corrected, jointNasalCorrected, 'noseRegionMm'),
        alarWidthAbsErrorMm: pairedBootstrapDelta(corrected, jointNasalCorrected, 'alarWidthAbsErrorMm'),
        noseLengthAbsErrorMm: pairedBootstrapDelta(corrected, jointNasalCorrected, 'noseLengthAbsErrorMm'),
        noseHeightAbsErrorMm: pairedBootstrapDelta(corrected, jointNasalCorrected, 'noseHeightAbsErrorMm'),
        ratioMapePercent: pairedBootstrapDelta(corrected, jointNasalCorrected, 'ratioAbsRelativeErrorPercent'),
      },
      pairedDeltaLearnedNasalPatchCorrectionMinusShapeCorrection: {
        vertexMm: pairedBootstrapDelta(corrected, learnedNasalCorrected, 'vertexMm'),
        noseRegionMm: pairedBootstrapDelta(corrected, learnedNasalCorrected, 'noseRegionMm'),
        alarWidthAbsErrorMm: pairedBootstrapDelta(corrected, learnedNasalCorrected, 'alarWidthAbsErrorMm'),
        noseLengthAbsErrorMm: pairedBootstrapDelta(corrected, learnedNasalCorrected, 'noseLengthAbsErrorMm'),
        noseHeightAbsErrorMm: pairedBootstrapDelta(corrected, learnedNasalCorrected, 'noseHeightAbsErrorMm'),
        ratioMapePercent: pairedBootstrapDelta(corrected, learnedNasalCorrected, 'ratioAbsRelativeErrorPercent'),
      },
      sameFrameRatioComparisons: (() => {
        const subjects = subjectErrors.map(row => row.subject);
        const truth = subjectErrors.map(row => row.baseline.referenceRatio);
        const app = subjectErrors.map(row => row.baseline.ratio);
        const correction = subjectErrors.map(row => row.corrected.ratio);
        const ratioCalibratedMesh = subjectErrors.map(row => row.ratioCalibratedMesh.ratio);
        const stackedRatioMesh = subjectErrors.map(row => row.stackedRatioMesh.ratio);
        const measurementAware = subjectErrors.map(row => row.measurementAware.ratio);
        const smooth = subjectErrors.map(row => row.smoothNasal.ratio);
        const dense = JSON.parse(fs.readFileSync(path.join(DATA, 'dense-benchmark/all/results.json'), 'utf8')) as {
          uvfacefusion: { subjects: number[]; predictions: number[] };
        };
        const uvMap = new Map(dense.uvfacefusion.subjects.map((subject, index) => [subject, dense.uvfacefusion.predictions[index]]));
        const uvRaw = subjects.map(subject => {
          const value = uvMap.get(subject);
          if (value === undefined) throw new Error(`UVFaceFusion lacks matched subject ${subject}`);
          return value;
        });
        const tuning = JSON.parse(fs.readFileSync(path.join(DATA, 'ratio-comparison-exact/results.json'), 'utf8')) as { folds: number[][] };
        const calibratedMap = new Map<number, number>();
        const selectedSubjects = new Set(subjects);
        for (const foldSubjects of tuning.folds) {
          const heldout = foldSubjects.filter(subject => selectedSubjects.has(subject));
          const training = subjects.filter(subject => !foldSubjects.includes(subject));
          const multiplier = Math.exp(median(training.map(subject => Math.log(
            subjectErrors.find(row => row.subject === subject)!.baseline.referenceRatio / uvMap.get(subject)!,
          ))));
          for (const subject of heldout) calibratedMap.set(subject, uvMap.get(subject)! * multiplier);
        }
        const uvCalibrated = subjects.map(subject => {
          const value = calibratedMap.get(subject);
          if (value === undefined) throw new Error(`fold calibration missed subject ${subject}`);
          return value;
        });
        const uvCalibratedSevenFold = subjects.map((subject, index) =>
          uvRaw[index] * subjectErrors.find(row => row.subject === subject)!.uvRatioMultiplier);
        return {
          correctionVsCurrentFaceStudio: pairedRatioComparison(correction, app, truth),
          measurementAwareVsShapeCorrection: pairedRatioComparison(measurementAware, correction, truth),
          smoothNasalBlendVsShapeCorrection: pairedRatioComparison(smooth, correction, truth),
          smoothNasalBlendVsRawUVFaceFusion: pairedRatioComparison(smooth, uvRaw, truth),
          smoothNasalBlendVsFoldCalibratedUVFaceFusion: pairedRatioComparison(smooth, uvCalibrated, truth),
          correctionVsRawUVFaceFusion: pairedRatioComparison(correction, uvRaw, truth),
          correctionVsFoldCalibratedUVFaceFusion: pairedRatioComparison(correction, uvCalibrated, truth),
          ratioCalibratedMeshVsSevenFoldCalibratedUVFaceFusion: pairedRatioComparison(ratioCalibratedMesh, uvCalibratedSevenFold, truth),
          stackedRatioMeshVsSevenFoldCalibratedUVFaceFusion: pairedRatioComparison(stackedRatioMesh, uvCalibratedSevenFold, truth),
        };
      })(),
      rows: subjectErrors,
      replayManifestSha256: replay.manifestSha256,
    };
    const output = path.join(DATA, 'five-view-mesh-benchmark.json');
    fs.writeFileSync(output, JSON.stringify(summary, null, 2) + '\n');
    fs.writeFileSync(path.join(DATA, 'five-view-mesh-predictions.json'), JSON.stringify({
      topology: 'Face Studio canonical 468-vertex mesh',
      coordinateUnit: 'cm',
      methods: ['currentFiveViewFusion', 'heldOutShapeCorrection', 'ratioCalibratedMeshCorrection', 'stackedRatioMeshCorrection'],
      rows: meshPredictions,
    }) + '\n');
    console.info(JSON.stringify({ ...summary, rows: `[${subjectErrors.length} subject rows saved to ${output}]` }, null, 2));
    expect(subjectErrors.length).toBe(usable.length);
    expect(usable.length).toBe(96);
  }, 900_000);
});
