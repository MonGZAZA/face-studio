/**
 * Research-only, subject-held-out nasal patch residual predictor.
 * Predicts an entire local nose patch from the full observed shape and blends
 * it smoothly into an independently trained global shape correction.
 */
import { solveLinear } from '../reconstruct/math';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { buildShapeModel, type ShapeModel } from './shapeModel';

const N = 468;
const N3 = N * 3;
const NOSE_ANCHORS = [...LM.noseDorsum, LM.subnasale, LM.alaRight, LM.alaLeft, LM.nostrilRight, LM.nostrilLeft];

export interface NasalPatchModel {
  shape: ShapeModel;
  patchIds: number[];
  head: Float64Array[];
  sigmaCm: number;
}

function project(shape: ShapeModel, input: ArrayLike<number>): Float64Array {
  const coeff = new Float64Array(shape.comps.length);
  for (let k = 0; k < shape.comps.length; k++) {
    for (let d = 0; d < N3; d++) coeff[k] += shape.comps[k][d] * (input[d] - shape.mean[d]);
  }
  return coeff;
}

/** Select a fixed smooth patch around the canonical nasal landmarks. */
export function nasalPatchWeights(sigmaCm = 0.45): { ids: number[]; weights: Float64Array } {
  if (!(sigmaCm > 0)) throw new Error('nasal patch sigma must be positive');
  const ids: number[] = [];
  const weights = new Float64Array(N);
  const maxD2 = (2.5 * sigmaCm) ** 2;
  for (let i = 0; i < N; i++) {
    let d2 = Infinity;
    for (const anchor of NOSE_ANCHORS) {
      const d = i * 3, a = anchor * 3;
      const candidate = (CANONICAL_POSITIONS[d] - CANONICAL_POSITIONS[a]) ** 2 +
        (CANONICAL_POSITIONS[d + 1] - CANONICAL_POSITIONS[a + 1]) ** 2 +
        (CANONICAL_POSITIONS[d + 2] - CANONICAL_POSITIONS[a + 2]) ** 2;
      d2 = Math.min(d2, candidate);
    }
    if (d2 <= maxD2) {
      ids.push(i);
      weights[i] = Math.exp(-d2 / (2 * sigmaCm ** 2));
    }
  }
  return { ids, weights };
}

export function trainNasalPatchCorrection(
  observed: Float64Array[], truth: Float64Array[], rank: number, lambda: number,
  sigmaCm = 0.45,
): NasalPatchModel {
  if (!observed.length || observed.length !== truth.length) throw new Error('nasal patch: input/target count mismatch');
  const shape = buildShapeModel(truth, Math.min(rank, truth.length - 1));
  const { ids: patchIds } = nasalPatchWeights(sigmaCm);
  const k = shape.comps.length, m = observed.length, outputs = patchIds.length * 3;
  const x = observed.map(sample => project(shape, sample));
  const gram = new Float64Array((k + 1) * (k + 1));
  for (let i = 0; i <= k; i++) for (let j = i; j <= k; j++) {
    let sum = 0;
    for (let r = 0; r < m; r++) sum += (i < k ? x[r][i] : 1) * (j < k ? x[r][j] : 1);
    gram[i * (k + 1) + j] = gram[j * (k + 1) + i] = sum;
  }
  for (let i = 0; i < k; i++) gram[i * (k + 1) + i] += lambda * (m / 100);
  const head: Float64Array[] = [];
  for (let output = 0; output < outputs; output++) {
    const vertex = patchIds[Math.floor(output / 3)];
    const axis = output % 3;
    const rhs = new Float64Array(k + 1);
    for (let i = 0; i <= k; i++) for (let r = 0; r < m; r++) {
      rhs[i] += (i < k ? x[r][i] : 1) * truth[r][vertex * 3 + axis];
    }
    head.push(solveLinear(gram, rhs, k + 1) ?? new Float64Array(k + 1));
  }
  return { shape, patchIds, head, sigmaCm };
}

/** Predict local patch coordinates and smoothly replace that patch in a base mesh. */
export function correctNasalPatch(
  model: NasalPatchModel, observed: ArrayLike<number>, base: ArrayLike<number>, strength: number,
): Float64Array {
  if (!(strength >= 0 && strength <= 1)) throw new Error('nasal patch strength must be in [0, 1]');
  const coeff = project(model.shape, observed);
  const out = Float64Array.from(base);
  const weights = nasalPatchWeights(model.sigmaCm).weights;
  for (let slot = 0; slot < model.patchIds.length; slot++) {
    const vertex = model.patchIds[slot];
    const blend = strength * weights[vertex];
    for (let axis = 0; axis < 3; axis++) {
      const head = model.head[slot * 3 + axis];
      let predicted = head[coeff.length];
      for (let k = 0; k < coeff.length; k++) predicted += head[k] * coeff[k];
      const index = vertex * 3 + axis;
      out[index] += blend * (predicted - out[index]);
    }
  }
  return out;
}
