/**
 * Confidence-weighted fitting layer for dense screen-space cues.
 *
 * A predictor such as Pixel3DMM/RealDenseFace can convert its UV/depth output
 * into `targetPositions` in the Face Studio canonical frame. This module then
 * fits the target in a held-out statistical shape space while giving depth
 * evidence a separate reliability weight. Keeping this solver independent of
 * the predictor makes the ablation reproducible and lets us test the fitting
 * contribution before gated external checkpoints are available.
 */
import { fitShapeModel, type ShapeModel } from './shapeModel';

const N = 468;

export interface DenseCueFitOptions {
  /** Relative weight of depth evidence versus x/y correspondence. */
  depthWeight?: number;
  /** Shape-space ridge penalty. */
  regularization?: number;
  /** Optional extra per-vertex weights (for visibility/occlusion masks). */
  vertexWeights?: ArrayLike<number>;
}

/** Fit a plausible identity shape to dense 3-D targets with explicit confidence. */
export function fitConfidenceWeightedShape(
  model: ShapeModel,
  targetPositions: ArrayLike<number>,
  confidence: ArrayLike<number>,
  opts: DenseCueFitOptions = {},
): Float64Array {
  if (targetPositions.length < N * 3 || confidence.length < N) throw new Error('dense cue fit: expected 468 vertices and confidences');
  const depthWeight = opts.depthWeight ?? 0.25;
  const vertexWeights = opts.vertexWeights;
  const weights = new Float64Array(N * 3);
  for (let i = 0; i < N; i++) {
    const w = Math.max(0, Number(confidence[i])) * Math.max(0, Number(vertexWeights?.[i] ?? 1));
    weights[i * 3] = w;
    weights[i * 3 + 1] = w;
    weights[i * 3 + 2] = w * depthWeight;
  }
  return fitShapeModel(model, targetPositions, weights, opts.regularization ?? 1);
}
