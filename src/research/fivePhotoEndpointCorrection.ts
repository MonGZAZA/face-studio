/**
 * Scan-supervised correction of four anatomical endpoints from a set of views.
 *
 * This is the production-side formulation of the research method.  It does not
 * alter the detector or multiply the final ratio: it predicts a 3-D offset for
 * each endpoint from the cross-view detector-to-projection residuals, then the
 * caller measures the ratio from the corrected points.
 */

export type Vec3 = [number, number, number];
export type Vec2 = [number, number];
export type EndpointName = 'alarRight' | 'alarLeft' | 'endocanthionRight' | 'endocanthionLeft';

export interface EndpointView {
  observed: Vec2;
  projected: Vec2;
  imageSize: [number, number];
}

export interface EndpointTrainingSample {
  initial: Vec3;
  truth: Vec3;
  views: EndpointView[];
}

export interface EndpointCorrectionModel {
  /** Feature order is stable and independent of the input view order. */
  weights: number[][];
  lambda: number;
}

export interface FourEndpointCorrectionModel {
  models: Record<EndpointName, EndpointCorrectionModel>;
}

/** The ratio endpoints in the same coordinate frame as the reconstructed mesh. */
export type FourEndpoints = Record<EndpointName, Vec3>;

const ENDPOINTS: EndpointName[] = [
  'alarRight',
  'alarLeft',
  'endocanthionRight',
  'endocanthionLeft',
];

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  if (!sorted.length) return 0;
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function mean(values: number[]): number {
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
}

function standardDeviation(values: number[], average = mean(values)): number {
  return values.length ? Math.sqrt(mean(values.map(value => (value - average) ** 2))) : 0;
}

/**
 * Build a permutation-invariant feature vector from one endpoint's views.
 * Pixel residuals are normalized by the longer image dimension so the model
 * sees detector drift rather than phone resolution.
 */
export function endpointResidualFeatures(views: readonly EndpointView[]): number[] {
  if (!views.length) return new Array(19).fill(0);
  const dx: number[] = [];
  const dy: number[] = [];
  const norm: number[] = [];
  for (const view of views) {
    const scale = Math.max(view.imageSize[0], view.imageSize[1], 1);
    const x = (view.observed[0] - view.projected[0]) / scale;
    const y = (view.observed[1] - view.projected[1]) / scale;
    dx.push(x);
    dy.push(y);
    norm.push(Math.hypot(x, y));
  }
  const dxMean = mean(dx);
  const dyMean = mean(dy);
  const normMean = mean(norm);
  return [
    dxMean,
    dyMean,
    median(dx),
    median(dy),
    standardDeviation(dx, dxMean),
    standardDeviation(dy, dyMean),
    Math.min(...dx),
    Math.max(...dx),
    Math.min(...dy),
    Math.max(...dy),
    normMean,
    standardDeviation(norm, normMean),
    median(norm),
    dx.length,
    // These aggregate products retain correlated horizontal/vertical drift
    // without encoding a view index or an arbitrary yaw ordering.
    mean(dx.map((value, index) => value * dy[index])),
    mean(dx.map(value => value * value)),
    mean(dy.map(value => value * value)),
    Math.abs(dxMean),
    Math.abs(dyMean),
  ];
}

function solveLinearSystem(matrix: number[][], rhs: number[][]): number[][] {
  const n = matrix.length;
  const width = rhs[0]?.length ?? 0;
  const augmented = matrix.map((row, index) => [...row, ...rhs[index]]);
  for (let column = 0; column < n; column += 1) {
    let pivot = column;
    for (let row = column + 1; row < n; row += 1) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) pivot = row;
    }
    if (Math.abs(augmented[pivot][column]) < 1e-12) continue;
    [augmented[column], augmented[pivot]] = [augmented[pivot], augmented[column]];
    const divisor = augmented[column][column];
    for (let j = column; j < n + width; j += 1) augmented[column][j] /= divisor;
    for (let row = 0; row < n; row += 1) {
      if (row === column) continue;
      const factor = augmented[row][column];
      if (!factor) continue;
      for (let j = column; j < n + width; j += 1) augmented[row][j] -= factor * augmented[column][j];
    }
  }
  return augmented.map(row => row.slice(n, n + width));
}

function fitRidge(samples: readonly EndpointTrainingSample[], lambda: number): EndpointCorrectionModel {
  if (!samples.length) throw new Error('endpoint correction requires at least one training sample');
  const design = samples.map(sample => [1, ...endpointResidualFeatures(sample.views)]);
  const targets = samples.map(sample => [
    sample.truth[0] - sample.initial[0],
    sample.truth[1] - sample.initial[1],
    sample.truth[2] - sample.initial[2],
  ]);
  const size = design[0].length;
  const xtx = Array.from({ length: size }, () => new Array(size).fill(0));
  const xty = Array.from({ length: size }, () => new Array(3).fill(0));
  for (let row = 0; row < design.length; row += 1) {
    for (let i = 0; i < size; i += 1) {
      for (let j = 0; j < size; j += 1) xtx[i][j] += design[row][i] * design[row][j];
      for (let output = 0; output < 3; output += 1) xty[i][output] += design[row][i] * targets[row][output];
    }
  }
  // Keep the intercept unregularized; regularize only residual features.
  for (let i = 1; i < size; i += 1) xtx[i][i] += lambda;
  return { weights: solveLinearSystem(xtx, xty), lambda };
}

export function trainFourEndpointCorrection(
  samples: Record<EndpointName, readonly EndpointTrainingSample[]>,
  lambda = 10,
): FourEndpointCorrectionModel {
  return {
    models: Object.fromEntries(ENDPOINTS.map(endpoint => [endpoint, fitRidge(samples[endpoint], lambda)])) as Record<EndpointName, EndpointCorrectionModel>,
  };
}

export function correctEndpoint(
  model: EndpointCorrectionModel,
  initial: Vec3,
  views: readonly EndpointView[],
): Vec3 {
  const input = [1, ...endpointResidualFeatures(views)];
  const offset: Vec3 = [0, 0, 0];
  for (let output = 0; output < 3; output += 1) {
    offset[output] = input.reduce((sum, value, index) => sum + value * model.weights[index][output], 0);
  }
  return [initial[0] + offset[0], initial[1] + offset[1], initial[2] + offset[2]];
}

export function correctFourEndpoints(
  model: FourEndpointCorrectionModel,
  initial: FourEndpoints,
  views: Record<EndpointName, readonly EndpointView[]>,
): FourEndpoints {
  return Object.fromEntries(ENDPOINTS.map(endpoint => [
    endpoint,
    correctEndpoint(model.models[endpoint], initial[endpoint], views[endpoint]),
  ])) as Record<EndpointName, Vec3>;
}

function distance(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

/**
 * Measure the nasal-width / inner-eye-width ratio after endpoint correction.
 * Keeping this calculation beside the correction API prevents callers from
 * accidentally applying a scalar calibration to the uncorrected points.
 */
export function nasalToInnerEyeRatio(endpoints: FourEndpoints): number {
  const nasalWidth = distance(endpoints.alarRight, endpoints.alarLeft);
  const innerEyeWidth = distance(endpoints.endocanthionRight, endpoints.endocanthionLeft);
  if (!(innerEyeWidth > 0)) throw new Error('inner-eye endpoints must have positive separation');
  return nasalWidth / innerEyeWidth;
}

export const endpointNames = ENDPOINTS;
