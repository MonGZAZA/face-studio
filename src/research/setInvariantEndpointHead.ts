/**
 * Joint four-endpoint ridge correction matching the Python set-invariant
 * benchmark: 53 permutation-invariant residual features -> 12 normalized 3-D
 * endpoint offsets. Training targets and predictions are normalized by ICD.
 */

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type EndpointName = 'alarRight' | 'alarLeft' | 'endocanthionRight' | 'endocanthionLeft';

export interface SetEndpointView {
  observed: Vec2;
  projected: Vec2;
  /** Longer side of the detected face box, in pixels. */
  faceSpan: number;
}

export type FourEndpoints = Record<EndpointName, Vec3>;
export type EndpointViews = Record<EndpointName, readonly SetEndpointView[]>;

export interface SetEndpointTrainingSample {
  initial: FourEndpoints;
  truth: FourEndpoints;
  views: EndpointViews;
}

export interface SetInvariantEndpointModel {
  featureMean: number[];
  featureScale: number[];
  /** Intercept row first, followed by 53 standardized features. */
  weights: number[][];
  lambda: number;
}

export const setEndpointNames: EndpointName[] = [
  'alarRight', 'alarLeft', 'endocanthionRight', 'endocanthionLeft',
];

const REQUIRED_VIEWS = 5;
const FEATURES_PER_ENDPOINT = 13;

function mean(values: readonly number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
}

function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function std(values: readonly number[], center = mean(values)): number {
  return Math.sqrt(mean(values.map(value => (value - center) ** 2)));
}

function distance(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function initialRatio(points: FourEndpoints): number {
  const nose = distance(points.alarRight, points.alarLeft);
  const eyes = distance(points.endocanthionRight, points.endocanthionLeft);
  if (!(eyes > 0)) throw new Error('inner-eye endpoints must have positive separation');
  return nose / eyes;
}

function endpointStats(views: readonly SetEndpointView[]): number[] {
  if (views.length !== REQUIRED_VIEWS) {
    throw new Error(`set-invariant endpoint head requires exactly ${REQUIRED_VIEWS} views per endpoint`);
  }
  const dx: number[] = [];
  const dy: number[] = [];
  const norms: number[] = [];
  for (const view of views) {
    if (!(view.faceSpan > 0) || !Number.isFinite(view.faceSpan)) {
      throw new Error('faceSpan must be finite and positive');
    }
    const x = (view.observed[0] - view.projected[0]) / view.faceSpan * 100;
    const y = (view.observed[1] - view.projected[1]) / view.faceSpan * 100;
    dx.push(x);
    dy.push(y);
    norms.push(Math.hypot(x, y));
  }
  const dxMean = mean(dx);
  const dyMean = mean(dy);
  const normMean = mean(norms);
  return [
    dxMean, dyMean,
    median(dx), median(dy),
    std(dx, dxMean), std(dy, dyMean),
    Math.min(...dx), Math.max(...dx),
    Math.min(...dy), Math.max(...dy),
    normMean, std(norms, normMean), median(norms),
  ];
}

/** Match the Python 53-feature feature order used by the Multiface head. */
export function setInvariantEndpointFeatures(initial: FourEndpoints, views: EndpointViews): number[] {
  const output = [Math.log(Math.max(initialRatio(initial), 1e-8))];
  for (const endpoint of setEndpointNames) output.push(...endpointStats(views[endpoint]));
  return output;
}

function solve(matrix: number[][], rhs: number[][]): number[][] {
  const n = matrix.length;
  const outputs = rhs[0]?.length ?? 0;
  const a = matrix.map((row, index) => [...row, ...rhs[index]]);
  for (let col = 0; col < n; col += 1) {
    let pivot = col;
    for (let row = col + 1; row < n; row += 1) {
      if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row;
    }
    if (Math.abs(a[pivot][col]) < 1e-12) throw new Error('ridge system is singular');
    [a[col], a[pivot]] = [a[pivot], a[col]];
    const divisor = a[col][col];
    for (let j = col; j < n + outputs; j += 1) a[col][j] /= divisor;
    for (let row = 0; row < n; row += 1) {
      if (row === col) continue;
      const factor = a[row][col];
      if (!factor) continue;
      for (let j = col; j < n + outputs; j += 1) a[row][j] -= factor * a[col][j];
    }
  }
  return a.map(row => row.slice(n));
}

export function trainSetInvariantEndpointHead(
  samples: readonly SetEndpointTrainingSample[],
  lambda = 0.1,
): SetInvariantEndpointModel {
  if (samples.length < 2) throw new Error('endpoint correction requires at least two training subjects');
  if (!(lambda >= 0) || !Number.isFinite(lambda)) throw new Error('lambda must be finite and nonnegative');
  const rawFeatures = samples.map(sample => setInvariantEndpointFeatures(sample.initial, sample.views));
  const featureMean = Array.from({ length: 1 + FEATURES_PER_ENDPOINT * setEndpointNames.length }, (_, column) =>
    mean(rawFeatures.map(row => row[column])));
  const featureScale = featureMean.map((center, column) => {
    const scale = std(rawFeatures.map(row => row[column]), center);
    return scale < 1e-8 ? 1 : scale;
  });
  const design = rawFeatures.map(row => [1, ...row.map((value, i) => (value - featureMean[i]) / featureScale[i])]);
  const eyeWidth = samples.map(sample => distance(sample.initial.endocanthionRight, sample.initial.endocanthionLeft));
  const targets = samples.map((sample, row) => setEndpointNames.flatMap(endpoint =>
    sample.truth[endpoint].map((value, axis) => (value - sample.initial[endpoint][axis]) / eyeWidth[row])));
  const columns = design[0].length;
  const outputs = targets[0].length;
  const gram = Array.from({ length: columns }, () => new Array(columns).fill(0));
  const cross = Array.from({ length: columns }, () => new Array(outputs).fill(0));
  for (let row = 0; row < design.length; row += 1) {
    for (let i = 0; i < columns; i += 1) {
      for (let j = 0; j < columns; j += 1) gram[i][j] += design[row][i] * design[row][j];
      for (let output = 0; output < outputs; output += 1) cross[i][output] += design[row][i] * targets[row][output];
    }
  }
  // The intercept is not regularized, matching the Python ridge head.
  for (let i = 1; i < columns; i += 1) gram[i][i] += lambda;
  return { featureMean, featureScale, weights: solve(gram, cross), lambda };
}

export function correctSetInvariantEndpoints(
  model: SetInvariantEndpointModel,
  initial: FourEndpoints,
  views: EndpointViews,
): FourEndpoints {
  const features = setInvariantEndpointFeatures(initial, views);
  const design = [1, ...features.map((value, i) => (value - model.featureMean[i]) / model.featureScale[i])];
  const eyeWidth = distance(initial.endocanthionRight, initial.endocanthionLeft);
  if (!(eyeWidth > 0)) throw new Error('inner-eye endpoints must have positive separation');
  const corrected = {} as FourEndpoints;
  for (let endpointIndex = 0; endpointIndex < setEndpointNames.length; endpointIndex += 1) {
    const endpoint = setEndpointNames[endpointIndex];
    const point = [...initial[endpoint]] as Vec3;
    for (let axis = 0; axis < 3; axis += 1) {
      const column = endpointIndex * 3 + axis;
      const offset = design.reduce((sum, value, row) => sum + value * model.weights[row][column], 0);
      point[axis] += offset * eyeWidth;
    }
    corrected[endpoint] = point;
  }
  return corrected;
}

export function measureSetInvariantRatio(points: FourEndpoints): number {
  return initialRatio(points);
}
