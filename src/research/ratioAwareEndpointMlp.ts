import {
  setInvariantEndpointFeatures,
  setEndpointNames,
  type EndpointViews,
  type FourEndpoints,
} from './setInvariantEndpointHead';

export interface RatioAwareMlpMember {
  featureMean: number[];
  featureScale: number[];
  targetMean: number[];
  targetScale: number[];
  hiddenWeights: number[][];
  hiddenBias: number[];
  outputWeights: number[][];
  outputBias: number[];
}

export interface RatioAwareEndpointEnsemble {
  members: RatioAwareMlpMember[];
  /** The shared feature definition/scaling contract is the same as the ridge head. */
  inputDimension: 53;
  outputDimension: 12;
}

function validateMember(member: RatioAwareMlpMember): void {
  const width = member.hiddenBias.length;
  if (member.featureMean.length !== 53 || member.featureScale.length !== 53) {
    throw new Error('ratio-aware MLP requires 53 feature means and scales');
  }
  if (member.targetMean.length !== 12 || member.targetScale.length !== 12) {
    throw new Error('ratio-aware MLP requires 12 target means and scales');
  }
  if (!width || member.hiddenWeights.length !== width || member.hiddenWeights.some(row => row.length !== 53)) {
    throw new Error('ratio-aware MLP hidden layer must have shape width x 53');
  }
  if (member.outputWeights.length !== 12 || member.outputWeights.some(row => row.length !== width) ||
      member.outputBias.length !== 12) {
    throw new Error('ratio-aware MLP output layer must have shape 12 x width');
  }
  const values = [
    ...member.featureMean, ...member.featureScale, ...member.targetMean, ...member.targetScale,
    ...member.hiddenBias, ...member.outputBias, ...member.hiddenWeights.flat(), ...member.outputWeights.flat(),
  ];
  if (values.some(value => !Number.isFinite(value))) throw new Error('ratio-aware MLP parameters must be finite');
  if (member.featureScale.some(value => !(value > 0)) || member.targetScale.some(value => !(value > 0))) {
    throw new Error('ratio-aware MLP scales must be positive');
  }
}

/** Predict one member's 12 eye-width-normalized endpoint offsets. */
export function predictRatioAwareOffsets(member: RatioAwareMlpMember, features: readonly number[]): number[] {
  validateMember(member);
  if (features.length !== 53 || features.some(value => !Number.isFinite(value))) {
    throw new Error('ratio-aware MLP expects 53 finite features');
  }
  const normalized = features.map((value, index) => (value - member.featureMean[index]) / member.featureScale[index]);
  const hidden = member.hiddenWeights.map((weights, row) =>
    Math.tanh(member.hiddenBias[row] + weights.reduce((sum, weight, column) => sum + weight * normalized[column], 0)));
  return member.outputWeights.map((weights, output) =>
    (member.outputBias[output] + weights.reduce((sum, weight, index) => sum + weight * hidden[index], 0)) *
      member.targetScale[output] + member.targetMean[output]);
}

function distance(a: readonly number[], b: readonly number[]): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

export function correctRatioAwareEndpoints(
  member: RatioAwareMlpMember,
  initial: FourEndpoints,
  views: EndpointViews,
): FourEndpoints {
  const offsets = predictRatioAwareOffsets(member, setInvariantEndpointFeatures(initial, views));
  const eyeWidth = distance(initial.endocanthionRight, initial.endocanthionLeft);
  if (!(eyeWidth > 0)) throw new Error('inner-eye endpoints must have positive separation');
  const corrected = {} as FourEndpoints;
  setEndpointNames.forEach((endpoint, index) => {
    corrected[endpoint] = initial[endpoint].map((value, axis) => value + offsets[index * 3 + axis] * eyeWidth) as [number, number, number];
  });
  return corrected;
}

export function predictRatioAwareEnsemble(
  ensemble: RatioAwareEndpointEnsemble,
  initial: FourEndpoints,
  views: EndpointViews,
): number {
  if (!ensemble.members.length) throw new Error('ratio-aware ensemble must have at least one member');
  const features = setInvariantEndpointFeatures(initial, views);
  const eyeWidth = distance(initial.endocanthionRight, initial.endocanthionLeft);
  if (!(eyeWidth > 0)) throw new Error('inner-eye endpoints must have positive separation');
  const ratios = ensemble.members.map(member => {
    const offsets = predictRatioAwareOffsets(member, features);
    const points = setEndpointNames.map((endpoint, index) =>
      initial[endpoint].map((value, axis) => value + offsets[index * 3 + axis] * eyeWidth));
    return distance(points[0], points[1]) / distance(points[2], points[3]);
  });
  return ratios.reduce((sum, ratio) => sum + ratio, 0) / ratios.length;
}

