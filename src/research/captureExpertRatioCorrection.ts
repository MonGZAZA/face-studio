import { captureRoutedRatioModel } from './captureRoutedRatioCorrection';
import { combinedCaptureImageCropCorrectionModel as studioModel } from './combinedCaptureImageCropCorrectionModel';
import { correctCaptureImageCropRatio } from './captureImageCropCorrection';

export type CaptureRatioExpert = 'phone-intercept' | 'ast-crop-ridge' | 'studio-crop-ridge' | 'raw-out-of-support';

export interface CaptureExpertRatioCandidate {
  ratio: number;
  expert: CaptureRatioExpert;
  supportDistance: number;
}

function distance(features: readonly number[], mean: readonly number[], scale: readonly number[]): number {
  let sum = 0;
  for (let i = 0; i < features.length; i++) {
    const value = (features[i] - mean[i]) / scale[i];
    sum += value * value;
  }
  return Math.sqrt(sum / features.length);
}

/** Research-only expert bank: phone scalar, AST correction, or scan-studio correction. */
export function correctCaptureExpertRatio(
  rawRatio: number,
  imageFeatures: readonly number[],
  phoneProbability: number,
): CaptureExpertRatioCandidate {
  if (!(rawRatio > 0) || !Number.isFinite(rawRatio)) throw new Error('raw ratio must be finite and positive');
  if (imageFeatures.length !== 640 || imageFeatures.some(value => !Number.isFinite(value))) {
    throw new Error('capture expert expects 640 finite image crop features');
  }
  if (!Number.isFinite(phoneProbability) || phoneProbability < 0 || phoneProbability > 1) {
    throw new Error('phone capture probability must be between 0 and 1');
  }
  if (phoneProbability >= captureRoutedRatioModel.phoneProbabilityThreshold) {
    return { ratio: rawRatio * captureRoutedRatioModel.phoneMultiplier,
      expert: 'phone-intercept', supportDistance: 0 };
  }

  const ast = correctCaptureImageCropRatio(rawRatio, imageFeatures);
  if (ast.expert === 'ast-crop-ridge') {
    return { ...ast, expert: 'ast-crop-ridge' };
  }

  const studioDistance = distance(imageFeatures, studioModel.supportMean, studioModel.supportScale);
  if (studioDistance <= studioModel.supportDistanceThreshold) {
    let logCorrection = studioModel.logBias;
    for (let index = 0; index < imageFeatures.length; index++) {
      logCorrection += studioModel.weights[index] *
        ((imageFeatures[index] - studioModel.featureMean[index]) / studioModel.featureScale[index]);
    }
    return { ratio: rawRatio * Math.exp(logCorrection), expert: 'studio-crop-ridge',
      supportDistance: studioDistance };
  }
  return { ratio: rawRatio, expert: 'raw-out-of-support', supportDistance: studioDistance };
}
