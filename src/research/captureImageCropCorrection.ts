import { captureImageCropCorrectionModel as model } from './captureImageCropCorrectionModel';

export type ImageCropExpert = 'ast-crop-ridge' | 'raw-out-of-support';

export interface ImageCropCorrection {
  ratio: number;
  expert: ImageCropExpert;
  supportDistance: number;
}

/** Research candidate: apply AST-trained crop correction only within AST feature support. */
export function correctCaptureImageCropRatio(rawRatio: number, features: readonly number[]): ImageCropCorrection {
  if (!(rawRatio > 0) || !Number.isFinite(rawRatio)) {
    throw new Error('raw ratio must be finite and positive');
  }
  if (features.length !== model.featureMean.length || features.some(value => !Number.isFinite(value))) {
    throw new Error(`image crop correction expects ${model.featureMean.length} finite features`);
  }
  let squaredDistance = 0;
  let logCorrection = model.logBias;
  for (let index = 0; index < features.length; index++) {
    const normalized = (features[index] - model.featureMean[index]) / model.featureScale[index];
    squaredDistance += normalized * normalized;
    logCorrection += model.weights[index] * normalized;
  }
  const supportDistance = Math.sqrt(squaredDistance / features.length);
  if (supportDistance > model.supportDistanceThreshold) {
    return { ratio: rawRatio, expert: 'raw-out-of-support', supportDistance };
  }
  return { ratio: rawRatio * Math.exp(logCorrection), expert: 'ast-crop-ridge', supportDistance };
}
