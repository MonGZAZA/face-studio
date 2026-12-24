import { appNativeRatioCorrectionModel as model } from './appNativeRatioCorrectionModel';

/** Apply the research ridge to 41 features from the production MediaPipe/fusion path. */
export function correctAppNativeRatio(rawRatio: number, features: readonly number[]): number {
  if (!(rawRatio > 0) || !Number.isFinite(rawRatio)) throw new Error('raw ratio must be finite and positive');
  if (features.length !== model.featureMean.length || features.length !== model.featureScale.length ||
      features.some(value => !Number.isFinite(value))) {
    throw new Error(`app-native ratio correction expects ${model.featureMean.length} finite features`);
  }
  if (Math.abs(Math.log(rawRatio) - features[0]) > 1e-6) {
    throw new Error('app-native ratio correction features were built from a different raw ratio');
  }
  if (model.weightsWithIntercept.length !== features.length + 1 ||
      model.featureScale.some(value => !(value > 0))) {
    throw new Error('app-native ratio model parameters are invalid');
  }
  let logCorrection = model.weightsWithIntercept[0];
  for (let i = 0; i < features.length; i++) {
    logCorrection += model.weightsWithIntercept[i + 1] *
      ((features[i] - model.featureMean[i]) / model.featureScale[i]);
  }
  return rawRatio * Math.exp(logCorrection);
}
