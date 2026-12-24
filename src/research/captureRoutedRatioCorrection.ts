/** Research-only ratio experts; trained and evaluated on the current small capture cohorts. */
export const captureRoutedRatioModel = {
  phoneProbabilityThreshold: 0.5,
  phoneMultiplier: 1.0930179377121858,
  studioTrainingSubjects: 97,
  phoneScanTrainingSubjects: 8,
  phoneCaptureTrainingSubjects: 15,
} as const;

export type CaptureRatioExpert = 'phone-intercept' | 'raw-nonphone' | 'raw-unclassified';

export interface CaptureRatioCorrection {
  ratio: number;
  expert: CaptureRatioExpert;
}

/** Apply the experimental phone correction only to phone-classified captures. */
export function correctCaptureRoutedRatio(
  rawRatio: number,
  phoneProbability?: number,
): CaptureRatioCorrection {
  if (!(rawRatio > 0) || !Number.isFinite(rawRatio)) {
    throw new Error('capture-routed ratio correction expects a finite positive ratio');
  }
  if (phoneProbability === undefined) return { ratio: rawRatio, expert: 'raw-unclassified' };
  if (!Number.isFinite(phoneProbability) || phoneProbability < 0 || phoneProbability > 1) {
    throw new Error('phone capture probability must be finite and between 0 and 1');
  }
  if (phoneProbability >= captureRoutedRatioModel.phoneProbabilityThreshold) {
    return { ratio: rawRatio * captureRoutedRatioModel.phoneMultiplier, expert: 'phone-intercept' };
  }
  // The router's non-phone class does not prove that the AST calibration applies.
  // Keep unsupported non-phone capture domains raw until they have their own validation.
  return { ratio: rawRatio, expert: 'raw-nonphone' };
}
