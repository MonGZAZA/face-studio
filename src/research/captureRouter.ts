import type { CapturedView } from '../core/types';
import { captureAppearanceFeatures, predictPhoneCapture } from './captureAppearance';
import { selectCaptureRouterViews } from './captureRouterSelection';

/** Research-only live-scan adapter for the five-photo capture-domain router. */
export function classifyCaptureViews(views: readonly CapturedView[], frontalIndex?: number) {
  const selected = selectCaptureRouterViews(views, frontalIndex);
  if (!selected.ok) return selected;
  const features = captureAppearanceFeatures(selected.views.map((view) => view.image));
  return { ...selected, features, phoneProbability: predictPhoneCapture(features) };
}
