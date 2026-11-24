/**
 * Face scan module.
 *  - ScanScreen: guided multi-view capture (React, full screen). Props { onComplete(result), onCancel() }.
 *  - detectPhoto(file): single-photo fallback -> one-view ScanResult (source 'photo') or null if no face.
 *  - preloadDetector(): start loading the MediaPipe model early (never rejects).
 */
export { ScanScreen, type ScanScreenProps } from './ScanScreen';
export { detectPhoto } from './photo';
export { preloadDetector } from './detector';
// Pure helpers other modules may find useful (pose maths, quality metrics).
export { estimatePose, poseFromMatrix, poseFromLandmarks, type HeadPose } from './pose';
export { CaptureController, type ScanStatus, type FrameObservation } from './captureController';
