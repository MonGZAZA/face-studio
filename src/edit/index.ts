/**
 * Shape editing module (CAS-style sliders with naturalness guarantees).
 * Entry point: createEditEngine(model) -> EditEngine (see src/core/types.ts).
 */
export { createEditEngine, NATURAL_FLOOR, SOFT_KNEE, SOFT_CAP } from './engine';
export { CONTROL_SPECS, FEATURE_LABELS, FEATURE_ORDER, NOSE_SHAPES, PRESETS } from './controls';
