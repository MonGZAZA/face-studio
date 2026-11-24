/**
 * Texture-space skin retouching (acne removal, smoothing that keeps pores, tone evening, healing brush).
 * Entry point: createSkinEngine(model) -> SkinEngine (+ extras, see SkinEngineExt).
 */
import type { FaceModel } from '../core/types';
import { createSkinEngineImpl, type SkinEngineExt, type SkinEngineOptions } from './engine';

export function createSkinEngine(model: FaceModel, options?: SkinEngineOptions): SkinEngineExt {
  return createSkinEngineImpl(model, options);
}

export type { SkinEngineExt, SkinEngineOptions, SkinStats, SkinQuality } from './engine';
export { countVisibleBlemishes, skinScore, blemishRadii, healRadii } from './engine';
export { buildSkinMask, type SkinMask, type SkinMaskOptions } from './mask';
export { detectBlemishes, detectBlemishesInPlanes, type DetectedBlemish, type BlemishDetectOptions } from './blemish';
export { inpaintSpot, applyPatch, type SpotPatch } from './inpaint';
export { uvToTexel, texelToUv, uvRadiusToTexels, texelRadiusToUv } from './uv';
