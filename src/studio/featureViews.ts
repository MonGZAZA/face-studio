/** Helpful camera angle and UI metadata per feature. Pure data. */
import type { FeatureId } from '../core/types';

export type ViewName = 'front' | 'left' | 'right' | 'profile' | 'profileRight' | 'base';

/** Camera angle per feature. Profile-sensitive features (nose, jaw) also get the profile inset. */
export const FEATURE_VIEW: Record<FeatureId, ViewName> = {
  face: 'front',
  eyes: 'front',
  brows: 'front',
  nose: 'front',
  lips: 'front',
  jaw: 'front',
  skin: 'front',
};

export const FEATURE_ORDER: FeatureId[] = ['face', 'eyes', 'brows', 'nose', 'lips', 'jaw', 'skin'];

export const FEATURE_LABEL: Record<FeatureId, { en: string; th: string }> = {
  face: { en: 'Face', th: 'ใบหน้า' },
  eyes: { en: 'Eyes', th: 'ดวงตา' },
  brows: { en: 'Brows', th: 'คิ้ว' },
  nose: { en: 'Nose', th: 'จมูก' },
  lips: { en: 'Lips', th: 'ริมฝีปาก' },
  jaw: { en: 'Jaw', th: 'กราม' },
  skin: { en: 'Skin', th: 'ผิว' },
};

/** Yaw/pitch (degrees) for each named view. +yaw = camera moves toward the subject's left (+X). */
export const VIEW_ANGLES: Record<ViewName, { yaw: number; pitch: number }> = {
  front: { yaw: 0, pitch: 0 },
  left: { yaw: 35, pitch: 4 },
  right: { yaw: -35, pitch: 4 },
  profile: { yaw: 68, pitch: 2 },
  /** Clinic standard views: true profiles and the base (worm's-eye) view for the nose. */
  profileRight: { yaw: -68, pitch: 2 },
  base: { yaw: 0, pitch: -38 },
};

/** Zoom used when a feature is selected, so small edits are visible (1 = whole face). */
export const FEATURE_ZOOM: Record<FeatureId, number> = {
  face: 1, eyes: 1.75, brows: 1.6, nose: 1.65, lips: 1.75, jaw: 1.2, skin: 1,
};

/** Features whose edits mostly show in profile: the viewer adds a side-view inset. */
export const PROFILE_FEATURES: ReadonlySet<FeatureId> = new Set<FeatureId>(['nose', 'jaw']);
