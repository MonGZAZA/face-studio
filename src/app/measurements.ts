/**
 * Pure consumer-friendly measurement definitions & formatters for the new Gallery Portrait UI.
 * Computes exact 3D vertex distances (cm -> mm) directly from the reconstructed FaceModel mesh
 * when CGF-Net clinicalMetrics are absent (e.g. single-photo sample portrait), so every interactive
 * on-model pin and caliper ALWAYS works cleanly without leaking raw ML jargon.
 */
import type { FaceModel } from '../core/types';
import { LM } from '../core/landmarks';

export type ExploreTabId = 'balance' | 'width' | 'profile' | 'quality';
export type CameraPreset = 'front' | 'left' | 'right' | 'profile' | 'profileRight' | 'base';

export interface CaliperSpan {
  a: number;
  b: number;
  label: string;
  secondary?: { a: number; b: number; label: string };
}

export interface MeasurementPin {
  id: Exclude<ExploreTabId, 'quality'>;
  vertexIndex: number;
  badge: string;
  labelEn: string;
  labelTh: string;
}

export interface PortraitMetrics {
  /** Nose base width (outer nostril to outer nostril), mm. */
  noseWidthMm: number;
  /** Inner eye corner to inner eye corner distance, mm. */
  innerEyeMm: number;
  /** Nose base width / inner eye spacing ratio. */
  balanceRatio: number;
  /** Nasal bridge length (root to tip), mm. */
  bridgeLengthMm: number;
  /** Forward tip projection (tip to subnasale base), mm. */
  tipProjectionMm: number;
  /** Plain uncertainty bound in mm (when provided by CGF-Net). */
  rangeMm: number | null;
  /** Number of sharp angles confirmed (1..5). */
  anglesConfirmed: number;
  /** Plain quality label. */
  qualityLevel: 'high' | 'moderate' | 'caution';
  /** True if values came from the neural multi-view engine. */
  fromNeuralEngine: boolean;
}

export const MEASUREMENT_PINS: readonly MeasurementPin[] = [
  { id: 'balance', vertexIndex: LM.eyeInnerLeft, badge: '1', labelEn: 'Balance', labelTh: 'สัดส่วน' },
  { id: 'width', vertexIndex: 358, badge: '2', labelEn: 'Nose width', labelTh: 'ความกว้างจมูก' },
  { id: 'profile', vertexIndex: 168, badge: '3', labelEn: 'Bridge & tip', labelTh: 'สันและปลายจมูก' },
];

/** Euclidean distance in mm between two vertices in a canonical cm mesh. */
function distMm(positions: Float32Array, a: number, b: number): number {
  const dx = positions[a * 3] - positions[b * 3];
  const dy = positions[a * 3 + 1] - positions[b * 3 + 1];
  const dz = positions[a * 3 + 2] - positions[b * 3 + 2];
  return Math.hypot(dx, dy, dz) * 10;
}

export function extractPortraitMetrics(model: FaceModel): PortraitMetrics {
  const cm = model.stats.clinicalMetrics;
  if (cm) {
    const ratio = cm.baryRatio ?? cm.alarIcdRatio;
    return {
      noseWidthMm: cm.alarWidthMm,
      innerEyeMm: cm.icdMm,
      balanceRatio: ratio,
      bridgeLengthMm: cm.nasalLengthMm,
      tipProjectionMm: cm.tipProjectionMm,
      rangeMm: cm.conformalQ90Mm,
      anglesConfirmed: cm.cleanViewsUsed,
      qualityLevel: model.stats.reliability ?? (cm.cleanViewsUsed >= 4 ? 'high' : 'moderate'),
      fromNeuralEngine: true,
    };
  }
  const p = model.positions;
  const noseWidthMm = distMm(p, 129, 358);
  const innerEyeMm = distMm(p, 133, 362);
  const balanceRatio = innerEyeMm > 1 ? noseWidthMm / innerEyeMm : 1;
  const bridgeLengthMm = distMm(p, 168, 4);
  const tipProjectionMm = distMm(p, 4, 2);
  const views = Math.max(1, Math.min(5, model.stats.viewsUsed));
  return {
    noseWidthMm,
    innerEyeMm,
    balanceRatio,
    bridgeLengthMm,
    tipProjectionMm,
    rangeMm: null,
    anglesConfirmed: views,
    qualityLevel: views >= 4 ? 'high' : views >= 2 ? 'moderate' : 'caution',
    fromNeuralEngine: false,
  };
}

export function caliperForTab(tab: ExploreTabId, m: PortraitMetrics): CaliperSpan | null {
  switch (tab) {
    case 'balance':
      return {
        a: 129,
        b: 358,
        label: `${m.noseWidthMm.toFixed(1)} mm`,
        secondary: { a: 133, b: 362, label: `${m.innerEyeMm.toFixed(1)} mm` },
      };
    case 'width':
      return { a: 129, b: 358, label: `${m.noseWidthMm.toFixed(1)} mm` };
    case 'profile':
      return {
        a: 168,
        b: 4,
        label: `${m.bridgeLengthMm.toFixed(1)} mm`,
        secondary: { a: 4, b: 2, label: `${m.tipProjectionMm.toFixed(1)} mm` },
      };
    case 'quality':
      return null;
  }
}

export function cameraForTab(tab: ExploreTabId): CameraPreset {
  return tab === 'profile' ? 'profile' : 'front';
}

export function balanceScalePercent(ratio: number): number {
  return Math.max(4, Math.min(96, ((ratio - 0.65) / (1.45 - 0.65)) * 100));
}
