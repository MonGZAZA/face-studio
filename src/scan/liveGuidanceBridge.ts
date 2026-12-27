/**
 * Thin production bridge wrapping src/research/captureGuidance.ts for live scan UI.
 * Computes 8-region readiness, next best pose prompt, and < 35 cm selfie distance warning.
 */
import type { CapturedView } from '../core/types';
import {
  CAPTURE_REGIONS,
  suggestNextCapture,
  type CaptureFrame,
  type CaptureGuidance,
} from '../research/captureGuidance';

export const MIN_RECOMMENDED_DISTANCE_CM = 35;

export interface LiveGuidanceSummary {
  guidance: CaptureGuidance | null;
  regionReady: boolean[];
  regionConfidence: number[];
  readyCount: number;
  tooClose: boolean;
  distanceCm: number | null;
  nextPromptEn: string | null;
  nextPromptTh: string | null;
}

const POSE_TH: Record<string, string> = {
  turn_left_30: 'หันหน้าไปทางซ้ายประมาณ 30°',
  turn_right_30: 'หันหน้าไปทางขวาประมาณ 30°',
  chin_up_15: 'เงยคางขึ้นประมาณ 15°',
  chin_down_15: 'ก้มคางลงประมาณ 15°',
  frontal_steady: 'มองตรงกล้องและถือให้นิ่ง',
};

function viewToCaptureFrame(v: CapturedView): CaptureFrame {
  const yaw = (v.yawDeg * Math.PI) / 180;
  const pitch = (v.pitchDeg * Math.PI) / 180;
  const rayDirection: readonly [number, number, number] = [
    Math.sin(yaw) * Math.cos(pitch),
    Math.sin(pitch),
    Math.cos(yaw) * Math.cos(pitch),
  ];
  const frontal = Math.max(0, Math.cos(yaw));
  const side = Math.max(0, Math.sin(Math.abs(yaw)));
  const regionVisibility = [
    frontal,
    frontal * (v.yawDeg >= 0 ? 1 : 0.3),
    frontal * (v.yawDeg < 0 ? 1 : 0.3),
    Math.max(frontal, 0.35),
    side,
    side,
    frontal,
    Math.max(frontal, Math.abs(Math.sin(pitch))),
  ];
  // Rough camera distance from transform matrix (-t_z in column-major OpenGL frame)
  let distanceCm: number | undefined;
  if (v.transform && v.transform.length >= 16) {
    const tz = -v.transform[14];
    if (Number.isFinite(tz) && tz > 10 && tz < 300) distanceCm = tz;
  }
  const sharpnessNorm = Number.isFinite(v.sharpness) ? Math.min(1, Math.max(0.15, Math.sqrt(v.sharpness / 180))) : 0.8;
  return {
    yawDeg: v.yawDeg,
    pitchDeg: v.pitchDeg,
    rayDirection,
    regionVisibility,
    quality: {
      sharpness: sharpnessNorm,
      occlusionFree: 0.95,
      perspectiveQuality: distanceCm !== undefined && distanceCm < MIN_RECOMMENDED_DISTANCE_CM ? 0.45 : 0.95,
      distanceCm,
    },
  };
}

/**
 * Evaluate live 8-region coverage and next-best-view prompt from captured views.
 * Pure & fast (< 0.5 ms); never throws on incomplete view sets.
 */
export function evaluateLiveGuidance(views: readonly CapturedView[], liveDistanceCm?: number | null): LiveGuidanceSummary {
  const frames = views.map(viewToCaptureFrame);
  let lastDist: number | null = liveDistanceCm ?? null;
  if (lastDist === null && frames.length > 0) {
    const qd = frames[frames.length - 1].quality?.distanceCm;
    if (qd !== undefined) lastDist = qd;
  }
  const tooClose = lastDist !== null && Number.isFinite(lastDist) && lastDist < MIN_RECOMMENDED_DISTANCE_CM;

  if (frames.length === 0) {
    return {
      guidance: null,
      regionReady: CAPTURE_REGIONS.map(() => false),
      regionConfidence: CAPTURE_REGIONS.map(() => 0),
      readyCount: 0,
      tooClose,
      distanceCm: lastDist,
      nextPromptEn: 'Face the camera and hold still.',
      nextPromptTh: POSE_TH.frontal_steady,
    };
  }

  let guidance: CaptureGuidance | null = null;
  if (frames.length === 4) {
    try {
      guidance = suggestNextCapture(frames);
    } catch {
      guidance = null;
    }
  }
  const regionConfidence = guidance ? guidance.regionConfidence : CAPTURE_REGIONS.map(() => 0.5);
  const regionReady = regionConfidence.map((c) => c >= 0.45);
  const readyCount = regionReady.filter(Boolean).length;
  return {
    guidance,
    regionReady,
    regionConfidence,
    readyCount,
    tooClose,
    distanceCm: lastDist,
    nextPromptEn: guidance ? guidance.instruction : null,
    nextPromptTh: guidance ? (POSE_TH[guidance.pose] ?? guidance.instruction) : null,
  };
}
