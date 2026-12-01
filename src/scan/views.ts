/** Assembling CapturedView / ScanResult objects. Pure. */
import type { RGBAImage } from '../core/image';
import type { CapturedView, ScanResult } from '../core/types';
import type { HeadPose } from './pose';

export const IDENTITY_4X4 = (): Float32Array => new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

let seq = 0;

function copyTransform(t: ArrayLike<number> | null | undefined): Float32Array {
  if (!t || t.length < 16) return IDENTITY_4X4();
  const out = new Float32Array(16);
  for (let i = 0; i < 16; i++) out[i] = t[i];
  return out;
}

export function makeCapturedView(args: {
  tag: string;
  image: RGBAImage;
  landmarks: ArrayLike<number>;
  transform?: ArrayLike<number> | null;
  pose: HeadPose;
  sharpness: number;
  brightness: number;
  timestamp: number;
  /** Shape-only extra view: `image` is a thumbnail, landmarks refer to a frameWidth x frameHeight frame. */
  geometryOnly?: { frameWidth: number; frameHeight: number };
}): CapturedView {
  return {
    ...(args.geometryOnly ? { geometryOnly: true, frameWidth: args.geometryOnly.frameWidth, frameHeight: args.geometryOnly.frameHeight } : {}),
    id: `${args.tag}-${Math.round(args.timestamp)}-${++seq}`,
    image: args.image,
    // Copy: MediaPipe / callers may reuse their buffers.
    landmarks: Float32Array.from(args.landmarks),
    transform: copyTransform(args.transform),
    yawDeg: args.pose.yawDeg,
    pitchDeg: args.pose.pitchDeg,
    rollDeg: args.pose.rollDeg,
    sharpness: args.sharpness,
    brightness: args.brightness,
    timestamp: args.timestamp,
  };
}

/**
 * Most frontal, sharpest view: among views within ~8 deg yaw / 10 deg pitch pick the sharpest; if none
 * qualifies, the view with the smallest angular distance from frontal (sharpness breaks ties).
 */
export function pickFrontalIndex(views: CapturedView[], pitchRefDeg = 0): number {
  if (!views.length) return -1;
  let best = -1, bestSharp = -Infinity;
  views.forEach((v, i) => {
    if (v.geometryOnly) return;
    if (Math.abs(v.yawDeg) <= 8 && Math.abs(v.pitchDeg - pitchRefDeg) <= 10 && v.sharpness > bestSharp) {
      best = i; bestSharp = v.sharpness;
    }
  });
  if (best >= 0) return best;
  let bestCost = Infinity;
  views.forEach((v, i) => {
    if (v.geometryOnly) return;
    const cost = Math.hypot(v.yawDeg, v.pitchDeg - pitchRefDeg) - 1e-3 * Math.log1p(Math.max(0, v.sharpness));
    if (cost < bestCost) { bestCost = cost; best = i; }
  });
  return best;
}

export function makeScanResult(views: CapturedView[], source: ScanResult['source'], pitchRefDeg = 0): ScanResult | null {
  if (!views.length) return null;
  return { views, frontalIndex: pickFrontalIndex(views, pitchRefDeg), source };
}
