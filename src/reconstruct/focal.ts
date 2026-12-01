/**
 * The camera's field of view from the scan itself (self-calibration). The tracker and the fusion assume a 63 degree vertical field of view;
 * real cameras differ (50-90). A face seen from many angles pins the lens down: the fused shape fits the observations best only when the
 * per-view camera distance (taken from the iris size, which depends on the focal length) is right. So the fusion is run for a few candidate
 * fields of view and the one with the smallest residual wins (a parabola through the minimum, plus a small calibrated bias). The answer is
 * trusted only when the curve has a clear interior minimum; otherwise the 63 degree assumption stays.
 *
 * Measured on rendered pinhole cameras (docs/RESEARCH_NOTES.md, note 84): true 50 / 63 / 75 / 90 deg at 28-50 cm and 0.5-2 px landmark
 * noise -> within 2.5 degrees whenever the estimate is trusted; with 2 px or more of noise it is mostly not trusted and the default stays.
 */
import { DEFAULT_VFOV_DEG } from '../cameraModel';
import { fuseShape, type FusionOptions, type ViewObservation } from './fusion';
import { LM } from '../core/landmarks';

export interface FovEstimate {
  vfovDeg: number;
  /** Residual curve over the candidates (for diagnostics): [fov, meanResidualCm]. */
  curve: [number, number][];
  trusted: boolean;
}

/** Camera distance (cm) from the vertical iris diameter for a camera of the given vertical field of view. */
export function irisDistanceCm(lm: ArrayLike<number>, width: number, height: number, vfovDeg: number): number | null {
  if (lm.length < 478 * 3) return null;
  const f = height / 2 / Math.tan((vfovDeg * Math.PI) / 360);
  let sum = 0, cnt = 0;
  for (const c of [LM.irisCenterRight, LM.irisCenterLeft]) {
    const d = (a: number, b: number) => Math.hypot((lm[a * 3] - lm[b * 3]) * width, (lm[a * 3 + 1] - lm[b * 3 + 1]) * height);
    const diam = Math.max(d(c + 1, c + 3), d(c + 2, c + 4));
    if (Number.isFinite(diam) && diam > 1) { sum += diam; cnt++; }
  }
  if (!cnt) return null;
  const D = (f * 1.17) / (sum / cnt);
  return D > 8 && D < 2000 ? D : null;
}

const GRID = [40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100];
/** The residual minimum sits about this many degrees below the true field of view on rendered cameras (63 -> 60, 75 -> 70, 90 -> 85). */
const BIAS_DEG = 3.5;
/** The fewest views, and the least yaw range (deg), for which the parallax can be measured at all. */
const MIN_VIEWS = 6, MIN_YAW_RANGE = 40;

/** At most `max` views enter the search (spread over the yaw range): the answer does not need more, and each candidate is a fusion. */
function spread<T extends { yawDeg: number }>(items: T[], max: number): T[] {
  if (items.length <= max) return items;
  const sorted = items.slice().sort((a, b) => a.yawDeg - b.yawDeg);
  return Array.from({ length: max }, (_, i) => sorted[Math.round((i * (sorted.length - 1)) / (max - 1))]);
}

/** The mean fusion residual (cm) of a set of views for every candidate field of view. */
function residualCurve(chosen: { landmarks: Float32Array; width: number; height: number }[], opts: FusionOptions): number[] {
  return GRID.map((g) => {
    const obs: ViewObservation[] = chosen.map((v) => ({ landmarks: v.landmarks, width: v.width, height: v.height, distanceCm: irisDistanceCm(v.landmarks, v.width, v.height, g) ?? undefined }));
    return fuseShape(obs, opts).meanResidualCm;
  });
}

/** The field of view at the minimum of a residual curve (parabola through it plus the calibrated bias), and whether the valley is clear. */
function readCurve(r: number[]): { vfovDeg: number; trusted: boolean } {
  let k = 0;
  for (let i = 1; i < r.length; i++) if (r[i] < r[k]) k = i;
  if (k === 0 || k === r.length - 1) return { vfovDeg: DEFAULT_VFOV_DEG, trusted: false };
  const step = GRID[1] - GRID[0];
  const a = r[k - 1], b = r[k], c = r[k + 1];
  const denom = a - 2 * b + c;
  const offset = denom > 1e-12 ? (0.5 * (a - c)) / denom : 0;
  const vfov = GRID[k] + Math.max(-0.5, Math.min(0.5, offset)) * step + BIAS_DEG;
  // A clear valley: the residual is at least 4.5% higher than its minimum on both sides, 10 degrees away. On rendered cameras every estimate that
  // passes is within 2.5 degrees of the truth; the ones that fail (noisy tracking, a flat curve) can be off by up to 10 and are not used.
  const side = (j: number) => (j >= 0 && j < r.length ? r[j] / Math.max(1e-9, b) - 1 : Infinity);
  return { vfovDeg: vfov, trusted: side(k - 2) >= 0.045 && side(k + 2) >= 0.045 && vfov >= 40 && vfov <= 100 };
}

/** The two halves of the chosen views (estimated on their own, so a single badly tracked view can spoil only one of them) must agree to within this many degrees: one badly tracked view then cannot swing the answer. */
const HALF_AGREEMENT_DEG = 5;

/**
 * Estimates the vertical field of view. Returns null with too few views or too little yaw range (no parallax to measure); a result with
 * `trusted: false` means the residual curve had no clear minimum, or the two independent halves of the views disagreed, and the caller keeps
 * the default. The views are split into two interleaved halves (each spanning the whole yaw range) that are estimated separately.
 */
export function estimateFov(
  views: { landmarks: Float32Array; width: number; height: number; yawDeg: number }[], opts: FusionOptions = {},
): FovEstimate | null {
  const usable = views.filter((v) => v.landmarks.length >= 478 * 3);
  if (usable.length < MIN_VIEWS) return null;
  const yaws = usable.map((v) => v.yawDeg);
  if (Math.max(...yaws) - Math.min(...yaws) < MIN_YAW_RANGE) return null;
  const sorted = spread(usable, 12).sort((a, b) => a.yawDeg - b.yawDeg);
  const even = residualCurve(sorted.filter((_, i) => i % 2 === 0), opts), odd = residualCurve(sorted.filter((_, i) => i % 2 === 1), opts);
  const a = readCurve(even), b = readCurve(odd);
  const whole = readCurve(even.map((v, i) => (v + odd[i]) / 2));
  const agree = a.trusted && b.trusted && Math.abs(a.vfovDeg - b.vfovDeg) <= HALF_AGREEMENT_DEG;
  return { vfovDeg: whole.vfovDeg, curve: GRID.map((g, i) => [g, (even[i] + odd[i]) / 2] as [number, number]), trusted: whole.trusted && agree };
}
