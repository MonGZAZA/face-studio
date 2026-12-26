export const CAPTURE_REGIONS = ['forehead', 'left_eye', 'right_eye', 'nose', 'left_cheek', 'right_cheek', 'mouth', 'jaw_chin'] as const;

export type CapturePose = 'turn_left_30' | 'turn_right_30' | 'chin_up_15' | 'chin_down_15' | 'frontal_steady';
export type Ray3 = readonly [number, number, number];

export interface CaptureFrame {
  yawDeg: number;
  pitchDeg: number;
  /** Camera optical ray in the canonical face coordinate system. */
  rayDirection: Ray3;
  /** Per-region visibility estimated from this frame's detected landmarks, in [0, 1]. */
  regionVisibility: ArrayLike<number>;
  /** Optional image quality estimates in [0, 1], where one is clean. */
  quality?: {
    sharpness?: number;
    occlusionFree?: number;
    perspectiveQuality?: number;
    /** Distance from the camera in centimetres when available. */
    distanceCm?: number;
  };
}

export interface CaptureGuidanceOptions {
  /** Optional eight region normals from the canonical face mesh. */
  regionNormals?: readonly Ray3[];
  /** Optional frozen-model utility predictions, one eight-region vector per candidate pose. */
  candidateRegionalUtility?: Partial<Readonly<Record<CapturePose, ArrayLike<number>>>>;
}

export interface CaptureGuidance {
  regionConfidence: number[];
  pose: CapturePose;
  instruction: string;
  yawPitchDeg: [number, number];
}

const POSES: ReadonlyArray<{ pose: CapturePose; yaw: number; pitch: number; instruction: string }> = [
  { pose: 'turn_left_30', yaw: -30, pitch: 0, instruction: 'Turn your face about 30° to the left.' },
  { pose: 'turn_right_30', yaw: 30, pitch: 0, instruction: 'Turn your face about 30° to the right.' },
  { pose: 'chin_up_15', yaw: 0, pitch: 15, instruction: 'Tilt your chin up about 15°.' },
  { pose: 'chin_down_15', yaw: 0, pitch: -15, instruction: 'Tilt your chin down about 15°.' },
  { pose: 'frontal_steady', yaw: 0, pitch: 0, instruction: 'Face the camera and hold still.' },
];

const DEFAULT_NORMAL: Ray3 = [0, 0, 1];

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0));
}

function frameQuality(frame: CaptureFrame): number {
  const quality = frame.quality;
  if (!quality) return 1;
  const cues = [quality.sharpness, quality.occlusionFree, quality.perspectiveQuality]
    .filter((value): value is number => value !== undefined)
    .map(clamp01);
  if (cues.length === 0) return 1;
  return cues.reduce((product, value) => product * value, 1) ** (1 / cues.length);
}

function degradedViewLabel(frame: CaptureFrame): string | undefined {
  const q = frame.quality;
  if (!q || frameQuality(frame) >= 0.65) return undefined;
  const side = frame.yawDeg > 8 ? 'right' : frame.yawDeg < -8 ? 'left' : undefined;
  const reasons = [
    q.sharpness !== undefined && q.sharpness < 0.65 ? 'blurry' : undefined,
    q.occlusionFree !== undefined && q.occlusionFree < 0.65 ? 'partly occluded' : undefined,
    q.perspectiveQuality !== undefined && q.perspectiveQuality < 0.65 ? 'foreshortened' : undefined,
  ].filter((reason): reason is string => reason !== undefined);
  if (!side || reasons.length === 0) return undefined;
  return `previous ${side} view was ${reasons.join(' and ')}`;
}

function normalize(ray: Ray3): [number, number, number] {
  const length = Math.hypot(ray[0], ray[1], ray[2]);
  if (!Number.isFinite(length) || length < 1e-8) throw new Error('Each captured ray direction must be finite and non-zero');
  return [ray[0] / length, ray[1] / length, ray[2] / length];
}

function cross(a: Ray3, b: Ray3): [number, number, number] {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function tangentPrecision(ray: Ray3, rawNormal: Ray3): [number, number, number] {
  const d = normalize(ray);
  const n = normalize(rawNormal);
  const axis: Ray3 = Math.abs(n[0]) < 0.85 ? [1, 0, 0] : [0, 1, 0];
  const e1 = normalize(cross(n, axis));
  const e2 = cross(n, e1);
  const u = d[0] * e1[0] + d[1] * e1[1] + d[2] * e1[2];
  const v = d[0] * e2[0] + d[1] * e2[1] + d[2] * e2[2];
  return [1 - u * u, -u * v, 1 - v * v];
}

function minimumEigenvalue(a: number, b: number, c: number): number {
  return Math.max(0, (a + c - Math.hypot(a - c, 2 * b)) / 2);
}

function candidateRay(yawDeg: number, pitchDeg: number): [number, number, number] {
  const yaw = (yawDeg * Math.PI) / 180;
  const pitch = (pitchDeg * Math.PI) / 180;
  return [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)];
}

function candidateVisibility(yawDeg: number, pitchDeg: number): number[] {
  const frontal = Math.max(0, Math.cos((yawDeg * Math.PI) / 180));
  const side = Math.max(0, Math.sin((Math.abs(yawDeg) * Math.PI) / 180));
  return [frontal, frontal * (yawDeg >= 0 ? 1 : 0.25), frontal * (yawDeg < 0 ? 1 : 0.25),
    Math.max(frontal, 0.35), side, side, frontal, Math.max(frontal, Math.abs(Math.sin((pitchDeg * Math.PI) / 180)))];
}

function softplus(value: number): number {
  if (value > 20) return value;
  if (value < -20) return Math.exp(value);
  return Math.log1p(Math.exp(value));
}

/**
 * Choose the fifth pose from four captured landmark/ray summaries. The score
 * combines regional visibility coverage, tangent-plane ray precision gain,
 * and optional frozen-model regional utility without runtime dependencies.
 */
export function suggestNextCapture(frames: readonly CaptureFrame[], options: CaptureGuidanceOptions = {}): CaptureGuidance {
  if (frames.length !== 4) throw new Error(`Expected four captured frames, received ${frames.length}`);
  if (frames.some((frame) => frame.regionVisibility.length !== CAPTURE_REGIONS.length)) {
    throw new Error(`Each frame must provide ${CAPTURE_REGIONS.length} region visibility values`);
  }
  frames.forEach((frame) => normalize(frame.rayDirection));
  const normals = options.regionNormals ?? Array.from({ length: CAPTURE_REGIONS.length }, () => DEFAULT_NORMAL);
  if (normals.length !== CAPTURE_REGIONS.length) throw new Error(`Expected ${CAPTURE_REGIONS.length} region normals`);
  normals.forEach((normal) => normalize(normal));
  for (const [pose, utilities] of Object.entries(options.candidateRegionalUtility ?? {})) {
    if (utilities && utilities.length !== CAPTURE_REGIONS.length) throw new Error(`Utility for ${pose} must contain ${CAPTURE_REGIONS.length} regions`);
  }

  const regionConfidence = CAPTURE_REGIONS.map((_, region) => {
    let a = 0, b = 0, c = 0;
    for (const frame of frames) {
      const weight = clamp01(frame.regionVisibility[region]) * frameQuality(frame);
      const [pa, pb, pc] = tangentPrecision(frame.rayDirection, normals[region]);
      a += weight * pa; b += weight * pb; c += weight * pc;
    }
    return clamp01(1 - Math.exp(-minimumEigenvalue(a, b, c)));
  });

  let best = POSES[0];
  let bestScore = -Infinity;
  for (const candidate of POSES) {
    const ray = candidateRay(candidate.yaw, candidate.pitch);
    const visibility = candidateVisibility(candidate.yaw, candidate.pitch);
    const utilities = options.candidateRegionalUtility?.[candidate.pose];
    const meanRayGap = frames.reduce((sum, frame) => {
      const observed = normalize(frame.rayDirection);
      const cosine = Math.max(-1, Math.min(1, observed[0] * ray[0] + observed[1] * ray[1] + observed[2] * ray[2]));
      return sum + Math.acos(cosine);
    }, 0) / frames.length;
    const angularDiversity = 0.35 + 0.65 * Math.min(1, meanRayGap / ((20 * Math.PI) / 180)) * (candidate.yaw !== 0 ? 1.7 : 1);
    let score = 0;
    for (let region = 0; region < CAPTURE_REGIONS.length; region += 1) {
      let a = 0, b = 0, c = 0;
      let missProbability = 1;
      for (const frame of frames) {
        const weight = clamp01(frame.regionVisibility[region]) * frameQuality(frame);
        const [pa, pb, pc] = tangentPrecision(frame.rayDirection, normals[region]);
        a += weight * pa; b += weight * pb; c += weight * pc;
        missProbability *= 1 - weight;
      }
      const before = minimumEigenvalue(a, b, c);
      const candidateWeight = visibility[region];
      const [pa, pb, pc] = tangentPrecision(ray, normals[region]);
      const gain = Math.max(0, minimumEigenvalue(a + candidateWeight * pa, b + candidateWeight * pb, c + candidateWeight * pc) - before);
      const utilityWeight = utilities ? softplus(Number(utilities[region])) : 1;
      score += gain * candidateWeight * missProbability * utilityWeight * angularDiversity;
    }
    if (score > bestScore) { best = candidate; bestScore = score; }
  }

  const degraded = frames.map(degradedViewLabel).find((label) => label !== undefined);
  const instruction = `${best.instruction} Hold about 40 cm from the camera${degraded ? `; ${degraded}` : ''}.`;
  return { regionConfidence, pose: best.pose, instruction, yawPitchDeg: [best.yaw, best.pitch] };
}
