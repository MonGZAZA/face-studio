/**
 * Tracking health for the live mirror (pure, unit-tested): one 0..1 factor per way the filter can go wrong
 * (head turned too far, tilted, moving too fast, mouth very wide, shaky tracking, face not matching the scan,
 * too small / near the frame edge, covered, too dark, no face), and a confidence = the weakest of them.
 *
 * Two outputs from the same factors:
 *  - `confidence` WARNS: it starts falling before anything breaks, so the screen can say why and the person can react;
 *  - `quality` decides when the EDIT fades: only near the real failure point, so a failing track shows the real face
 *    instead of a glitchy one, but a head turn or an expression the warp still handles keeps the edit on.
 * Measured on rendered heads with the real tracker (see docs/virtual-scan.js and the README): the warp stays accurate
 * (nose 0.3-0.9 px, jaw 0.5-5 px) up to the tracker's own limit of ~58 deg of turn, so the edit holds to ~57 deg and
 * the warning starts at ~46 deg. Expressions (mouth open, smile, frown, cheeks, eyes shut) never tore or detached
 * the warp in the synthetic tests.
 */

export type HealthReason =
  | 'noFace' | 'turned' | 'tilted' | 'fast' | 'mouth' | 'smile' | 'shaky'
  | 'badFit' | 'far' | 'edge' | 'covered' | 'dark';

export interface HealthInput {
  faceFound: boolean;
  /** Pose-fit residual as a fraction of the face width (0 = perfect). */
  fitError: number;
  yawDeg: number; pitchDeg: number; rollDeg: number;
  /** Mouth opening beyond the neutral scan, cm. */
  mouthOpenCm: number;
  /** Mouth width now / neutral (foreshortening allowed for). */
  mouthWiden: number;
  /** Landmark noise, px. */
  jitterPx: number;
  faceWidthPx: number;
  /** The frame's short side, px (so landscape and portrait cameras compare alike). */
  frameWidthPx: number;
  /** Distance to the nearest frame edge as a fraction of the face width (negative = cut off). */
  edgeMargin: number;
  /** Face speed, face-widths per second. */
  speed: number;
  /** Fraction of the face covered by hand / hair (0..1). */
  covered: number;
  /** Mean skin brightness 0..1. */
  skinLuma: number;
}

export type HealthLevel = 'good' | 'weak' | 'lost';

export interface Health {
  /** 0..1, the weakest factor (drives the warning). */
  confidence: number;
  /** 0..1, like confidence but with the later "the edit really breaks" limits (drives the fade). */
  quality: number;
  factors: Record<HealthReason, number>;
  /** The factor holding the confidence down, when it is below good. */
  worst: HealthReason | null;
}

/** 1 below `a`, 0 above `b`, smooth between. */
const fall = (x: number, a: number, b: number): number => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return 1 - t * t * (3 - 2 * t);
};

/** Where each factor starts to fall and where it reaches 0 (kept in one place so they can be tuned together). */
export const HEALTH_LIMITS = {
  yawDeg: [46, 66], pitchDeg: [25, 45], rollDeg: [60, 85],
  speed: [1.6, 3.0], mouthOpenCm: [6.5, 10], mouthWiden: [2, 2.8],
  jitterRel: [0.0045, 0.013], fitError: [0.045, 0.095],
  farFrac: [0.1, 0.2], farPx: [60, 110], edgeMargin: [-0.12, 0.05], covered: [0.22, 0.6], skinLuma: [0.07, 0.17],
} as const;

/** The same four factors with the LATER limits at which the edit itself starts to fail (the warning uses the earlier ones). */
export const FADE_LIMITS = {
  yawDeg: [57, 70], pitchDeg: [35, 55], rollDeg: [75, 100], mouthOpenCm: [8, 12], mouthWiden: [2.4, 3.2],
} as const;

export function computeHealth(i: HealthInput): Health {
  const L = HEALTH_LIMITS;
  const frac = i.faceWidthPx / Math.max(1, i.frameWidthPx);
  const factors: Record<HealthReason, number> = {
    noFace: i.faceFound ? 1 : 0,
    turned: fall(Math.abs(i.yawDeg), L.yawDeg[0], L.yawDeg[1]),
    tilted: Math.min(fall(Math.abs(i.pitchDeg), L.pitchDeg[0], L.pitchDeg[1]), fall(Math.abs(i.rollDeg), L.rollDeg[0], L.rollDeg[1])),
    fast: fall(i.speed, L.speed[0], L.speed[1]),
    mouth: fall(i.mouthOpenCm, L.mouthOpenCm[0], L.mouthOpenCm[1]),
    smile: fall(i.mouthWiden, L.mouthWiden[0], L.mouthWiden[1]),
    shaky: fall(i.jitterPx / Math.max(20, i.faceWidthPx), L.jitterRel[0], L.jitterRel[1]),
    badFit: fall(i.fitError, L.fitError[0], L.fitError[1]),
    // Mirror image: small faces are the problem, so fall as the fraction DROPS below the limits.
    // `frameWidthPx` is the frame's SHORT side (a landscape webcam shows the same face as a small fraction of its
    // width), and below ~60-110 px of face there are too few pixels to warp convincingly whatever the frame size.
    far: Math.min(1 - fall(frac, L.farFrac[0], L.farFrac[1]), 1 - fall(i.faceWidthPx, L.farPx[0], L.farPx[1])),
    edge: 1 - fall(i.edgeMargin, L.edgeMargin[0], L.edgeMargin[1]),
    covered: fall(i.covered, L.covered[0], L.covered[1]),
    dark: 1 - fall(i.skinLuma, L.skinLuma[0], L.skinLuma[1]),
  };
  let confidence = 1, worst: HealthReason | null = null;
  for (const k of Object.keys(factors) as HealthReason[]) {
    if (factors[k] < confidence) { confidence = factors[k]; worst = k; }
  }
  // Quality: everything that really degrades the warp counts in full; turns and expressions only at their later limits.
  const F = FADE_LIMITS;
  const later: Partial<Record<HealthReason, number>> = {
    turned: fall(Math.abs(i.yawDeg), F.yawDeg[0], F.yawDeg[1]),
    tilted: Math.min(fall(Math.abs(i.pitchDeg), F.pitchDeg[0], F.pitchDeg[1]), fall(Math.abs(i.rollDeg), F.rollDeg[0], F.rollDeg[1])),
    mouth: fall(i.mouthOpenCm, F.mouthOpenCm[0], F.mouthOpenCm[1]),
    smile: fall(i.mouthWiden, F.mouthWiden[0], F.mouthWiden[1]),
  };
  let quality = 1;
  for (const k of Object.keys(factors) as HealthReason[]) quality = Math.min(quality, later[k] ?? factors[k]);
  return { confidence, quality, factors, worst: confidence < 0.9 ? worst : null };
}

/** The camera period the easing constants below were chosen at (30 fps). */
export const FRAME_MS = 1000 / 30;

/**
 * A per-frame easing factor (the fraction of the gap closed each frame at 30 fps) turned into the factor for a frame that took `dtMs`, so the
 * same fade takes the same TIME on a 15 fps webcam as on a 60 fps one: 1 - (1 - a)^(dt / 33.3 ms). dt is clamped to 1..250 ms.
 */
export function easeFactor(perFrame: number, dtMs: number): number {
  const dt = Math.min(250, Math.max(1, Number.isFinite(dtMs) ? dtMs : FRAME_MS));
  return 1 - Math.pow(1 - perFrame, dt / FRAME_MS);
}

/** How much of the edit to show for a confidence: full from 0.8, none at 0.3 and below. */
export function editFade(confidence: number): number {
  const t = Math.min(1, Math.max(0, (confidence - 0.3) / 0.5));
  return t * t * (3 - 2 * t);
}

/**
 * Smooths the confidence over time and turns it into a level without flicker: it falls quickly (a failure must show
 * at once) and recovers slowly, and the level has hysteresis (enter weak below 0.78 / leave above 0.88; enter lost
 * below 0.38 / leave above 0.48).
 */
export class HealthSmoother {
  confidence = 1;
  quality = 1;
  level: HealthLevel = 'good';
  reason: HealthReason | null = null;

  reset(): void { this.confidence = 1; this.quality = 1; this.level = 'good'; this.reason = null; }

  update(h: Health, dtMs = FRAME_MS): { confidence: number; quality: number; level: HealthLevel; reason: HealthReason | null } {
    const a = easeFactor(h.confidence < this.confidence ? 0.6 : 0.08, dtMs);
    this.confidence += (h.confidence - this.confidence) * a;
    this.quality += (h.quality - this.quality) * easeFactor(h.quality < this.quality ? 0.6 : 0.08, dtMs);
    if (h.factors.noFace === 0) { this.confidence = Math.min(this.confidence, 0.2); this.quality = Math.min(this.quality, 0.2); }
    const c = this.confidence, q = this.quality;
    // good <-> weak follows the confidence (the early warning); "lost" means the EDIT itself is failing (quality low),
    // not merely that a warning limit has been passed: at 58 deg of turn the warp is still accurate, so it is "weak".
    if (this.level === 'lost') { if (q > 0.55) this.level = c > 0.88 ? 'good' : 'weak'; }
    else if (q < 0.45) this.level = 'lost';
    else if (this.level === 'good') { if (c < 0.78) this.level = 'weak'; }
    else if (c > 0.88) this.level = 'good';
    this.reason = this.level === 'good' ? null : h.worst;
    return { confidence: c, quality: this.quality, level: this.level, reason: this.reason };
  }
}

/** Short, actionable text per reason (English / Thai). */
export const HEALTH_TEXT: Record<HealthReason, { en: string; th: string }> = {
  noFace: { en: 'Look at the camera', th: 'มองที่กล้อง' },
  turned: { en: 'Turn back a little', th: 'หันกลับมาอีกนิด' },
  tilted: { en: 'Level your head', th: 'ตั้งศีรษะให้ตรง' },
  fast: { en: 'Slow down', th: 'ช้าลงหน่อย' },
  mouth: { en: 'Mouth wide open', th: 'อ้าปากกว้างมาก' },
  smile: { en: 'Big expression', th: 'สีหน้าเปลี่ยนมาก' },
  shaky: { en: 'Tracking is shaky: hold steady, add light', th: 'การจับใบหน้าสั่น: ถือให้นิ่ง เพิ่มแสง' },
  badFit: { en: 'Face not matching your scan', th: 'ใบหน้าไม่ตรงกับที่สแกน' },
  far: { en: 'Move closer', th: 'เข้าใกล้อีกนิด' },
  edge: { en: 'Keep your face in the frame', th: 'ให้ใบหน้าอยู่ในกรอบ' },
  covered: { en: 'Hand or hair over your face', th: 'มีมือหรือผมบังใบหน้า' },
  dark: { en: 'Too dark: find more light', th: 'มืดเกินไป หาที่สว่างขึ้น' },
};
