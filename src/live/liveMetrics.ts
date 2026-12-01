/**
 * Per-frame measurements for the live mirror's tracking health (pure, unit-tested): how open the mouth is (in
 * cm, so it does not depend on distance or head turn), where the face sits in the frame, how steady the
 * tracking is, how fast the face moves, and how much of it a hand or hair covers.
 */
import { LM } from '../core/landmarks';

export interface MouthShape {
  /** Vertical gap between the inner lips, cm. */
  openCm: number;
  /** Distance between the mouth corners, cm. */
  widthCm: number;
}

/** The neutral mouth of the scanned face (model positions, cm). */
export function mouthOfModel(pos: ArrayLike<number>): MouthShape {
  const y = (i: number) => pos[i * 3 + 1];
  const dx = pos[LM.mouthCornerLeft * 3] - pos[LM.mouthCornerRight * 3];
  const dy = pos[LM.mouthCornerLeft * 3 + 1] - pos[LM.mouthCornerRight * 3 + 1];
  const dz = pos[LM.mouthCornerLeft * 3 + 2] - pos[LM.mouthCornerRight * 3 + 2];
  return { openCm: Math.abs(y(LM.upperLipInner) - y(LM.lowerLipInner)), widthCm: Math.hypot(dx, dy, dz) };
}

export interface LiveMouth {
  /** How much further the mouth is open than in the neutral scan, cm (>= 0). */
  openCm: number;
  /** Mouth width now / neutral width (1 = same; foreshortening from the head turn is allowed for). */
  widen: number;
}

/**
 * The live mouth against the neutral one. `pxPerCm` is the scale of the pose fit (px per cm), which turns image
 * pixels into centimetres without depending on how far the face is; vertical gaps are barely changed by a
 * head turn, and the width is compared with the neutral width foreshortened by cos(yaw).
 */
export function mouthOfLive(lm: ArrayLike<number>, w: number, h: number, pxPerCm: number, yawDeg: number, neutral: MouthShape): LiveMouth {
  const s = Math.max(1e-6, pxPerCm);
  const gapCm = (Math.abs(lm[LM.upperLipInner * 3 + 1] - lm[LM.lowerLipInner * 3 + 1]) * h) / s;
  const wx = (lm[LM.mouthCornerLeft * 3] - lm[LM.mouthCornerRight * 3]) * w;
  const wy = (lm[LM.mouthCornerLeft * 3 + 1] - lm[LM.mouthCornerRight * 3 + 1]) * h;
  const widthCm = Math.hypot(wx, wy) / s;
  const fore = Math.max(0.35, Math.cos((yawDeg * Math.PI) / 180));
  return { openCm: Math.max(0, gapCm - neutral.openCm), widen: widthCm / Math.max(1e-6, neutral.widthCm * fore) };
}

export interface FaceBox { x0: number; y0: number; x1: number; y1: number }

/** Bounding box of the 468 mesh landmarks, in frame fractions (0..1). */
export function faceBox(lm: ArrayLike<number>): FaceBox {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < 468; i++) {
    const x = lm[i * 3], y = lm[i * 3 + 1];
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  return { x0, y0, x1, y1 };
}

/** Distance of the face from the nearest frame edge, as a fraction of the face width (negative = cut off). */
export function edgeMargin(b: FaceBox): number {
  const fw = Math.max(1e-6, b.x1 - b.x0);
  return Math.min(b.x0, 1 - b.x1, b.y0, 1 - b.y1) / fw;
}

/** Points to test against the occlusion mask: a spread of face vertices (every 7th of the mesh, ~67). */
// The lips are left out: an open mouth (teeth, tongue, the dark inside) is not 'face skin' to the segmenter, so it would read as a hand over the face and weaken tracking whenever the person talks or smiles.
const LIP_POINTS = new Set<number>([...LM.lipsOuter, ...LM.lipsInner]);
export const COVER_SAMPLES: readonly number[] = Array.from({ length: 67 }, (_, k) => k * 7).filter((i) => !LIP_POINTS.has(i));

/** Fraction of the sampled face points that a hand / hair / glasses mask covers (mask: 255 = covered). */
export function coveredFraction(mask: { data: ArrayLike<number>; width: number; height: number } | null, lm: ArrayLike<number>): number {
  if (!mask) return 0;
  let n = 0, c = 0;
  for (const i of COVER_SAMPLES) {
    const u = lm[i * 3], v = lm[i * 3 + 1];
    if (!(u >= 0 && u < 1 && v >= 0 && v < 1)) continue;
    n++;
    if (mask.data[Math.min(mask.height - 1, Math.floor(v * mask.height)) * mask.width + Math.min(mask.width - 1, Math.floor(u * mask.width))] > 128) c++;
  }
  return n ? c / n : 0;
}

/**
 * Tracking jitter in px: the RMS of the SECOND difference of the raw landmark positions over a few rigid points,
 * divided by sqrt(6). For independent noise of sigma px this estimates sigma; for steady motion (constant
 * speed) the second difference is zero, so moving the head does not count as shaky. Smoothed over time.
 */
export class JitterTracker {
  private prev: Float32Array | null = null;
  private prev2: Float32Array | null = null;
  private ema = 0;
  private static readonly POINTS = [...LM.rigid];

  private spare: Float32Array | null = null;
  reset(): void { this.prev = null; this.prev2 = null; this.ema = 0; }

  /** True when the points moved, on average, more than a third of the face's width in one frame (real head motion is ~0.03-0.1). */
  private static jumped(cur: Float32Array, prev: Float32Array): boolean {
    let x0 = Infinity, x1 = -Infinity, d = 0;
    for (let k = 0; k < cur.length; k += 2) { if (cur[k] < x0) x0 = cur[k]; if (cur[k] > x1) x1 = cur[k]; d += Math.hypot(cur[k] - prev[k], cur[k + 1] - prev[k + 1]); }
    return d / (cur.length / 2) > 0.33 * (x1 - x0);
  }

  update(raw: ArrayLike<number>, w: number, h: number): number {
    const pts = JitterTracker.POINTS;
    const cur = this.spare ?? new Float32Array(pts.length * 2); // three buffers rotate: no per-frame allocation
    this.spare = null;
    pts.forEach((p, j) => { cur[j * 2] = raw[p * 3] * w; cur[j * 2 + 1] = raw[p * 3 + 1] * h; });
    if (this.prev && JitterTracker.jumped(cur, this.prev)) { this.prev = null; this.prev2 = null; this.ema = 0; } // another face / a re-acquired track: not shake
    if (this.prev && this.prev2) {
      let s = 0;
      for (let k = 0; k < cur.length; k++) { const d = cur[k] - 2 * this.prev[k] + this.prev2[k]; s += d * d; }
      const sigma = Math.sqrt(s / cur.length) / Math.sqrt(6);
      this.ema = this.ema === 0 ? sigma : this.ema * 0.93 + sigma * 0.07;
    }
    this.spare = this.prev2; this.prev2 = this.prev; this.prev = cur;
    return this.ema;
  }
}

/** Face speed in face-widths per second (centre of the face, smoothed). */
export class SpeedTracker {
  private last: { x: number; y: number; t: number } | null = null;
  private ema = 0;

  reset(): void { this.last = null; this.ema = 0; }

  update(lm: ArrayLike<number>, w: number, h: number, faceWidthPx: number, nowMs: number): number {
    const x = lm[LM.noseBridge * 3] * w, y = lm[LM.noseBridge * 3 + 1] * h;
    if (this.last) {
      const dt = Math.max(0.005, (nowMs - this.last.t) / 1000);
      const v = Math.hypot(x - this.last.x, y - this.last.y) / dt / Math.max(20, faceWidthPx);
      this.ema += (Math.min(6, v) - this.ema) * 0.4;
    }
    this.last = { x, y, t: nowMs };
    return this.ema;
  }
}
