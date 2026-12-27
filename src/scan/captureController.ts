/**
 * Guided multi-view capture: a pure, time-driven state machine (no DOM, no clocks; time comes from the
 * observations). Feed it one FrameObservation per detection tick; it decides which frames to keep (one
 * best frame per head-pose bin), what to tell the user next, and when the scan is complete.
 *
 * Pose bins (yaw > 0 = subject turned toward their own left, see pose.ts):
 *   yaw:   y-5 [-72,-50]  y-4 [-50,-32]  y-3 [-32,-23]  y-2 [-23,-15]  y-1 [-15,-8]  y0 [-8,8]  y1..y5 mirrored
 *          (all with |pitch - pitchRef| <= 12)
 *   pitch: up [+9,+30] / down [-30,-9] relative to the frontal pitch, at |yaw| <= 12
 * pitchRef is the pitch of the first frontal capture, so a phone held a bit low does not break the
 * pitch bins.
 *
 * Flow: frontal -> left side -> right side -> chin up -> chin down. Each phase has a time budget; when
 * it runs out and the phase has its minimum, we move on (ease of use beats completeness). The scan is
 * done when every bin is filled, or after the first pass when the required set is met
 * (frontal + >= 2 bins per side + one of up/down), or at the (active-time) timeout with whatever we have.
 */
import type { RGBAImage } from '../core/image';
import type { CapturedView, ScanResult } from '../core/types';
import { estimatePose, type HeadPose } from './pose';
import { eyeOpenness, faceBox, faceSizeRatio, landmarkMotion, mouthOpenRatio } from './quality';
import { msg, type MessageKey, type ScanMessage } from './messages';
import { makeCapturedView, makeScanResult } from './views';

// ---------------------------------------------------------------------------------------------------
// Bins & phases
// ---------------------------------------------------------------------------------------------------

export type BinId = 'y-5' | 'y-4' | 'y-3' | 'y-2' | 'y-1' | 'y0' | 'y1' | 'y2' | 'y3' | 'y4' | 'y5' | 'up' | 'down';
export type BinSide = 'center' | 'left' | 'right' | 'up' | 'down';

export interface BinDef {
  id: BinId;
  /** Which way the subject is facing: 'left' = toward their own left (yaw > 0). */
  side: BinSide;
  yaw: [number, number];
  /** Relative to pitchRef. */
  pitch: [number, number];
  /** Preferred pose inside the bin (frames closer to it score higher). */
  target: { yaw: number; pitch: number };
  /** Contribution to progress. */
  weight: number;
}

const BAND = 12;
const yawBin = (id: BinId, side: BinSide, lo: number, hi: number, target: number): BinDef =>
  ({ id, side, yaw: [lo, hi], pitch: [-BAND, BAND], target: { yaw: target, pitch: 0 }, weight: 1 });

export const BINS: readonly BinDef[] = [
  // Frontal is ±8° (not ±5°): with the phone at arm's length, holding within ±5° is tiring.
  { ...yawBin('y0', 'center', -8, 8, 0), weight: 2 },
  yawBin('y1', 'left', 8, 15, 11.5),
  yawBin('y2', 'left', 15, 23, 19),
  yawBin('y3', 'left', 23, 32, 27.5),
  yawBin('y4', 'left', 32, 50, 40),
  // Near-profile: captures the side / back of the head and the hair there (for the 3D head and hair).
  { ...yawBin('y5', 'left', 50, 72, 58), weight: 0.7 },
  yawBin('y-1', 'right', -15, -8, -11.5),
  yawBin('y-2', 'right', -23, -15, -19),
  yawBin('y-3', 'right', -32, -23, -27.5),
  yawBin('y-4', 'right', -50, -32, -40),
  { ...yawBin('y-5', 'right', -72, -50, -58), weight: 0.7 },
  { id: 'up', side: 'up', yaw: [-BAND, BAND], pitch: [9, 30], target: { yaw: 0, pitch: 16 }, weight: 1 },
  { id: 'down', side: 'down', yaw: [-BAND, BAND], pitch: [-30, -9], target: { yaw: 0, pitch: -16 }, weight: 1 },
];

const TOTAL_WEIGHT = BINS.reduce((s, b) => s + b.weight, 0);

export type Phase = 'frontal' | 'left' | 'right' | 'up' | 'down' | 'done';
const PHASE_ORDER: Exclude<Phase, 'done'>[] = ['frontal', 'left', 'right', 'up', 'down'];
const PHASE_BINS: Record<Exclude<Phase, 'done'>, BinId[]> = {
  frontal: ['y0'],
  left: ['y1', 'y2', 'y3', 'y4', 'y5'],
  right: ['y-1', 'y-2', 'y-3', 'y-4', 'y-5'],
  up: ['up'],
  down: ['down'],
};

/** Direction the SUBJECT should turn (their own left/right). A mirrored selfie preview shows 'left' as screen-left. */
export type TurnDirection = 'left' | 'right' | 'up' | 'down';

export type DoneReason = 'complete' | 'required' | 'timeout' | 'manual';

export type RejectReason = 'settling' | 'framing' | 'light' | 'motion' | 'blur' | 'blink' | 'mouth' | 'roll' | 'noQuality';

// ---------------------------------------------------------------------------------------------------
// Inputs / outputs
// ---------------------------------------------------------------------------------------------------

/** Where the on-screen oval guide sits, in normalised coordinates of the UNMIRRORED frame. */
export interface GuideRect { cx: number; cy: number; w: number; h: number }

export interface FrameObservation {
  /** ms, monotonic. */
  timestamp: number;
  /** Faces detected in this frame (0 = none). */
  faceCount: number;
  /** 478*3 normalised landmarks of the primary face in the UNMIRRORED frame, or null. */
  landmarks: ArrayLike<number> | null;
  /** 4x4 column-major facial transformation matrix, or null. */
  transform?: ArrayLike<number> | null;
  frameWidth: number;
  frameHeight: number;
  /** Face-crop metrics (quality.measureFace), or null if not measured. */
  quality: { sharpness: number; brightness: number } | null;
}

export interface BinSnapshot { id: BinId; side: BinSide; filled: boolean }

export interface ScanStatus {
  phase: Phase;
  /** 0..1 (1 once done). */
  progress: number;
  bins: BinSnapshot[];
  filledCount: number;
  /** What to do next (always set). */
  instruction: ScanMessage;
  /** Direction hint for an animated arrow, or null. */
  turn: TurnDirection | null;
  /** A problem to fix first (debounced), or null. Show it instead of the instruction. */
  problem: ScanMessage | null;
  pose: (HeadPose & { pitchRelDeg: number }) | null;
  faceDetected: boolean;
  /** Bin newly filled by THIS update (for a haptic tick / ring animation), else null. */
  capturedBin: BinId | null;
  /** Enough data for a usable model; the UI may offer "Finish now". */
  canFinish: boolean;
  done: boolean;
  doneReason: DoneReason | null;
  /** Active (face-present) scan time, ms. */
  elapsedMs: number;
  /** Why the last in-bin frame was not captured (diagnostics). */
  lastReject: RejectReason | null;
}

export interface CaptureConfig {
  /** Active-time limit; after it the scan finishes with what it has. */
  timeoutMs: number;
  sideBudgetMs: number;
  pitchBudgetMs: number;
  /** Max landmark motion (face-heights / s) for a capture. ~0.14 at 30 deg/s head turn. */
  maxCaptureMotion: number;
  /** Above this motion we tell the user to slow down. */
  fastMotion: number;
  minBrightness: number;
  maxBrightness: number;
  /** Frame rejected as blurry if sharpness < blurRatio * 75th percentile of recent sharpness. */
  blurRatio: number;
  /** Face must be tracked this long before captures (lets the tracker settle). */
  settleMs: number;
  /** Min time between any two full-frame grabs (grabs are expensive). */
  minGrabIntervalMs: number;
  /** Min time between re-grabs for the same bin. */
  binRegrabMs: number;
  /** A filled bin is replaced only by a frame scoring this much better. */
  improveFactor: number;
  /**
   * Shape-only extra views kept per bin while the user turns through it (needs the thumbnail grabber): each one at least
   * `extraSpreadDeg` from the bin's other views, scoring at least `extraMinScore` of the bin's best. More head angles average out the
   * tracker's per-view errors in the fused shape (synthetic scans: 11 views 0.87 mm -> 23 views 0.57 mm at 3 px landmark noise).
   */
  extraPerBin: number;
  extraSpreadDeg: number;
  extraMinScore: number;
}

export const DEFAULT_CONFIG: CaptureConfig = {
  // Short budgets: holding a phone at arm's length gets tiring fast.
  timeoutMs: 45_000,
  sideBudgetMs: 11_000,
  pitchBudgetMs: 5_000,
  maxCaptureMotion: 0.32,
  fastMotion: 0.6,
  minBrightness: 55,
  maxBrightness: 225,
  blurRatio: 0.55,
  settleMs: 300,
  minGrabIntervalMs: 120,
  binRegrabMs: 300,
  improveFactor: 1.12,
  extraPerBin: 2,
  extraSpreadDeg: 2.5,
  extraMinScore: 0.8,
};

// Absolute pose / expression thresholds.
const MAX_YAW = 72;
const EAR_FLOOR = 0.08;           // below this the eye is closed whoever you are
const EAR_RELATIVE = 0.55;        // or below this fraction of the person's own typical openness
const MOUTH_OPEN = 0.28;          // inner-lip gap / mouth width
const ROLL_LIMIT = 20;
const PERSIST_MS = 900;           // a blink/talk lasting this long becomes a visible problem

interface BinState { view: CapturedView | null; score: number; lastGrab: number; extras: CapturedView[] }

interface Debounced { key: MessageKey | null; since: number; shown: MessageKey | null; clearedSince: number }

const median = (a: number[]) => {
  if (!a.length) return 0;
  const s = [...a].sort((x, y) => x - y);
  return s[s.length >> 1];
};
const percentile = (a: number[], p: number) => {
  if (!a.length) return 0;
  const s = [...a].sort((x, y) => x - y);
  return s[Math.min(s.length - 1, Math.floor(p * s.length))];
};
const pushCapped = (a: number[], v: number, cap: number) => { a.push(v); if (a.length > cap) a.shift(); };

// ---------------------------------------------------------------------------------------------------

export class CaptureController {
  readonly config: CaptureConfig;
  private guide: GuideRect | null = null;
  private bins = new Map<BinId, BinState>();
  private phase: Phase = 'frontal';
  private pass = 1;
  private phaseActiveMs = 0;
  private activeMs = 0;
  private lastTs: number | null = null;
  private faceSince: number | null = null;
  private prev: { landmarks: Float32Array; ts: number } | null = null;
  private sharpHistory: number[] = [];
  private earHistory: number[] = [];
  private blinkSince: number | null = null;
  private mouthSince: number | null = null;
  private lastGrabAny = -Infinity;
  private lastReject: RejectReason | null = null;
  private pitchRef: number | null = null;
  /** Active time of the last capture (for progressively relaxing the gates when stuck). */
  private lastCaptureActive = 0;
  /** Optional bins given up on (e.g. near-profile the tracker can't hold steady): never ask for them again. */
  private skipped = new Set<BinId>();
  /** Bin the user is currently holding in without a capture, and since when (active ms). */
  private holdBin: BinId | null = null;
  private holdStart = 0;
  private doneReason: DoneReason | null = null;
  private problemState: Debounced = { key: null, since: 0, shown: null, clearedSince: 0 };
  private instr: { current: MessageKey; turn: TurnDirection | null; candidate: MessageKey; candTurn: TurnDirection | null; since: number } =
    { current: 'findFace', turn: null, candidate: 'findFace', candTurn: null, since: 0 };

  constructor(config: Partial<CaptureConfig> = {}) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    this.reset();
  }

  reset(): void {
    this.bins = new Map(BINS.map((b) => [b.id, { view: null, score: 0, lastGrab: -Infinity, extras: [] }]));
    this.phase = 'frontal';
    this.pass = 1;
    this.phaseActiveMs = 0;
    this.activeMs = 0;
    this.lastTs = null;
    this.faceSince = null;
    this.prev = null;
    this.sharpHistory = [];
    this.earHistory = [];
    this.blinkSince = null;
    this.mouthSince = null;
    this.lastGrabAny = -Infinity;
    this.lastReject = null;
    this.pitchRef = null;
    this.lastCaptureActive = 0;
    this.skipped = new Set();
    this.holdBin = null;
    this.holdStart = 0;
    this.doneReason = null;
    this.problemState = { key: null, since: 0, shown: null, clearedSince: 0 };
    this.instr = { current: 'findFace', turn: null, candidate: 'findFace', candTurn: null, since: 0 };
  }

  /** Tell the controller where the oval guide is (normalised, unmirrored frame). Null = frame-relative defaults. */
  setGuide(guide: GuideRect | null): void { this.guide = guide; }

  get done(): boolean { return this.doneReason !== null; }

  /** Captured views in bin order. */
  views(): CapturedView[] {
    const out: CapturedView[] = [];
    for (const b of BINS) { const v = this.bins.get(b.id)!.view; if (v) out.push(v); }
    return out;
  }

  /** Shape-only extra views, in bin order. */
  extraViews(): CapturedView[] {
    const out: CapturedView[] = [];
    for (const b of BINS) out.push(...this.bins.get(b.id)!.extras);
    return out;
  }

  /** The best view per bin first, then the shape-only extras. */
  result(): ScanResult | null { return makeScanResult([...this.views(), ...this.extraViews()], 'scan', this.pitchRef ?? 0); }

  /** Clear all captured views for a single angle bucket (used for 1-tap retake in the filmstrip). */
  clearSide(side: BinSide): void {
    for (const b of BINS) {
      if (b.side !== side) continue;
      this.bins.set(b.id, { view: null, score: 0, lastGrab: -Infinity, extras: [] });
      this.skipped.delete(b.id);
    }
    this.doneReason = null;
    this.phase = side === 'center' ? 'frontal' : side;
    this.phaseActiveMs = 0;
  }

  /** Finish early (UI "Finish now"). Returns the result, or null when nothing was captured. */
  finish(): ScanResult | null {
    if (!this.views().length) return null;
    if (!this.doneReason) { this.doneReason = 'manual'; this.phase = 'done'; }
    return this.result();
  }

  /**
   * Process one detection tick. `grab` must return the CURRENT full frame (unmirrored, any downscale;
   * landmarks are normalised so they stay valid). It is only called when the frame will be kept.
   */
  update(obs: FrameObservation, grab: () => RGBAImage, grabThumb?: () => RGBAImage): ScanStatus {
    const t = obs.timestamp;
    const dt = this.lastTs === null ? 0 : Math.max(0, Math.min(600, t - this.lastTs));
    this.lastTs = t;
    if (this.doneReason) return this.status(null, null, false);

    const W = obs.frameWidth, H = obs.frameHeight;
    if (!obs.landmarks || obs.faceCount < 1 || obs.landmarks.length < 468 * 3) {
      this.faceSince = null;
      this.prev = null;
      this.blinkSince = this.mouthSince = null;
      this.setInstruction('findFace', null, t);
      this.debounceProblem(obs.faceCount > 1 ? 'multiFace' : 'noFace', obs.faceCount > 1 ? 300 : 600, t);
      return this.status(null, null, false);
    }

    const lm = obs.landmarks;
    this.activeMs += dt;
    this.phaseActiveMs += dt;
    if (this.faceSince === null) this.faceSince = t;

    // --- Measurements ----------------------------------------------------------------------------
    const pose = estimatePose(lm, W, H, obs.transform ?? null);
    const pitchRel = pose.pitchDeg - (this.pitchRef ?? 0);
    const framing = this.framingProblem(lm, W, H);
    // Motion is per second, so slow detection (CPU tracking on some phones runs at 2-4 fps) still gives
    // a valid reading; a 250 ms limit here made "Hold still" impossible to satisfy on those phones.
    const motion = this.prev && t - this.prev.ts > 0 && t - this.prev.ts <= 1500
      ? landmarkMotion(this.prev.landmarks, lm, t - this.prev.ts, W, H) : null;
    this.prev = { landmarks: Float32Array.from(lm), ts: t };

    const ear = eyeOpenness(lm, W, H, pose.yawDeg);
    const typicalEar = this.earHistory.length >= 8 ? median(this.earHistory) : 0.25;
    pushCapped(this.earHistory, ear, 45);
    const blink = ear < EAR_FLOOR || ear < EAR_RELATIVE * typicalEar;
    const mouthOpen = mouthOpenRatio(lm, W, H) > MOUTH_OPEN;
    this.blinkSince = blink ? this.blinkSince ?? t : null;
    this.mouthSince = mouthOpen ? this.mouthSince ?? t : null;

    const q = obs.quality;
    const sharpRef = this.sharpHistory.length >= 6 ? percentile(this.sharpHistory, 0.75) : 0;
    if (q) pushCapped(this.sharpHistory, q.sharpness, 30);

    // --- Gates (first failing reason wins) ---------------------------------------------------------
    // When nothing has been captured for a while, relax the motion / blur gates step by step (a slightly
    // soft frame beats a user stuck holding still with tired arms).
    // Fully relaxed after ~4 s without a capture.
    const relax = Math.min(1, Math.max(0, (this.activeMs - this.lastCaptureActive - 1500) / 2500));
    const bin0 = this.matchBin(pose.yawDeg, pitchRel);
    // Near-profile frames are inherently jittery and softer: judge them leniently.
    const profile = !!bin0 && bin0.weight < 1;
    const maxMotion = this.config.maxCaptureMotion * (1 + 2 * relax) * (profile ? 2.5 : 1);
    const blurRatio = profile ? 0 : this.config.blurRatio * (1 - 0.6 * relax);
    let reject: RejectReason | null = null;
    if (t - this.faceSince < this.config.settleMs) reject = 'settling';
    else if (framing || obs.faceCount > 1) reject = 'framing';
    else if (!q) reject = 'noQuality';
    else if (q.brightness < this.config.minBrightness || q.brightness > this.config.maxBrightness) reject = 'light';
    else if ((motion === null && relax < 1) || (motion !== null && motion > maxMotion)) reject = 'motion';
    else if (sharpRef > 0 && q.sharpness < blurRatio * sharpRef) reject = 'blur';
    else if (blink && relax < 1) reject = 'blink';
    else if (mouthOpen && relax < 1) reject = 'mouth';
    else if (Math.abs(pose.rollDeg) > ROLL_LIMIT) reject = 'roll';

    // --- Capture ---------------------------------------------------------------------------------------
    const bin = bin0;
    let capturedBin: BinId | null = null;
    if (bin) this.lastReject = reject;
    // Never keep someone holding a near-profile pose: give an optional bin up after ~3 s.
    if (bin && !this.filled(bin.id) && reject) {
      if (this.holdBin !== bin.id) { this.holdBin = bin.id; this.holdStart = this.activeMs; }
      else if (bin.weight < 1 && this.activeMs - this.holdStart > 3000) this.skipped.add(bin.id);
    } else if (!bin || this.filled(bin.id)) this.holdBin = null;
    if (bin && !reject && q) {
      const st = this.bins.get(bin.id)!;
      const score = this.score(bin, pose.yawDeg, pitchRel, q.sharpness, q.brightness, motion ?? maxMotion);
      const better = !st.view || score > st.score * this.config.improveFactor;
      if (better && t - st.lastGrab >= this.config.binRegrabMs && t - this.lastGrabAny >= this.config.minGrabIntervalMs) {
        const wasEmpty = !st.view;
        st.view = makeCapturedView({
          tag: bin.id, image: grab(), landmarks: lm, transform: obs.transform ?? null, pose,
          sharpness: q.sharpness, brightness: q.brightness, timestamp: t,
        });
        st.score = score;
        st.lastGrab = this.lastGrabAny = t;
        if (wasEmpty) { capturedBin = bin.id; this.lastCaptureActive = this.activeMs; }
        if (bin.id === 'y0' && this.pitchRef === null) this.pitchRef = pose.pitchDeg;
      } else if (grabThumb && st.view && st.extras.length < this.config.extraPerBin && score >= this.config.extraMinScore * st.score
        && t - this.lastGrabAny >= this.config.minGrabIntervalMs) {
        // A different head angle inside an already filled bin: keep it for the shape (a thumbnail, not a full frame).
        const angle = (v: CapturedView) => Math.hypot(v.yawDeg - pose.yawDeg, (v.pitchDeg - pose.pitchDeg) * 1.3);
        if ([st.view, ...st.extras].every((v) => angle(v) >= this.config.extraSpreadDeg)) {
          st.extras.push(makeCapturedView({
            tag: `${bin.id}x`, image: grabThumb(), landmarks: lm, transform: obs.transform ?? null, pose,
            sharpness: q.sharpness, brightness: q.brightness, timestamp: t, geometryOnly: { frameWidth: W, frameHeight: H },
          }));
          this.lastGrabAny = t;
        }
      }
    }

    // --- Flow ------------------------------------------------------------------------------------------
    this.advance();
    if (!this.doneReason && this.activeMs >= this.config.timeoutMs && this.views().length) {
      this.doneReason = 'timeout';
      this.phase = 'done';
    }

    // --- Messages -------------------------------------------------------------------------------------
    this.debounceProblem(...this.rawProblem(obs.faceCount, framing, q, motion, pose.rollDeg, t), t);
    const [ik, turn] = this.computeInstruction(pose.yawDeg, pose.pitchDeg, pitchRel, bin);
    this.setInstruction(ik, turn, t);

    return this.status({ ...pose, pitchRelDeg: pitchRel }, capturedBin, true);
  }

  // -------------------------------------------------------------------------------------------------

  private filled(id: BinId): boolean { return !!this.bins.get(id)!.view; }
  private countFilled(ids: BinId[]): number { return ids.reduce((n, id) => n + (this.filled(id) ? 1 : 0), 0); }
  /** Filled or given up on. */
  private settled(id: BinId): boolean { return this.filled(id) || this.skipped.has(id); }

  private framingProblem(lm: ArrayLike<number>, W: number, H: number): 'closer' | 'back' | 'center' | null {
    const b = faceBox(lm);
    if (this.guide) {
      const g = this.guide;
      const ratio = b.h / g.h;
      // Generous: the oval is a guide, not a target (arm's length varies, and so do faces).
      if (ratio < 0.42) return 'closer';
      if (ratio > 1.2) return 'back';
      // Tilting the chin up/down moves the face vertically in the frame (more so on a webcam, where the head pivots
      // about the neck below the lens), so the vertical tolerance is wider in those phases.
      const pitching = this.phase === 'up' || this.phase === 'down';
      if (Math.abs(b.cx - g.cx) > 0.4 * g.w || Math.abs(b.cy - g.cy) > (pitching ? 0.62 : 0.34) * g.h) return 'center';
    } else {
      const s = faceSizeRatio(lm, W, H);
      if (s < 0.2) return 'closer';
      if (s > 0.82) return 'back';
      if (Math.abs(b.cx - 0.5) > 0.24 || Math.abs(b.cy - 0.5) > 0.21) return 'center';
    }
    // Partially outside the frame: landmarks are extrapolated and texture would be missing.
    if (b.x0 < 0.005 || b.y0 < 0.005 || b.x1 > 0.995 || b.y1 > 0.995) return b.h > 0.6 ? 'back' : 'center';
    return null;
  }

  private matchBin(yaw: number, pitchRel: number): BinDef | null {
    const hits = BINS.filter((b) => yaw >= b.yaw[0] && yaw <= b.yaw[1] && pitchRel >= b.pitch[0] && pitchRel <= b.pitch[1]
      // Up/down are relative to the frontal pitch, so they only exist once the frontal view is in.
      && (b.side !== 'up' && b.side !== 'down' || this.pitchRef !== null));
    if (hits.length <= 1) return hits[0] ?? null;
    // Overlap (e.g. slight chin-up at frontal): prefer the active phase's bin, then an empty one.
    const active = this.phase !== 'done' ? PHASE_BINS[this.phase] : [];
    return hits.find((b) => active.includes(b.id)) ?? hits.find((b) => !this.filled(b.id)) ?? hits[0];
  }

  /**
   * Frame score within a bin: log-sharpness (diminishing returns), damped by motion, off-target pose
   * and exposure away from mid-grey.
   */
  private score(bin: BinDef, yaw: number, pitchRel: number, sharpness: number, brightness: number, motion: number): number {
    const halfYaw = Math.max(1, (bin.yaw[1] - bin.yaw[0]) / 2), halfPitch = Math.max(1, (bin.pitch[1] - bin.pitch[0]) / 2);
    const off = Math.min(1, Math.hypot((yaw - bin.target.yaw) / halfYaw, (pitchRel - bin.target.pitch) / halfPitch));
    const light = 1 - 0.5 * Math.min(1, Math.abs(brightness - 140) / 140);
    return Math.log1p(Math.max(0, sharpness)) * (1 / (1 + 3 * motion)) * (1 - 0.4 * off) * light;
  }

  private requiredMet(): boolean {
    return this.filled('y0')
      && this.countFilled(PHASE_BINS.left) >= 2
      && this.countFilled(PHASE_BINS.right) >= 2
      && (this.filled('up') || this.filled('down'));
  }

  /** Bins a phase still owes in the current pass. */
  private phaseNeeds(p: Exclude<Phase, 'done'>): boolean {
    if (this.pass === 1) return PHASE_BINS[p].some((id) => !this.settled(id));
    switch (p) {
      case 'frontal': return !this.filled('y0');
      case 'left': case 'right': return this.countFilled(PHASE_BINS[p]) < 2;
      case 'up': case 'down': return !this.filled('up') && !this.filled('down');
    }
  }

  private phaseMinimumMet(p: Exclude<Phase, 'done'>): boolean {
    switch (p) {
      case 'frontal': return this.filled('y0');
      case 'left': case 'right': return this.countFilled(PHASE_BINS[p]) >= 2;
      case 'up': case 'down': return true;
    }
  }

  private budget(p: Exclude<Phase, 'done'>): number {
    if (p === 'frontal') return Infinity;
    return p === 'left' || p === 'right' ? this.config.sideBudgetMs : this.config.pitchBudgetMs;
  }

  private advance(): void {
    if (this.phase === 'done') return;
    if (BINS.every((b) => this.settled(b.id))) { this.finishWith('complete'); return; }
    const p = this.phase;
    const satisfied = !this.phaseNeeds(p);
    const outOfTime = this.phaseActiveMs >= this.budget(p) && (this.pass > 1 || this.phaseMinimumMet(p));
    if (!satisfied && !outOfTime) return;

    // Next phase in this pass that still needs something.
    const i = PHASE_ORDER.indexOf(p);
    for (let j = i + 1; j < PHASE_ORDER.length; j++) {
      if (this.phaseNeeds(PHASE_ORDER[j])) { this.enter(PHASE_ORDER[j]); return; }
    }
    // End of a pass.
    if (this.requiredMet()) { this.finishWith('required'); return; }
    // Retry passes only chase the required minimum, cycling through what is missing until the timeout.
    this.pass++;
    const first = PHASE_ORDER.find((ph) => this.phaseNeeds(ph));
    if (first) {
      // Alternate chin up / down on successive retries instead of insisting on one.
      this.enter(first === 'up' && p === 'up' ? 'down' : first);
    }
  }

  private enter(p: Exclude<Phase, 'done'>): void {
    this.phase = p;
    this.phaseActiveMs = 0;
  }

  private finishWith(reason: DoneReason): void {
    this.doneReason = reason;
    this.phase = 'done';
  }

  private rawProblem(
    faceCount: number, framing: 'closer' | 'back' | 'center' | null, q: FrameObservation['quality'], motion: number | null, roll: number, t: number,
  ): [MessageKey | null, number] {
    if (faceCount > 1) return ['multiFace', 300];
    if (framing) return [framing, 400];
    if (q && q.brightness < this.config.minBrightness) return ['dark', 700];
    if (q && q.brightness > this.config.maxBrightness) return ['bright', 700];
    if (motion !== null && motion > this.config.fastMotion) return ['fast', 250];
    if (Math.abs(roll) > ROLL_LIMIT + 2) return ['upright', 600];
    if (this.blinkSince !== null && t - this.blinkSince >= PERSIST_MS) return ['eyes', 0];
    if (this.mouthSince !== null && t - this.mouthSince >= PERSIST_MS) return ['mouth', 0];
    return [null, 0];
  }

  /** Show a problem only after it persisted `delay` ms; clear it after 400 ms without it (no flicker). */
  private debounceProblem(key: MessageKey | null, delay: number, t: number): void {
    const s = this.problemState;
    if (key !== s.key) { s.key = key; s.since = t; }
    if (key && t - s.since >= delay) s.shown = key;
    if (!key) {
      if (s.shown && t - s.since >= 400) s.shown = null;
    }
  }

  private setInstruction(key: MessageKey, turn: TurnDirection | null, t: number): void {
    const s = this.instr;
    if (key !== s.candidate || turn !== s.candTurn) { s.candidate = key; s.candTurn = turn; s.since = t; }
    // Directional changes need 200 ms of agreement; the very first instruction applies at once.
    if (s.current === 'findFace' || t - s.since >= 200) { s.current = s.candidate; s.turn = s.candTurn; }
  }

  private computeInstruction(yaw: number, pitch: number, pitchRel: number, bin: BinDef | null): [MessageKey, TurnDirection | null] {
    const holdHere = bin && !this.settled(bin.id) && (this.lastReject === 'motion' || this.lastReject === 'blur');
    switch (this.phase) {
      case 'done':
        return ['done', null];
      case 'frontal':
        if (Math.abs(yaw) > 8) return ['lookStraight', yaw > 0 ? 'right' : 'left'];
        if (pitch > BAND) return ['phoneUp', null];
        if (pitch < -BAND) return ['phoneDown', null];
        return ['hold', null];
      case 'left':
      case 'right': {
        const s = this.phase === 'left' ? 1 : -1;       // sign of yaw on the target side
        const ys = yaw * s;                              // yaw measured toward the target side
        const away: TurnDirection = this.phase === 'left' ? 'right' : 'left';
        if (ys > MAX_YAW) return [this.phase === 'left' ? 'backRight' : 'backLeft', away];
        if (Math.abs(pitchRel) > BAND) return ['levelChin', pitchRel > 0 ? 'down' : 'up'];
        if (holdHere && bin!.side === this.phase) return ['hold', null];
        const missing = PHASE_BINS[this.phase].filter((id) => !this.settled(id)).map((id) => BINS.find((b) => b.id === id)!);
        if (missing.some((b) => b.target.yaw * s > ys)) {
          if (this.phase === 'left') return [ys >= 18 ? 'furtherLeft' : 'turnLeft', 'left'];
          return [ys >= 18 ? 'furtherRight' : 'turnRight', 'right'];
        }
        return [this.phase === 'left' ? 'backRight' : 'backLeft', away];
      }
      case 'up':
      case 'down': {
        if (Math.abs(yaw) > BAND) return ['faceCamera', yaw > 0 ? 'right' : 'left'];
        const s = this.phase === 'up' ? 1 : -1;
        const ps = pitchRel * s;
        if (ps < 9) return [this.phase === 'up' ? 'chinUp' : 'chinDown', this.phase];
        if (ps > 30) return [this.phase === 'up' ? 'lessUp' : 'lessDown', this.phase === 'up' ? 'down' : 'up'];
        return ['hold', null];
      }
    }
  }

  private status(pose: ScanStatus['pose'], capturedBin: BinId | null, faceDetected: boolean): ScanStatus {
    if (this.doneReason) {
      this.instr.current = 'done';
      this.instr.turn = null;
    }
    let weight = 0, filledCount = 0;
    const bins = BINS.map((b) => {
      const filled = this.filled(b.id);
      if (filled) { weight += b.weight; filledCount++; }
      return { id: b.id, side: b.side, filled };
    });
    const done = this.doneReason !== null;
    const problemKey = done ? null : this.problemState.shown;
    return {
      phase: this.phase,
      progress: done ? 1 : weight / TOTAL_WEIGHT,
      bins,
      filledCount,
      instruction: msg(this.instr.current),
      turn: problemKey ? null : this.instr.turn,
      problem: problemKey ? msg(problemKey) : null,
      pose,
      faceDetected,
      capturedBin,
      canFinish: this.filled('y0') && filledCount >= 3,
      done,
      doneReason: this.doneReason,
      elapsedMs: this.activeMs,
      lastReject: this.lastReject,
    };
  }
}

/**
 * Detail level of the scan so far (more angles = better texture on the sides, steadier shape), shown
 * next to the percentage so people know scanning longer pays off.
 */
export function scanDetail(s: ScanStatus): { level: 'basic' | 'good' | 'great'; en: string; th: string } {
  const side = (id: string) => s.bins.find((b) => b.id === id)?.filled;
  const leftN = ['y1', 'y2', 'y3', 'y4', 'y5'].filter(side).length, rightN = ['y-1', 'y-2', 'y-3', 'y-4', 'y-5'].filter(side).length;
  const pitch = (side('up') ? 1 : 0) + (side('down') ? 1 : 0);
  if (leftN >= 4 && rightN >= 4 && pitch >= 1) return { level: 'great', en: 'Great detail', th: 'ละเอียดมาก' };
  if (s.canFinish && leftN >= 2 && rightN >= 2) return { level: 'good', en: 'Good detail · keep turning for more', th: 'ดี · หมุนต่อเพื่อความละเอียด' };
  return { level: 'basic', en: 'Basic detail', th: 'ละเอียดพื้นฐาน' };
}

