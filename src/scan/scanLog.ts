/**
 * Scan diagnostics for real-device testing.
 *
 * Turn on with `?debug=1` in the URL (remembered in localStorage; `?debug=0` turns it off).
 * While on, the scan screen shows a live readout and every scan records a compact log:
 * device + camera info, per-frame pose / quality / instruction (down-sampled), captured views
 * and the outcome. "Export log" downloads it as JSON to send back for tuning.
 *
 * Privacy: the log contains NO images and NO landmark coordinates, only numbers such as head
 * angles, sharpness and brightness.
 */
import type { CapturedView, ScanResult } from '../core/types';
import { recentEvents } from '../core/analytics';
import type { ScanStatus } from './captureController';

const KEY = 'chom.debug';

export function isDebugEnabled(): boolean {
  try {
    const q = new URLSearchParams(window.location.search).get('debug');
    if (q === '1') localStorage.setItem(KEY, '1');
    if (q === '0') localStorage.removeItem(KEY);
    return localStorage.getItem(KEY) === '1';
  } catch {
    return false;
  }
}

export interface FrameLog {
  t: number;              // ms since scan start
  faces: number;
  yaw?: number; pitch?: number; roll?: number;
  sharp?: number; bright?: number;
  phase: string;
  filled: number;
  instruction: string;
  problem?: string;
}

export interface ScanLog {
  version: 1;
  startedAt: string;
  device: Record<string, unknown>;
  camera: Record<string, unknown>;
  frames: FrameLog[];
  captures: { t: number; id: string; yaw: number; pitch: number; roll: number; sharpness: number; brightness: number; w: number; h: number }[];
  outcome?: { reason: string; views: number; frontalIndex: number; elapsedMs: number };
  events: ReturnType<typeof recentEvents>;
  fps?: number;
}

const MAX_FRAMES = 900;

export class ScanLogger {
  readonly log: ScanLog;
  private t0 = performance.now();
  private lastFrameT = -Infinity;
  private frameTimes: number[] = [];
  private seenViews = new Set<string>();

  constructor(track?: MediaStreamTrack | null) {
    const settings = track?.getSettings?.() ?? {};
    this.log = {
      version: 1,
      startedAt: new Date().toISOString(),
      device: {
        userAgent: navigator.userAgent,
        platform: (navigator as Navigator & { userAgentData?: { platform?: string } }).userAgentData?.platform ?? navigator.platform,
        screen: `${screen.width}x${screen.height}@${window.devicePixelRatio}`,
        viewport: `${window.innerWidth}x${window.innerHeight}`,
        cores: navigator.hardwareConcurrency,
        memoryGb: (navigator as Navigator & { deviceMemory?: number }).deviceMemory,
      },
      camera: { width: settings.width, height: settings.height, frameRate: settings.frameRate, facingMode: settings.facingMode, label: track?.label },
      frames: [],
      captures: [],
      events: [],
    };
  }

  /** Record one detector frame (down-sampled to ~10 per second). */
  frame(st: ScanStatus, faces: number, quality: { sharpness: number; brightness: number } | null): void {
    const t = performance.now() - this.t0;
    this.frameTimes.push(t);
    if (this.frameTimes.length > 30) this.frameTimes.shift();
    if (t - this.lastFrameT < 100 && !st.capturedBin) return;
    this.lastFrameT = t;
    const f: FrameLog = {
      t: Math.round(t), faces, phase: st.phase, filled: st.filledCount,
      instruction: st.instruction.text, problem: st.problem?.text,
    };
    if (st.pose) { f.yaw = round1(st.pose.yawDeg); f.pitch = round1(st.pose.pitchRelDeg); f.roll = round1(st.pose.rollDeg); }
    if (quality) { f.sharp = Math.round(quality.sharpness); f.bright = Math.round(quality.brightness); }
    this.log.frames.push(f);
    if (this.log.frames.length > MAX_FRAMES) this.log.frames.shift();
  }

  /** Record newly captured / replaced views (call with the controller's current views). */
  views(views: CapturedView[]): void {
    for (const v of views) {
      const key = `${v.id}:${v.timestamp}`;
      if (this.seenViews.has(key)) continue;
      this.seenViews.add(key);
      this.log.captures.push({
        t: Math.round(performance.now() - this.t0), id: v.id,
        yaw: round1(v.yawDeg), pitch: round1(v.pitchDeg), roll: round1(v.rollDeg),
        sharpness: Math.round(v.sharpness), brightness: Math.round(v.brightness), w: v.image.width, h: v.image.height,
      });
    }
  }

  /** Detector frames per second over the last ~30 frames. */
  fps(): number {
    const ft = this.frameTimes;
    return ft.length < 2 ? 0 : ((ft.length - 1) * 1000) / (ft[ft.length - 1] - ft[0]);
  }

  end(result: ScanResult | null, reason: string, elapsedMs: number): void {
    this.log.outcome = { reason, views: result?.views.length ?? 0, frontalIndex: result?.frontalIndex ?? -1, elapsedMs: Math.round(elapsedMs) };
    this.log.fps = Math.round(this.fps() * 10) / 10;
    this.log.events = recentEvents();
    lastLog = this.log;
  }
}

let lastLog: ScanLog | null = null;
/** The most recent finished scan's log (kept in memory for export from the studio). */
export function getLastScanLog(): ScanLog | null { return lastLog; }

export function downloadScanLog(log: ScanLog): void {
  const blob = new Blob([JSON.stringify(log, null, 1)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `chom-scan-log-${log.startedAt.replace(/[:.]/g, '-')}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

const round1 = (v: number) => Math.round(v * 10) / 10;
