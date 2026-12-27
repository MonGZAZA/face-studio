/**
 * 3-frame temporal median landmark smoothing for live camera bursts (<= 180 ms).
 * Suppresses single-frame MediaPipe jitter and blink spikes without smearing head motion.
 */
import { MESH_VERTEX_COUNT } from '../core/types';

export interface TimedLandmarks {
  landmarks: Float32Array;
  timestampMs: number;
}

export const DEFAULT_BURST_WINDOW_MS = 180;
export const DEFAULT_BURST_FRAMES = 3;

function medianOf(values: number[]): number {
  const n = values.length;
  if (n === 1) return values[0];
  if (n === 2) return 0.5 * (values[0] + values[1]);
  // Fast branchless-ish median for n = 3 (most common burst size)
  if (n === 3) {
    const a = values[0], b = values[1], c = values[2];
    if (a <= b) return b <= c ? b : a <= c ? c : a;
    return a <= c ? a : b <= c ? c : b;
  }
  values.sort((x, y) => x - y);
  const mid = n >> 1;
  return (n & 1) === 1 ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
}

/**
 * Rolling temporal median buffer for MediaPipe landmarks (468 or 478 vertices).
 */
export class BurstMedianBuffer {
  private readonly maxFrames: number;
  private readonly windowMs: number;
  private readonly buffer: TimedLandmarks[] = [];

  constructor(maxFrames = DEFAULT_BURST_FRAMES, windowMs = DEFAULT_BURST_WINDOW_MS) {
    this.maxFrames = Math.max(1, maxFrames);
    this.windowMs = Math.max(1, windowMs);
  }

  /** Push a new frame and return the smoothed landmarks (or a copy if fewer than 2 fresh frames exist). */
  push(landmarks: Float32Array, timestampMs: number): Float32Array {
    // Drop frames older than windowMs relative to the newest timestamp
    while (this.buffer.length > 0 && timestampMs - this.buffer[0].timestampMs > this.windowMs) {
      this.buffer.shift();
    }
    this.buffer.push({ landmarks: new Float32Array(landmarks), timestampMs });
    while (this.buffer.length > this.maxFrames) {
      this.buffer.shift();
    }
    if (this.buffer.length === 1) {
      return new Float32Array(this.buffer[0].landmarks);
    }
    return temporalMedianLandmarks(this.buffer);
  }

  /** Current number of buffered frames. */
  get size(): number {
    return this.buffer.length;
  }

  /** Reset buffer (e.g. when face tracking is lost or capture target changes). */
  reset(): void {
    this.buffer.length = 0;
  }
}

/**
 * Compute element-wise temporal median across a short burst of landmark arrays.
 * Preserves array length (supports 468*3 or 478*3). Non-finite entries are ignored
 * unless every frame is non-finite for that coordinate.
 */
export function temporalMedianLandmarks(frames: readonly TimedLandmarks[]): Float32Array {
  if (frames.length === 0) return new Float32Array(MESH_VERTEX_COUNT * 3);
  const len = frames[0].landmarks.length;
  const out = new Float32Array(len);
  const scratch: number[] = [];
  for (let i = 0; i < len; i++) {
    scratch.length = 0;
    for (let f = 0; f < frames.length; f++) {
      const lm = frames[f].landmarks;
      if (i < lm.length && Number.isFinite(lm[i])) {
        scratch.push(lm[i]);
      }
    }
    out[i] = scratch.length > 0 ? medianOf(scratch) : 0;
  }
  return out;
}
