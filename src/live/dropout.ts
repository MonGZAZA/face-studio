/**
 * What the live loop does when the tracker returns no face for a while, in TIME rather than frames (it used to count 4 frames to hold the last picture
 * and 5 to restart the smoothers: 67 ms / 83 ms on a 60 fps webcam, 267 / 333 ms on a 15 fps one, and 20 / 25 ms on a 200 fps...). Pure, unit-tested;
 * docs/RESEARCH_NOTES.md, note 51.
 */

/** A face lost for no longer than this keeps showing the last good warp and health instead of flashing the unedited face. */
export const HOLD_MS = 130;
/** A face back after longer than this restarts the smoothers (it must not glide in from where it was). */
export const RESET_AFTER_MS = 170;

/** `missedFrames` consecutive frames without a face, `lostMs` since the last good one. At least one frame is always held, however slow the camera. */
export function holdLastWarp(missedFrames: number, lostMs: number): boolean {
  return missedFrames <= 1 || lostMs <= HOLD_MS;
}

/** True when a face has just come back after a loss long enough that the filters' state is stale. */
export function resetOnReturn(missedFrames: number, lostMs: number): boolean {
  return missedFrames > 1 && lostMs > RESET_AFTER_MS;
}
