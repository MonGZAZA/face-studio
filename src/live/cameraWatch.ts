/** Camera loss handling for the live mirror (pure, unit-tested; docs/RESEARCH_NOTES.md, note 46). */

/** No new camera frame for this long while the page is visible means the camera is frozen or gone (a normal webcam never pauses this long). */
export const FRAME_STALL_MS = 4000;
/** An automatic restart is only tried if the previous one was longer ago than this: a camera that dies again at once gets the error card. */
export const RESTART_COOLDOWN_MS = 15000;

/** True when the live loop has been fed no new camera frame for FRAME_STALL_MS although the page is visible and the video is meant to play. */
export function frameStalled(lastNewFrameAt: number, now: number, pageVisible: boolean, limitMs = FRAME_STALL_MS): boolean {
  return pageVisible && now - lastNewFrameAt > limitMs;
}

/** What to do when the camera track ended or froze: reopen it once in a while, otherwise show the "Try again" card. */
export function cameraLostAction(now: number, lastRestartAt: number | null, cooldownMs = RESTART_COOLDOWN_MS): 'restart' | 'error' {
  return lastRestartAt === null || now - lastRestartAt > cooldownMs ? 'restart' : 'error';
}
