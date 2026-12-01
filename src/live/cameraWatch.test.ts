import { describe, expect, it } from 'vitest';
import { FRAME_STALL_MS, RESTART_COOLDOWN_MS, cameraLostAction, frameStalled } from './cameraWatch';

describe('camera loss', () => {
  it('a frame gap only counts while the page is visible', () => {
    expect(frameStalled(1000, 1000 + FRAME_STALL_MS - 1, true)).toBe(false);
    expect(frameStalled(1000, 1000 + FRAME_STALL_MS + 1, true)).toBe(true);
    expect(frameStalled(1000, 1000 + 60000, false)).toBe(false); // a backgrounded tab is not a frozen camera
  });
  it('restarts the camera at first, then at most once per cooldown', () => {
    expect(cameraLostAction(5000, null)).toBe('restart');
    expect(cameraLostAction(5000 + RESTART_COOLDOWN_MS - 1, 5000)).toBe('error');
    expect(cameraLostAction(5000 + RESTART_COOLDOWN_MS + 1, 5000)).toBe('restart');
  });
});
