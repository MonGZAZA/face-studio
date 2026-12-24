import { describe, expect, it } from 'vitest';
import type { CapturedView } from '../core/types';
import { selectCaptureRouterViews } from './captureRouterSelection';

function view(yawDeg: number, geometryOnly = false): CapturedView {
  return {
    id: `${yawDeg}-${geometryOnly}`,
    image: { width: 8, height: 8, data: new Uint8ClampedArray(8 * 8 * 4) },
    landmarks: new Float32Array(478 * 3),
    transform: new Float32Array(16),
    yawDeg, pitchDeg: 0, rollDeg: 0, sharpness: 1, brightness: 128, timestamp: 0,
    geometryOnly,
  };
}

describe('selectCaptureRouterViews', () => {
  it('maps a complete live scan to frontal, mid-yaw, and far-yaw frames', () => {
    const result = selectCaptureRouterViews([
      view(0), view(11), view(19), view(27.5), view(40), view(58),
      view(-11), view(-19), view(-27.5), view(-40), view(-58),
      view(0, true), view(60, true),
    ]);
    expect(result.ok).toBe(true);
    if (result.ok) expect(result.views.map((item) => item.yawDeg)).toEqual([-58, -40, 0, 40, 58]);
  });

  it('rejects a short scan that cannot cover both trained yaw ranges', () => {
    const result = selectCaptureRouterViews([view(0), view(11), view(19), view(-11), view(-19)]);
    expect(result).toEqual({ ok: false, reason: 'insufficient-yaw-span' });
  });

  it('accepts the measured lower yaw spread when a frontal index is supplied', () => {
    const input = [view(11), view(14), view(30), view(-14), view(-30)];
    const result = selectCaptureRouterViews(input, 0);
    expect(result.ok).toBe(true);
    if (result.ok) expect(result.views.map((item) => item.yawDeg)).toEqual([-30, -14, 11, 14, 30]);
  });

  it('rejects a scan with a missing side instead of fabricating a route input', () => {
    const result = selectCaptureRouterViews([view(0), view(19), view(40), view(-40)]);
    expect(result).toEqual({ ok: false, reason: 'missing-side-views' });
  });
});
