import { describe, expect, it } from 'vitest';
import { CAPTURE_REGIONS, suggestNextCapture, type CaptureFrame } from '../captureGuidance';

function frame(yawDeg: number, pitchDeg: number, visibility = 0.8): CaptureFrame {
  const yaw = (yawDeg * Math.PI) / 180;
  const pitch = (pitchDeg * Math.PI) / 180;
  return {
    yawDeg,
    pitchDeg,
    rayDirection: [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)],
    regionVisibility: Array(CAPTURE_REGIONS.length).fill(visibility),
  };
}

describe('suggestNextCapture', () => {
  it('recommends a missing oblique side for clustered frontal captures', () => {
    const result = suggestNextCapture([frame(-4, 0), frame(0, 2), frame(3, -1), frame(5, 1)]);
    expect(['turn_left_30', 'turn_right_30']).toContain(result.pose);
    expect(result.regionConfidence).toHaveLength(8);
    expect(result.instruction).toMatch(/Turn your face/);
  });

  it('returns high ray-and-visibility confidence for four fully visible observations', () => {
    const result = suggestNextCapture([frame(-30, 0, 1), frame(-10, 0, 1), frame(10, 0, 1), frame(30, 0, 1)]);
    expect(result.regionConfidence).toHaveLength(8);
    expect(result.regionConfidence.every((value) => value > 0.95)).toBe(true);
  });

  it('uses optional per-pose regional utility predictions', () => {
    const result = suggestNextCapture([frame(-4, 0), frame(0, 2), frame(3, -1), frame(5, 1)], {
      candidateRegionalUtility: { chin_up_15: Array(CAPTURE_REGIONS.length).fill(8) },
    });
    expect(result.pose).toBe('chin_up_15');
  });

  it('downweights degraded views and gives a distance and quality repair prompt', () => {
    const frames = [frame(-4, 0), frame(0, 2), {
      ...frame(22, 0),
      quality: { sharpness: 0.2, occlusionFree: 1, perspectiveQuality: 0.25, distanceCm: 24 },
    }, frame(5, 1)];
    const result = suggestNextCapture(frames);
    expect(result.regionConfidence.every((value) => value < 0.95)).toBe(true);
    expect(result.instruction).toMatch(/40 cm/);
    expect(result.instruction).toMatch(/previous right view was blurry and foreshortened/);
  });

  it('rejects a frame count or region shape that cannot be scored', () => {
    expect(() => suggestNextCapture([frame(0, 0)])).toThrow(/four captured frames/);
    expect(() => suggestNextCapture(Array.from({ length: 4 }, () => ({ ...frame(0, 0), regionVisibility: [] })))).toThrow(/region visibility/);
    expect(() => suggestNextCapture(Array.from({ length: 4 }, () => ({ ...frame(0, 0), rayDirection: [0, 0, 0] })))).toThrow(/ray direction/);
    expect(() => suggestNextCapture(Array.from({ length: 4 }, () => frame(0, 0)), { candidateRegionalUtility: { turn_left_30: [] } })).toThrow(/Utility/);
  });

  it('scores four frames below the 2 ms per-call budget', () => {
    const frames = [frame(-12, 1), frame(-4, 0), frame(3, -1), frame(10, 1)];
    for (let i = 0; i < 100; i += 1) suggestNextCapture(frames);
    const iterations = 2_000;
    const start = performance.now();
    for (let i = 0; i < iterations; i += 1) suggestNextCapture(frames);
    const averageMs = (performance.now() - start) / iterations;
    expect(averageMs).toBeLessThan(2);
  });
});
