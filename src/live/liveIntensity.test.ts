/**
 * Live mirror intensity (note 90): the mirror can show the plan stronger than planned so a small plan is visible on a phone. 'real' must be
 * the plan itself, the others scale only the shape change, the choice survives a reload, and an empty plan is recognised.
 */
import { describe, expect, it } from 'vitest';
import { LIVE_INTENSITY, loadIntensity, planSize, scaleEdit } from './LiveMirror';

describe('live mirror intensity', () => {
  const base = new Float32Array([0, 0, 0, 1, 1, 1]);
  const edited = new Float32Array([0.1, 0, 0, 1, 1.2, 1]);

  it('real is the plan itself; clear and strong scale the change, not the face', () => {
    expect(scaleEdit(base, edited, LIVE_INTENSITY.real)).toBe(edited);
    const s = scaleEdit(base, edited, LIVE_INTENSITY.strong);
    expect(s[0]).toBeCloseTo(0.22, 6);
    expect(s[4]).toBeCloseTo(1.44, 6);
    expect(s[3]).toBe(1); // unchanged vertices stay put
    expect(LIVE_INTENSITY.real).toBeLessThan(LIVE_INTENSITY.clear);
    expect(LIVE_INTENSITY.clear).toBeLessThan(LIVE_INTENSITY.strong);
  });

  it('remembers the choice; defaults to clear; ignores junk', () => {
    expect(loadIntensity({ get: () => null })).toBe('clear');
    expect(loadIntensity({ get: () => 'real' })).toBe('real');
    expect(loadIntensity({ get: () => 'strong' })).toBe('strong');
    expect(loadIntensity({ get: () => 'huge' })).toBe('clear');
  });

  it('an untouched plan has size ~0, a real one does not', () => {
    expect(planSize(base, base)).toBe(0);
    expect(planSize(base, edited)).toBeCloseTo(0.2, 6);
  });
});
