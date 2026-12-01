import { describe, expect, it } from 'vitest';
import type { FaceModel } from '../core/types';
import { makeRunGuard } from '../runGuard';
import { runProfileFit } from './profileFitRun';

const memory = () => { const m = new Map<string, string>(); return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) }; };
const model = () => ({ stats: { viewsUsed: 10, yawRangeDeg: [-50, 50], meanResidualCm: 0.1 } }) as unknown as FaceModel;
const guardOn = (st = memory(), search = '') => makeRunGuard('chom.profileFit', 'profileFit', st, search);

describe('post-scan profile fit, run safely', () => {
  it('stores the stats and marks the guard ok when the fit finishes', async () => {
    const st = memory(), m = model();
    expect(await runProfileFit(m, async () => ({ views: 3, maxCorrectionMm: 1.2 }), guardOn(st), 1000)).toBe('fitted');
    expect(m.stats.profileFit).toEqual({ views: 3, maxCorrectionMm: 1.2 });
    expect(guardOn(st).state()).toBe('ok');
  });

  it('a partial scan with no side views is "nothing to fit", NOT a failure: the guard is not switched off', async () => {
    const st = memory(), m = model();
    expect(await runProfileFit(m, async () => ({ views: 0, maxCorrectionMm: 0 }), guardOn(st), 1000)).toBe('nothing-to-fit');
    expect(guardOn(st).state()).toBe('ok');
    expect(guardOn(st).allowed()).toBe(true); // the next, full scan still gets its profile fit
  });

  it('too slow: the model is used as it is, and the guard skips the fit next time', async () => {
    const st = memory(), m = model();
    expect(await runProfileFit(m, () => new Promise(() => { /* never settles */ }), guardOn(st), 30)).toBe('timeout');
    expect(m.stats.profileFit).toBeUndefined();
    expect(guardOn(st).allowed()).toBe(false);
  });

  it('failure (null or exception) leaves the model alone and turns the fit off for a while', async () => {
    for (const fit of [async () => null, async () => { throw new Error('segmenter failed to load'); }]) {
      const st = memory(), m = model();
      expect(await runProfileFit(m, fit, guardOn(st), 1000)).toBe('failed');
      expect(m.stats.profileFit).toBeUndefined();
      expect(guardOn(st).allowed()).toBe(false);
    }
  });

  it('is skipped without running anything when the guard says no, and ?profileFit=1 forces it', async () => {
    const st = memory(); guardOn(st).begin(); // the previous run never finished
    let ran = 0;
    const fit = async () => { ran++; return { views: 2, maxCorrectionMm: 0.5 }; };
    expect(await runProfileFit(model(), fit, guardOn(st), 1000)).toBe('skipped');
    expect(ran).toBe(0);
    expect(await runProfileFit(model(), fit, guardOn(st, '?profileFit=1'), 1000)).toBe('fitted');
    expect(ran).toBe(1);
    expect(await runProfileFit(model(), fit, guardOn(memory(), '?profileFit=0'), 1000)).toBe('skipped');
  });
});
