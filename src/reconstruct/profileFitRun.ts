/**
 * Runs the post-scan profile fit as OPTIONAL work with a safety net (pure apart from the injected pieces, so it is
 * unit-tested): crash guard, time limit, and a clear difference between "nothing to do" and "went wrong".
 *
 *  - guard says skip (the last run never finished / was too slow, or ?profileFit=0): skip, model untouched;
 *  - nothing to fit (no side views, e.g. a partial scan): fine, NOT a failure, the guard is left alone;
 *  - finished: store the stats, guard ok;
 *  - failed (null / throws) or too slow: model untouched, guard off for a day.
 */
import type { FaceModel } from '../core/types';
import type { ProfileFitStats } from './profileRefine';

export interface FitGuard { allowed(): boolean; begin(): void; ok(): void; off(): void }

export type ProfileFitOutcome = 'skipped' | 'fitted' | 'nothing-to-fit' | 'failed' | 'timeout';

export async function runProfileFit(
  model: FaceModel,
  fit: (m: FaceModel, signal?: AbortSignal) => Promise<ProfileFitStats | null>,
  guard: FitGuard,
  limitMs: number,
  log: (msg: string, err?: unknown) => void = () => {},
): Promise<ProfileFitOutcome> {
  if (!guard.allowed()) return 'skipped';
  guard.begin();
  const TIMEOUT = Symbol('timeout');
  let timer: ReturnType<typeof setTimeout> | undefined;
  const abort = new AbortController();
  try {
    const r = await Promise.race([
      fit(model, abort.signal),
      new Promise<typeof TIMEOUT>((resolve) => { timer = setTimeout(() => resolve(TIMEOUT), limitMs); }),
    ]);
    // Told to stop: a fit that finishes later must not change a model the studio has already been built from.
    if (r === TIMEOUT) { abort.abort(); guard.off(); log('[profile] skipped: too slow'); return 'timeout'; }
    if (r === null) { guard.off(); log('[profile] skipped: unavailable'); return 'failed'; }
    model.stats.profileFit = r;
    guard.ok();
    return r.views > 0 ? 'fitted' : 'nothing-to-fit';
  } catch (err) {
    guard.off(); log('[profile] skipped', err);
    return 'failed';
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}
