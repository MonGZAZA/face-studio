/**
 * Crash guard for optional work that loads a second vision model (the live mirror's hand/hair mask, the
 * post-scan profile fit). A freeze or crash cannot be caught from inside the page, so the guard writes
 * 'unfinished' BEFORE the work and 'ok' when it completes, on a normal close, or when the page is
 * hidden/closed (a frozen page cannot run those handlers). If the next run finds 'unfinished', the last
 * run never got there: the optional work is skipped (the app works without it). A skip, or a speed
 * switch-off, expires after a day so a one-off does not disable the feature for good. `?<param>=1` forces
 * it on, `?<param>=0` off. Storage that throws (private mode) means no memory: the work runs.
 */

/** What the guard remembers between runs. */
export type GuardState = 'unfinished' | 'ok' | 'off';

/** The few Storage methods the guard needs (so it can be tested without a browser). */
export interface GuardStorage { getItem(k: string): string | null; setItem(k: string, v: string): void }

export const GUARD_EXPIRY_MS = 24 * 3600 * 1000;

export function makeRunGuard(key: string, param: string, storage: GuardStorage | null, search = '', now: () => number = Date.now) {
  const get = (): GuardState | null => {
    try {
      const raw = storage?.getItem(key);
      if (!raw) return null;
      const [state, at] = raw.split('@');
      if ((state === 'unfinished' || state === 'off') && now() - Number(at || 0) > GUARD_EXPIRY_MS) return null; // try again
      return state as GuardState;
    } catch { return null; }
  };
  const set = (v: GuardState) => { try { storage?.setItem(key, `${v}@${now()}`); } catch { /* no memory */ } };
  return {
    allowed(): boolean {
      const q = new URLSearchParams(search).get(param);
      if (q === '0') return false;
      if (q === '1') return true;
      const st = get();
      return st !== 'unfinished' && st !== 'off';
    },
    begin(): void { set('unfinished'); },
    ok(): void { if (get() === 'unfinished') set('ok'); },
    off(): void { set('off'); },
    state: get,
  };
}

/** localStorage, or null when the browser denies it (private mode, blocked site data). */
export function safeLocalStorage(): GuardStorage | null {
  try { return window.localStorage; } catch { return null; }
}
