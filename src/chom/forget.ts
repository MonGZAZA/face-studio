/**
 * "Delete my data": removes everything this app saved in the browser (consent record, saved looks, camera profile, preferences, tour state).
 * Withdrawing consent has to be as easy as giving it (Thai PDPA section 19), so this is one tap on the welcome screen. Faces and scans are never
 * stored, only held in memory while the page is open, so there is nothing else to delete; a reload clears the memory too.
 */
export const APP_KEY_PREFIX = 'chom.';

interface KeyStore { length: number; key(i: number): string | null; removeItem(k: string): void }

/** Removes every key of the app from a storage; returns how many were removed. Never throws (blocked storage counts as nothing saved). */
export function forgetAll(...stores: (KeyStore | null | undefined)[]): number {
  let removed = 0;
  for (const s of stores) {
    if (!s) continue;
    try {
      const keys: string[] = [];
      for (let i = 0; i < s.length; i++) { const k = s.key(i); if (k && k.startsWith(APP_KEY_PREFIX)) keys.push(k); }
      for (const k of keys) { s.removeItem(k); removed++; }
    } catch { /* storage blocked: nothing was saved */ }
  }
  return removed;
}

/** The browser's own storages (either can be missing or blocked). */
export function forgetEverythingSaved(): number {
  const get = (f: () => Storage): Storage | null => { try { return f(); } catch { return null; } };
  return forgetAll(get(() => window.localStorage), get(() => window.sessionStorage));
}
