/**
 * A tab that stayed open across a release asks for lazy files (studio, scan, live mirror) whose hashed names no longer exist on the host.
 * Vite fires `vite:preloadError` for that; the page then reloads once to pick up the new build instead of showing a dead end
 * ("Back to start" cannot fix a missing file). A guard stops reload loops when the host itself is down.
 */
const KEY = 'chom.chunkReloadAt';
export const CHUNK_RELOAD_GUARD_MS = 60_000;

interface Store { getItem(k: string): string | null; setItem(k: string, v: string): void }

/** True when a reload is allowed now (and records it): at most one per minute per tab. Storage trouble means "do not reload". */
export function allowChunkReload(store: Store | null | undefined, now: number): boolean {
  try {
    if (!store) return false;
    const last = Number(store.getItem(KEY) ?? 0);
    if (Number.isFinite(last) && last > 0 && now - last < CHUNK_RELOAD_GUARD_MS) return false;
    store.setItem(KEY, String(now));
    return true;
  } catch { return false; }
}

/** Installs the listener (call once at start-up). */
export function installChunkReload(): void {
  window.addEventListener('vite:preloadError', (e) => {
    let store: Storage | null = null;
    try { store = window.sessionStorage; } catch { /* blocked */ }
    if (allowChunkReload(store, Date.now())) { e.preventDefault(); window.location.reload(); }
  });
}
