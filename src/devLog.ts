/**
 * DEV ONLY: send a line to the dev-phone server console (`npm run dev:phone`, HTTPS), so what happens on a real
 * phone can be read from the PC without touching the phone. A no-op in production builds and on plain http.
 */
export function devLog(msg: string): void {
  if (!import.meta.env.DEV || typeof location === 'undefined' || location.protocol !== 'https:') return;
  void fetch('/__dev/log', { method: 'POST', body: msg.slice(0, 280) }).catch(() => { /* not behind dev-phone */ });
}
