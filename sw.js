/* CHOM Face Studio service worker: makes the app work offline after the first visit.
 * - Face model + WASM + hashed build assets: cache-first (they never change for a given URL).
 * - Pages: network-first, falling back to the cached shell when offline.
 * Bump VERSION to drop old caches after a release.
 */
const VERSION = 'v1';
const CACHE = `chom-face-studio-${VERSION}`;
// Paths are relative to the worker's own scope, so the app works at the root of a host or under a sub-path (GitHub Pages: /face-studio/).
const SCOPE_URL = (self.registration && self.registration.scope) || self.location.href || self.location.origin + '/';
const BASE = new URL(SCOPE_URL).pathname.replace(/[^/]*$/, '');
const SHELL = ['', 'index.html', 'manifest.webmanifest', 'icon.svg', 'icon-192.png', 'icon-512.png', 'icon-maskable-512.png', 'apple-touch-icon.png'].map((p) => BASE + p);

self.addEventListener('install', (event) => {
  event.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k.startsWith('chom-face-studio-') && k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

const isImmutable = (url) =>
  ['models/', 'wasm/', 'assets/', 'demo/'].some((d) => url.pathname.startsWith(BASE + d));

// Only a real file is worth keeping: an error page, a redirect, or the SPA fallback (index.html served with 200 for a path that no longer exists,
// e.g. a chunk removed by a release) must never be stored under an asset URL, where cache-first would then serve it for good.
const cacheable = (res, asset) => res.ok && res.status === 200 && (!asset || !(res.headers.get('content-type') || '').toLowerCase().includes('text/html'));

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return; // fonts etc. go to the network as usual

  if (isImmutable(url)) {
    event.respondWith(
      caches.open(CACHE).then(async (cache) => {
        const hit = await cache.match(req);
        if (hit) return hit;
        const res = await fetch(req);
        if (cacheable(res, true)) cache.put(req, res.clone());
        return res;
      }),
    );
    return;
  }

  if (req.mode === 'navigate') {
    event.respondWith(
      // no-cache: always revalidate the page with the server (a cheap 304 when unchanged). GitHub Pages sends max-age=600, so without this a reload
      // within 10 minutes of a release would still show the previous build.
      fetch(req, { cache: 'no-cache' })
        .then((res) => { if (cacheable(res, false)) caches.open(CACHE).then((c) => c.put(BASE + 'index.html', res.clone())); return res; }) // an error page must not replace the offline shell
        .catch(() => caches.match(BASE + 'index.html')),
    );
  }
});
