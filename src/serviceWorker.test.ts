/**
 * public/sw.js run in a sandbox with a fake cache and fetch: what it keeps for offline use, and what it must never keep
 * (docs/RESEARCH_NOTES.md, note 54).
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { runInNewContext } from 'node:vm';
import { describe, expect, it } from 'vitest';

type Res = { ok: boolean; status: number; headers: { get: (k: string) => string | null }; clone: () => Res; tag: string };
const res = (tag: string, status = 200, type = 'application/octet-stream'): Res => ({ ok: status >= 200 && status < 300, status, headers: { get: (k) => (k.toLowerCase() === 'content-type' ? type : null) }, clone() { return this; }, tag });

function boot(network: (url: string) => Res | Promise<Res>, scope?: string) {
  const store = new Map<string, Res>();
  const inits: ({ cache?: string } | undefined)[] = [];
  const listeners: Record<string, (e: unknown) => void> = {};
  const cache = {
    match: async (r: string | { url: string }) => store.get(typeof r === 'string' ? r : r.url),
    put: async (r: string | { url: string }, v: Res) => { store.set(typeof r === 'string' ? r : r.url, v); },
    addAll: async () => {},
  };
  const caches = { open: async () => cache, match: async (r: string) => store.get(r), keys: async () => [], delete: async () => true };
  const self = { location: { origin: 'https://x.test' }, registration: scope ? { scope } : undefined, addEventListener: (n: string, f: (e: unknown) => void) => { listeners[n] = f; }, skipWaiting: () => {}, clients: { claim: () => {} } };
  runInNewContext(readFileSync(join(__dirname, '..', 'public', 'sw.js'), 'utf8'), { self, caches, fetch: async (r: { url: string }, init?: { cache?: string }) => { inits.push(init); return network(r.url); }, URL, Promise });
  const fetchEvent = async (url: string, mode = 'no-cors') => {
    let p: Promise<Res> | undefined;
    listeners.fetch({ request: { method: 'GET', url, mode }, respondWith: (x: Promise<Res>) => { p = x; } });
    const out = await p; await new Promise((r) => setTimeout(r, 5)); return out;
  };
  return { store, fetchEvent, inits };
}

describe('service worker caching', () => {
  it('works under a sub-path (GitHub Pages): caches the sub-path assets, not same-origin files of other apps', async () => {
    const sw = boot((u) => res(u), 'https://x.test/face-studio/');
    await sw.fetchEvent('https://x.test/face-studio/models/a.task');
    expect(sw.store.has('https://x.test/face-studio/models/a.task')).toBe(true);
    await sw.fetchEvent('https://x.test/other-app/models/b.task');
    expect(sw.store.has('https://x.test/other-app/models/b.task')).toBe(false);
  });
  it('keeps real model, wasm, chunk and demo files, and serves them from the cache afterwards', async () => {
    let hits = 0; const sw = boot((u) => { hits++; return res(u); });
    for (const p of ['/models/a.task', '/wasm/a.wasm', '/assets/a-1.js', '/demo/demo-face-1.jpg']) {
      await sw.fetchEvent('https://x.test' + p); await sw.fetchEvent('https://x.test' + p);
      expect(sw.store.has('https://x.test' + p)).toBe(true);
    }
    expect(hits).toBe(4); // each file went to the network once only
  });
  it('never stores an error, a redirect or the SPA fallback page under an asset URL', async () => {
    const sw = boot((u) => (u.endsWith('/404.js') ? res(u, 404) : u.endsWith('/gone.js') ? res(u, 200, 'text/html; charset=utf-8') : res(u, 206)));
    await sw.fetchEvent('https://x.test/assets/404.js'); await sw.fetchEvent('https://x.test/assets/gone.js'); await sw.fetchEvent('https://x.test/models/part.task');
    expect(sw.store.size).toBe(0);
  });
  it('an error page does not replace the offline shell, a good page does', async () => {
    let status = 200; const sw = boot((u) => res(u, status, 'text/html'));
    await sw.fetchEvent('https://x.test/?a=1', 'navigate'); expect(sw.store.get('/index.html')?.status).toBe(200);
    status = 500; await sw.fetchEvent('https://x.test/?a=2', 'navigate'); expect(sw.store.get('/index.html')?.status).toBe(200);
  });
  it('page loads always revalidate with the server (GitHub Pages sends max-age=600; note 93)', async () => {
    const sw = boot((u) => res(u, 200, 'text/html'));
    await sw.fetchEvent('https://x.test/', 'navigate');
    expect(sw.inits.at(-1)?.cache).toBe('no-cache');
  });
  it('ignores other origins (fonts go to the network)', async () => {
    const sw = boot((u) => res(u));
    expect(await sw.fetchEvent('https://fonts.gstatic.com/s/mitr.woff2')).toBeUndefined();
    expect(sw.store.size).toBe(0);
  });
});
