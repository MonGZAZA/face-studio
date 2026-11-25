/**
 * DEV ONLY (never in production builds): hand a reconstructed FaceModel from the phone to the dev PC so
 * problems seen on a real scan can be reproduced on the desktop. Works only with `npm run dev:phone`,
 * whose local proxy stores the upload under face-studio/.dev-captures/ (git-ignored). Nothing leaves
 * the local network. Open `/?devModel=latest` on the PC to load the latest capture into the studio.
 */
import type { FaceModel } from './core/types';

type Json = Record<string, unknown>;

function b64(a: ArrayBufferView): string {
  const u = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  let s = '';
  for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000));
  return btoa(s);
}
function unb64(s: string): Uint8Array {
  const bin = atob(s);
  const u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return u;
}
const enc = (v: unknown): unknown => {
  if (v instanceof Float32Array) return { $f32: b64(v) };
  if (v instanceof Uint16Array) return { $u16: b64(v) };
  if (v instanceof Uint8ClampedArray) return { $u8c: b64(v) };
  if (v instanceof Uint8Array) return { $u8: b64(v) };
  if (Array.isArray(v)) return v.map(enc);
  if (v && typeof v === 'object') { const o: Json = {}; for (const [k, x] of Object.entries(v)) o[k] = enc(x); return o; }
  return v;
};
const dec = (v: unknown): unknown => {
  if (Array.isArray(v)) return v.map(dec);
  if (v && typeof v === 'object') {
    const o = v as Json;
    if (typeof o.$f32 === 'string') { const u = unb64(o.$f32); return new Float32Array(u.buffer, 0, u.byteLength / 4); }
    if (typeof o.$u16 === 'string') { const u = unb64(o.$u16); return new Uint16Array(u.buffer, 0, u.byteLength / 2); }
    if (typeof o.$u8c === 'string') return new Uint8ClampedArray(unb64(o.$u8c).buffer);
    if (typeof o.$u8 === 'string') return unb64(o.$u8);
    const out: Json = {};
    for (const [k, x] of Object.entries(o)) out[k] = dec(x);
    return out;
  }
  return v;
};

/** Phone side: send the model to the dev proxy (silently ignored when not running dev:phone). */
export function uploadDevModel(model: FaceModel): void {
  if (!import.meta.env.DEV || location.protocol !== 'https:') return;
  void fetch('/__dev/model', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(enc(model)) })
    .catch(() => { /* not running behind dev-phone: fine */ });
}

/** PC side: `?devModel=latest` loads the latest uploaded model. */
export async function loadDevModel(): Promise<FaceModel | null> {
  if (!import.meta.env.DEV) return null;
  const which = new URLSearchParams(location.search).get('devModel');
  if (!which) return null;
  const res = await fetch(`/__dev/model/${encodeURIComponent(which)}`);
  if (!res.ok) throw new Error(`dev model: HTTP ${res.status}`);
  return dec(await res.json()) as FaceModel;
}

/**
 * Phone side: the scan's raw landmarks per view (no images; a few KB per frame) so fusion settings can be
 * compared on real data on the PC (re-run fuseShape on these observations).
 */
export function uploadDevScan(scan: import('./core/types').ScanResult): void {
  if (!import.meta.env.DEV || location.protocol !== 'https:') return;
  const log = (msg: string) => void fetch('/__dev/log', { method: 'POST', body: msg }).catch(() => {});
  try {
  const views = scan.views.map((v) => ({
    landmarks: v.landmarks, transform: v.transform, width: v.image.width, height: v.image.height,
    yawDeg: v.yawDeg, pitchDeg: v.pitchDeg, sharpness: v.sharpness,
  }));
  void fetch('/__dev/scan', { method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify(enc({ kind: 'scan-landmarks', source: scan.source, frontalIndex: scan.frontalIndex, views })) })
    .then((r) => log(`scan upload: ${views.length} views -> HTTP ${r.status}`))
    .catch((e) => log(`scan upload failed: ${String(e)}`));
  } catch (e) { log(`scan upload error: ${String(e)}`); }
}
