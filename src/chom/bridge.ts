/**
 * Hand-off from the studio to the CHOM website (contract: docs/face-studio-integration.md, v1).
 *
 *  - Embedded (iframe on /scan) or opened from the website (popup): post a `chom:look` message to the
 *    parent / opener, targeting ONLY the configured CHOM origin, and wait for `chom:look:ack` from it.
 *  - Standalone: open `<chom>/plan?from=studio&procedures=...` (procedure ids only, no face data).
 *
 * The message carries `consent: true` only after the user explicitly agreed in the studio to send the
 * look (preview image + slider values) to their CHOM account.
 */
import type { EditParams } from '../core/types';

/** CHOM website origin (env VITE_CHOM_WEB_ORIGIN, e.g. https://chom.co.th). Dev default: the Next.js app on :3000. */
export const CHOM_ORIGIN: string = (() => {
  const raw = (import.meta.env?.VITE_CHOM_WEB_ORIGIN as string | undefined) || 'http://localhost:3000';
  try { return new URL(raw).origin; } catch { return 'http://localhost:3000'; }
})();

export interface StudioLookMessage {
  type: 'chom:look';
  version: 1;
  procedures: string[];
  controls?: Record<string, number>;
  thumbnail?: string;
  note?: string;
  lookId?: string;
  consent: true;
}

export interface StudioLookAck { type: 'chom:look:ack'; version: 1; lookId?: string; blueprintId: string; procedures: string[] }

const MAX_PROCEDURES = 12, MAX_CONTROLS = 80, MAX_THUMB = 600_000, MAX_NOTE = 200, MAX_URL_PROCEDURES = 8;

/** Builds a contract-valid message (limits applied). Returns null when there is nothing to send. */
export function buildLookMessage(input: {
  procedures: string[]; controls: EditParams; thumbnail?: string; note?: string; lookId?: string;
}): StudioLookMessage | null {
  const procedures = [...new Set(input.procedures)].slice(0, MAX_PROCEDURES);
  if (procedures.length === 0) return null;
  const controls: Record<string, number> = {};
  for (const [k, v] of Object.entries(input.controls)) {
    if (!/^[a-z]+\.[A-Za-z]+$/.test(k) || !Number.isFinite(v) || Math.abs(v) < 0.005) continue;
    if (Object.keys(controls).length >= MAX_CONTROLS) break;
    controls[k] = Math.max(-1, Math.min(1, Math.round(v * 1000) / 1000));
  }
  const msg: StudioLookMessage = { type: 'chom:look', version: 1, consent: true, procedures };
  if (Object.keys(controls).length) msg.controls = controls;
  if (input.thumbnail && /^data:image\/(png|jpeg|webp);base64,/.test(input.thumbnail) && input.thumbnail.length <= MAX_THUMB) msg.thumbnail = input.thumbnail;
  if (input.note) msg.note = input.note.slice(0, MAX_NOTE);
  if (input.lookId) msg.lookId = input.lookId;
  return msg;
}

/** The website window to talk to: the embedding page, or the page that opened this tab. */
export function chomTarget(): Window | null {
  try {
    if (window.parent && window.parent !== window) return window.parent;
    if (window.opener && !window.opener.closed) return window.opener as Window;
  } catch { /* cross-origin access to .closed can throw: treat as unavailable */ }
  return null;
}

/** Posts the look and resolves with the website's acknowledgement (null on timeout). */
export function sendLookToChom(msg: StudioLookMessage, target: Window, timeoutMs = 8000): Promise<StudioLookAck | null> {
  return new Promise((resolve) => {
    const onMsg = (e: MessageEvent) => {
      if (e.origin !== CHOM_ORIGIN) return; // only trust the configured website
      const d = e.data as Partial<StudioLookAck> | null;
      if (!d || d.type !== 'chom:look:ack' || d.version !== 1) return;
      if (msg.lookId && d.lookId && d.lookId !== msg.lookId) return;
      cleanup();
      resolve(d as StudioLookAck);
    };
    const timer = window.setTimeout(() => { cleanup(); resolve(null); }, timeoutMs);
    const cleanup = () => { window.clearTimeout(timer); window.removeEventListener('message', onMsg); };
    window.addEventListener('message', onMsg);
    target.postMessage(msg, CHOM_ORIGIN);
  });
}

/** Standalone hand-off: the website's plan builder prefilled with procedure ids (no face data in the URL). */
export function chomPlanUrl(procedures: string[]): string {
  const ids = [...new Set(procedures)].slice(0, MAX_URL_PROCEDURES).map(encodeURIComponent).join(',');
  return `${CHOM_ORIGIN}/plan?from=studio&procedures=${ids}`;
}
