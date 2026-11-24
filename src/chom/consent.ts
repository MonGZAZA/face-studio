/**
 * Consent for processing face (biometric) data, asked once before the first scan or photo.
 * Stored on the device with the policy version, so a changed policy asks again.
 * Under Thai PDPA, face data used for this purpose is sensitive personal data: explicit consent is
 * needed, and the copy and flow must be reviewed by CHOM's DPO / legal team before launch.
 */
const KEY = 'chom.consent';
export const CONSENT_VERSION = '2026-11-v1';

export interface ConsentRecord { version: string; acceptedAt: string }

export function hasConsent(): boolean {
  try {
    const r = JSON.parse(localStorage.getItem(KEY) ?? 'null') as ConsentRecord | null;
    return r?.version === CONSENT_VERSION;
  } catch {
    return false;
  }
}

export function recordConsent(): void {
  try {
    localStorage.setItem(KEY, JSON.stringify({ version: CONSENT_VERSION, acceptedAt: new Date().toISOString() } satisfies ConsentRecord));
  } catch { /* private mode: ask again next time */ }
}

export function withdrawConsent(): void {
  try { localStorage.removeItem(KEY); } catch { /* ignore */ }
}
