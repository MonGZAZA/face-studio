/**
 * Privacy-safe product analytics hooks.
 *
 * Nothing leaves the device by default: events go to an in-memory ring buffer (and the console in
 * development). A host app can attach a sink with `setAnalyticsSink(fn)`, e.g. to forward to its
 * own backend after consent. Events carry only coarse, non-identifying properties: never images,
 * landmarks, face measurements or free text.
 */
export type AnalyticsEvent =
  | 'app_open'
  | 'scan_start' | 'scan_complete' | 'scan_cancel' | 'scan_error'
  | 'photo_upload' | 'photo_no_face' | 'sample_open'
  | 'reconstruct_done' | 'reconstruct_error'
  | 'studio_open' | 'feature_select' | 'edit_commit' | 'sculpt' | 'look_apply' | 'skin_auto' | 'heal'
  | 'compare' | 'split' | 'share' | 'look_save' | 'procedure_view' | 'consent' | 'hair_scan';

export type AnalyticsProps = Record<string, string | number | boolean>;
export interface AnalyticsRecord { event: AnalyticsEvent; props: AnalyticsProps; t: number }

type Sink = (r: AnalyticsRecord) => void;

const MAX = 200;
const buffer: AnalyticsRecord[] = [];
let sink: Sink | null = null;

export function track(event: AnalyticsEvent, props: AnalyticsProps = {}): void {
  const r: AnalyticsRecord = { event, props, t: Date.now() };
  buffer.push(r);
  if (buffer.length > MAX) buffer.shift();
  try { sink?.(r); } catch { /* a broken sink must never break the app */ }
  if (import.meta.env?.DEV) console.debug('[analytics]', event, props);
}

export function setAnalyticsSink(fn: Sink | null): void { sink = fn; }

/** Snapshot of recent events (for the debug panel / log export). */
export function recentEvents(): AnalyticsRecord[] { return buffer.slice(); }
