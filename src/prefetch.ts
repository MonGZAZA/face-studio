/**
 * What the app may download before the user asks for it. The face tracker (14.7 MB engine + 3.8 MB model) and the studio chunks are
 * fetched while the welcome screen is read, so scanning and the studio start instantly - on a good connection. With Save-Data on, or on
 * a 2G / 3G connection, that is 18+ MB nobody asked for: the tracker then loads when a scan or a photo is actually started (ScanScreen
 * calls preloadDetector itself), and with Save-Data nothing is prefetched at all.
 */
export interface NetworkHint { saveData?: boolean; effectiveType?: string }

export function prefetchPolicy(conn: NetworkHint | undefined | null): { tracker: boolean; chunks: boolean; demo: boolean } {
  if (conn?.saveData) return { tracker: false, chunks: false, demo: false };
  if (conn?.effectiveType && /^(slow-2g|2g|3g)$/.test(conn.effectiveType)) return { tracker: false, chunks: true, demo: false };
  return { tracker: true, chunks: true, demo: true };
}

export function currentPrefetchPolicy(): ReturnType<typeof prefetchPolicy> {
  const conn = typeof navigator !== 'undefined' ? (navigator as unknown as { connection?: NetworkHint }).connection : undefined;
  return prefetchPolicy(conn);
}
