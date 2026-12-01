import { describe, expect, it } from 'vitest';
import { prefetchPolicy } from './prefetch';

describe('prefetch policy', () => {
  it('prefetches everything on a normal connection or when the browser cannot say', () => {
    expect(prefetchPolicy(undefined)).toEqual({ tracker: true, chunks: true, demo: true });
    expect(prefetchPolicy({ effectiveType: '4g' })).toEqual({ tracker: true, chunks: true, demo: true });
    expect(prefetchPolicy({ saveData: false, effectiveType: '4g' })).toEqual({ tracker: true, chunks: true, demo: true });
  });
  it('keeps the 18 MB face tracker for when it is needed on 2G / 3G, and prefetches nothing with Save-Data', () => {
    for (const t of ['slow-2g', '2g', '3g']) expect(prefetchPolicy({ effectiveType: t })).toEqual({ tracker: false, chunks: true, demo: false });
    expect(prefetchPolicy({ saveData: true, effectiveType: '4g' })).toEqual({ tracker: false, chunks: false, demo: false });
  });
});
