import { describe, expect, it } from 'vitest';
import { CHUNK_RELOAD_GUARD_MS, allowChunkReload } from './chunkReload';

const mem = () => { const m = new Map<string, string>(); return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => { m.set(k, v); } }; };

describe('reload after a release removed a lazy file', () => {
  it('reloads once, then not again within the guard time (no reload loop), then again later', () => {
    const s = mem();
    expect(allowChunkReload(s, 1_000_000)).toBe(true);
    expect(allowChunkReload(s, 1_000_000 + 5_000)).toBe(false);
    expect(allowChunkReload(s, 1_000_000 + CHUNK_RELOAD_GUARD_MS - 1)).toBe(false);
    expect(allowChunkReload(s, 1_000_000 + CHUNK_RELOAD_GUARD_MS + 1)).toBe(true);
  });
  it('never reloads when storage is missing, blocked or broken', () => {
    expect(allowChunkReload(null, 1)).toBe(false);
    expect(allowChunkReload({ getItem: () => { throw new Error('blocked'); }, setItem: () => {} }, 1)).toBe(false);
    expect(allowChunkReload({ getItem: () => 'junk', setItem: () => {} }, 5)).toBe(true);
  });
});
