import { describe, expect, it } from 'vitest';
import { forgetAll } from './forget';

function fakeStorage(init: Record<string, string>) {
  const m = new Map(Object.entries(init));
  return { get length() { return m.size; }, key: (i: number) => [...m.keys()][i] ?? null, removeItem: (k: string) => { m.delete(k); }, has: (k: string) => m.has(k), size: () => m.size };
}

describe('delete my data', () => {
  it('removes every chom.* key (consent, looks, camera profile, preferences) and nothing else', () => {
    const s = fakeStorage({ 'chom.consent': '1', 'chom.looks.v1': '[]', 'chom.cameraProfile': '{}', 'chom.liveIntensity': 'clear', 'chom.lang': 'th', 'other.app': 'keep', theme: 'dark' });
    expect(forgetAll(s)).toBe(5);
    expect(s.has('other.app')).toBe(true); expect(s.has('theme')).toBe(true); expect(s.size()).toBe(2);
  });
  it('handles two storages, missing ones and blocked ones without throwing', () => {
    const a = fakeStorage({ 'chom.a': '1' }), b = fakeStorage({ 'chom.b': '1' });
    const blocked = { get length(): number { throw new Error('blocked'); }, key: () => null, removeItem: () => {} };
    expect(forgetAll(a, null, undefined, blocked, b)).toBe(2);
    expect(forgetAll()).toBe(0);
  });
});
