import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

/** A tab hidden with no mirror open gives the segmenter's GPU graph back; an open mirror keeps it (docs/RESEARCH_NOTES.md, note 44). */
describe('segmenter release when the tab is hidden', () => {
  let handlers: Array<() => void>;
  let state: 'visible' | 'hidden';
  beforeEach(() => {
    vi.resetModules(); vi.useFakeTimers();
    handlers = []; state = 'visible';
    vi.stubGlobal('document', {
      get visibilityState() { return state; },
      addEventListener: (_: string, h: () => void) => handlers.push(h),
      createElement: () => ({ getContext: () => null }),
    });
  });
  afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });
  const hide = () => { state = 'hidden'; handlers.forEach((h) => h()); };
  const show = () => { state = 'visible'; handlers.forEach((h) => h()); };

  async function setup() {
    const m = await import('./occlusion');
    const occ = m.getOcclusion();
    const spy = vi.spyOn(occ, 'dispose');
    return { m, spy };
  }

  it('frees after the delay when hidden and no mirror is open', async () => {
    const { m, spy } = await setup();
    hide(); vi.advanceTimersByTime(m.HIDDEN_RELEASE_MS - 1); expect(spy).not.toHaveBeenCalled();
    vi.advanceTimersByTime(2); expect(spy).toHaveBeenCalledTimes(1);
  });
  it('does not free if the tab comes back in time', async () => {
    const { m, spy } = await setup();
    hide(); vi.advanceTimersByTime(m.HIDDEN_RELEASE_MS / 2); show(); vi.advanceTimersByTime(m.HIDDEN_RELEASE_MS * 2);
    expect(spy).not.toHaveBeenCalled();
  });
  it('never frees under an open mirror, and does again once it is closed', async () => {
    const { m, spy } = await setup();
    const release = m.holdOcclusion();
    hide(); vi.advanceTimersByTime(m.HIDDEN_RELEASE_MS + 10); expect(spy).not.toHaveBeenCalled();
    release(); release(); // double release must not go negative
    show(); hide(); vi.advanceTimersByTime(m.HIDDEN_RELEASE_MS + 10); expect(spy).toHaveBeenCalledTimes(1);
  });
});
