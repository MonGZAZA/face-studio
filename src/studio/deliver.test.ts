import { describe, expect, it, vi } from 'vitest';
import { shareOrDownload } from './deliver';

const file = new File([new Uint8Array([1])], 'a.png', { type: 'image/png' });
const err = (name: string) => Object.assign(new Error(name), { name });

describe('share or download', () => {
  it('uses the share sheet when files can be shared', async () => {
    const share = vi.fn(async () => {}), download = vi.fn();
    expect(await shareOrDownload(file, 't', download, { share, canShare: () => true })).toBe('shared');
    expect(share).toHaveBeenCalledOnce(); expect(download).not.toHaveBeenCalled();
  });
  it('downloads when sharing files is not supported (desktop, older browsers)', async () => {
    const download = vi.fn();
    expect(await shareOrDownload(file, 't', download, { share: async () => {}, canShare: () => false })).toBe('saved');
    expect(await shareOrDownload(file, 't', download, {})).toBe('saved');
    expect(await shareOrDownload(file, 't', download, undefined)).toBe('saved');
    expect(download).toHaveBeenCalledTimes(3);
  });
  it('a cancelled sheet saves nothing; a lost user activation (Safari) falls back to a download; other errors surface', async () => {
    const download = vi.fn();
    expect(await shareOrDownload(file, 't', download, { share: async () => { throw err('AbortError'); }, canShare: () => true })).toBe('cancelled');
    expect(download).not.toHaveBeenCalled();
    expect(await shareOrDownload(file, 't', download, { share: async () => { throw err('NotAllowedError'); }, canShare: () => true })).toBe('saved');
    expect(download).toHaveBeenCalledOnce();
    await expect(shareOrDownload(file, 't', download, { share: async () => { throw err('DataError'); }, canShare: () => true })).rejects.toThrow();
  });
});
