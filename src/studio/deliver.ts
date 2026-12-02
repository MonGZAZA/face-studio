/**
 * Hands a finished image to the person: the phone's share sheet when it can share files (LINE, mail, messages: how a summary reaches a clinic),
 * otherwise a download. Safari drops the tap's user activation while a big image is built, which makes share() fail with NotAllowedError:
 * that falls back to a download too. A cancelled sheet (AbortError) is not an error and saves nothing.
 */
export type Delivery = 'shared' | 'saved' | 'cancelled';

interface ShareNav { share?: (d: { files: File[]; title?: string }) => Promise<void>; canShare?: (d: { files: File[] }) => boolean }

export async function shareOrDownload(file: File, title: string, download: () => void, nav: ShareNav | undefined = typeof navigator === 'undefined' ? undefined : (navigator as ShareNav)): Promise<Delivery> {
  if (nav?.share && nav.canShare?.({ files: [file] })) {
    try { await nav.share({ files: [file], title }); return 'shared'; } catch (err) {
      const name = (err as { name?: string } | null)?.name;
      if (name === 'AbortError') return 'cancelled';
      if (name !== 'NotAllowedError') throw err;
    }
  }
  download();
  return 'saved';
}
