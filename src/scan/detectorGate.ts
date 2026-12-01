/**
 * Gate for the single shared face tracker (pure, unit-tested).
 *
 * The tracker is ONE MediaPipe instance with a running mode (VIDEO for live tracking, IMAGE for stills).
 * Switching modes re-initialises its graph (seconds, tens of seconds on a phone), and while it is in the
 * wrong mode the live loop gets nothing. Before this gate, a background job (the demo face build) could
 * flip the tracker to IMAGE in the middle of a scan: the scan then showed "Preparing face tracking..."
 * forever, because nothing flipped it back (reproduced in the browser, and visible in the dev-phone log as
 * an ever-growing "detector not ready for N s").
 *
 * Rules:
 *  - every tracker task runs one at a time (mode switches and detections never interleave);
 *  - a scan or the live mirror LEASES video mode while it runs;
 *  - background tasks wait until no lease is held (and re-check once they hold the lock), so they can never
 *    steal the tracker from a live session;
 *  - foreground tasks (the user chose a photo) always run, in order;
 *  - a failing task never blocks the ones after it.
 */

export interface DetectorGate {
  /** Number of video leases currently held. */
  readonly leases: number;
  /** Hold the tracker for live video; call the returned function to let go (safe to call twice). */
  lease(): () => void;
  /** Run `task` exclusively; `background` tasks first wait for all leases to be released. */
  run<T>(task: () => Promise<T> | T, opts?: { background?: boolean }): Promise<T>;
}

export function createDetectorGate(): DetectorGate {
  let leases = 0;
  let tail: Promise<unknown> = Promise.resolve();
  let waiters: (() => void)[] = [];

  const wake = () => { const w = waiters; waiters = []; for (const f of w) f(); };
  const untilNoLease = () => (leases === 0 ? Promise.resolve() : new Promise<void>((r) => { waiters.push(r); }));
  const RETRY = Symbol('retry');

  const exclusive = <T>(fn: () => Promise<T> | T): Promise<T> => {
    const p = tail.then(fn);
    tail = p.then(() => undefined, () => undefined); // a failure must not wedge the queue
    return p;
  };

  return {
    get leases() { return leases; },
    lease() {
      leases++;
      let released = false;
      return () => { if (released) return; released = true; leases--; if (leases === 0) wake(); };
    },
    async run<T>(task: () => Promise<T> | T, opts: { background?: boolean } = {}): Promise<T> {
      if (!opts.background) return exclusive(task);
      for (;;) {
        await untilNoLease();
        // A lease may have started while we waited for the lock: look again once we hold it.
        const r = await exclusive(() => (leases > 0 ? RETRY : task()));
        if (r !== RETRY) return r as T;
      }
    },
  };
}
