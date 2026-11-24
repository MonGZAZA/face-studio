/**
 * Leading + trailing throttle with an explicit flush. Used to keep heavy work (skin retouch,
 * photo warp) from running on every pointer move while still guaranteeing the final state
 * is rendered. Timer functions are injectable for tests.
 */
export interface Throttled<A extends unknown[]> {
  (...args: A): void;
  /** Run the pending call (if any) immediately. */
  flush(): void;
  cancel(): void;
  setInterval(ms: number): void;
}

export function throttle<A extends unknown[]>(
  fn: (...args: A) => void,
  intervalMs: number,
  now: () => number = () => performance.now(),
  setT: (cb: () => void, ms: number) => unknown = (cb, ms) => setTimeout(cb, ms),
  clearT: (h: unknown) => void = (h) => clearTimeout(h as ReturnType<typeof setTimeout>),
): Throttled<A> {
  let last = -Infinity;
  let pending: A | null = null;
  let timer: unknown = null;
  let interval = intervalMs;

  const run = () => {
    timer = null;
    if (!pending) return;
    const args = pending;
    pending = null;
    last = now();
    fn(...args);
  };

  const t = ((...args: A) => {
    pending = args;
    const wait = interval - (now() - last);
    if (wait <= 0) {
      if (timer !== null) { clearT(timer); timer = null; }
      run();
    } else if (timer === null) {
      timer = setT(run, wait);
    }
  }) as Throttled<A>;

  t.flush = () => {
    if (timer !== null) { clearT(timer); timer = null; }
    run();
  };
  t.cancel = () => {
    if (timer !== null) { clearT(timer); timer = null; }
    pending = null;
  };
  t.setInterval = (ms: number) => { interval = ms; };
  return t;
}
