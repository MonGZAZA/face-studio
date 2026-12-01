import { describe, expect, it } from 'vitest';
import { createDetectorGate } from './detectorGate';

const tick = (ms = 0) => new Promise<void>((r) => setTimeout(r, ms));

describe('detector gate', () => {
  it('runs tasks one at a time, in order, even when each takes a while', async () => {
    const g = createDetectorGate();
    const log: string[] = [];
    const task = (name: string, ms: number) => g.run(async () => { log.push(`${name} start`); await tick(ms); log.push(`${name} end`); return name; });
    const out = await Promise.all([task('a', 20), task('b', 5), task('c', 1)]);
    expect(out).toEqual(['a', 'b', 'c']);
    expect(log).toEqual(['a start', 'a end', 'b start', 'b end', 'c start', 'c end']);
  });

  it('a failing task rejects its caller but never blocks the queue', async () => {
    const g = createDetectorGate();
    const bad = g.run(() => { throw new Error('boom'); });
    const good = g.run(() => 'fine');
    await expect(bad).rejects.toThrow('boom');
    await expect(good).resolves.toBe('fine');
    await expect(g.run(async () => { await tick(1); throw new Error('later'); })).rejects.toThrow('later');
    await expect(g.run(() => 42)).resolves.toBe(42);
  });

  it('background work waits while a scan holds video, then runs when it lets go', async () => {
    const g = createDetectorGate();
    const release = g.lease();
    expect(g.leases).toBe(1);
    let ran = false;
    const bg = g.run(() => { ran = true; return 'demo'; }, { background: true });
    await tick(30);
    expect(ran).toBe(false); // the scan keeps the tracker in video mode
    release();
    await expect(bg).resolves.toBe('demo');
    expect(ran).toBe(true);
  });

  it('foreground work (the user picked a photo) is never held back by a lease', async () => {
    const g = createDetectorGate();
    g.lease();
    await expect(g.run(() => 'photo')).resolves.toBe('photo');
  });

  it('a lease taken while a background task waits for the lock sends it back to waiting', async () => {
    const g = createDetectorGate();
    const order: string[] = [];
    // A slow foreground task holds the lock; the background task queues behind it.
    const slow = g.run(async () => { order.push('slow start'); await tick(30); order.push('slow end'); });
    const bg = g.run(() => { order.push('background'); }, { background: true });
    await tick(5);
    const release = g.lease(); // the scan starts while the background task is still queued
    await slow;
    await tick(30);
    expect(order).toEqual(['slow start', 'slow end']); // the background task did NOT run
    release();
    await bg;
    expect(order).toEqual(['slow start', 'slow end', 'background']);
  });

  it('counts overlapping leases and ignores a double release', async () => {
    const g = createDetectorGate();
    const a = g.lease(), b = g.lease();
    expect(g.leases).toBe(2);
    a(); a();
    expect(g.leases).toBe(1);
    let ran = false;
    const bg = g.run(() => { ran = true; }, { background: true });
    await tick(10);
    expect(ran).toBe(false);
    b();
    await bg;
    expect(g.leases).toBe(0);
    expect(ran).toBe(true);
  });
});
