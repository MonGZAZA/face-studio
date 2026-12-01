import { describe, expect, it } from 'vitest';
import { createImage } from '../core/image';
import { BINS, CaptureController, type FrameObservation, type ScanStatus } from './captureController';
import { closeEyes, DEFAULT_CAMERA, synthesizeDetection, type SyntheticCamera } from './synthetic';
import type { MessageKey } from './messages';
import type { HeadPose } from './pose';

const TICK = 60; // ms (~16 fps, like the live loop)
const GOOD = { sharpness: 180, brightness: 140 };

function obs(t: number, pose: HeadPose, extra: Partial<FrameObservation> = {}, cam: SyntheticCamera = DEFAULT_CAMERA, edit?: (p: Float32Array) => void): FrameObservation {
  const d = synthesizeDetection(pose, cam, edit);
  return {
    timestamp: t, faceCount: 1, landmarks: d.landmarks, transform: d.transform,
    frameWidth: cam.width, frameHeight: cam.height, quality: GOOD, ...extra,
  };
}

const frame = () => createImage(4, 4);

/**
 * A cooperative simulated user: follows `turn` at a calm 25 deg/s, otherwise holds still.
 * This exercises the full guidance loop (instructions must actually lead to completion).
 */
function simulateUser(ctrl: CaptureController, opts: { maxMs?: number; speed?: number; maxYaw?: number; startPose?: HeadPose; cam?: SyntheticCamera; pitchShiftCm?: number } = {}) {
  const speed = opts.speed ?? 25, maxYaw = opts.maxYaw ?? 60;
  const pose: HeadPose = { ...(opts.startPose ?? { yawDeg: 0, pitchDeg: 0, rollDeg: 0 }) };
  let grabs = 0;
  const instructions: MessageKey[] = [];
  const captured: string[] = [];
  let st: ScanStatus | null = null;
  for (let t = 0; t < (opts.maxMs ?? 120_000); t += TICK) {
    // A head pitching on a webcam moves up / down in the frame (it pivots about the neck, below the lens).
    const cam = opts.cam ? { ...opts.cam, offsetCm: [0, -(opts.pitchShiftCm ?? 0) * (pose.pitchDeg / 20)] as [number, number] } : DEFAULT_CAMERA;
    st = ctrl.update(obs(t, pose, {}, cam), () => { grabs++; return frame(); });
    if (instructions[instructions.length - 1] !== st.instruction.key) instructions.push(st.instruction.key);
    if (st.capturedBin) captured.push(st.capturedBin);
    if (st.done) break;
    const step = (speed * TICK) / 1000;
    switch (st.turn) {
      case 'left': pose.yawDeg = Math.min(maxYaw, pose.yawDeg + step); break;   // subject's own left = yaw+
      case 'right': pose.yawDeg = Math.max(-maxYaw, pose.yawDeg - step); break;
      case 'up': pose.pitchDeg += step; break;
      case 'down': pose.pitchDeg -= step; break;
    }
  }
  return { st: st!, grabs, instructions, captured };
}

describe('CaptureController guided flow', () => {
  it('a cooperative user is guided through every bin and the scan completes', () => {
    const ctrl = new CaptureController();
    const { st, grabs, instructions, captured } = simulateUser(ctrl);
    expect(st.done).toBe(true);
    expect(st.doneReason).toBe('complete');
    expect(st.progress).toBe(1);
    expect(st.bins.every((b) => b.filled)).toBe(true);
    expect(st.elapsedMs).toBeLessThan(25_000);
    expect(captured[0]).toBe('y0');
    // The guidance goes frontal -> left -> right -> up -> down.
    const order = ['hold', 'turnLeft', 'turnRight', 'chinUp', 'chinDown', 'done'];
    let k = 0;
    for (const key of instructions) if (key === order[k]) k++;
    expect(k).toBe(order.length);
    // Grabs are bounded (only new/better frames are copied).
    expect(grabs).toBeLessThan(60);

    const result = ctrl.result()!;
    expect(result.source).toBe('scan');
    expect(result.views).toHaveLength(BINS.length);
    const fv = result.views[result.frontalIndex];
    expect(Math.abs(fv.yawDeg)).toBeLessThan(5);
    const yaws = result.views.map((v) => v.yawDeg);
    expect(Math.max(...yaws)).toBeGreaterThan(32);
    expect(Math.min(...yaws)).toBeLessThan(-32);
    // Views carry copies of landmarks and a real transform.
    expect(fv.landmarks).toHaveLength(478 * 3);
    expect(fv.transform[14]).toBeLessThan(0);
  });

  it('first instruction asks to look straight when the user starts turned away', () => {
    const ctrl = new CaptureController();
    const st = ctrl.update(obs(0, { yawDeg: 20, pitchDeg: 0, rollDeg: 0 }), frame);
    expect(st.instruction.key).toBe('lookStraight');
    expect(st.turn).toBe('right'); // turned to own left -> turn back to own right
  });

  it('a user who cannot turn far still finishes once the side budgets run out', () => {
    const ctrl = new CaptureController();
    const { st } = simulateUser(ctrl, { maxYaw: 26 });
    expect(st.done).toBe(true);
    expect(st.doneReason).toBe('required');
    const filled = new Set(st.bins.filter((b) => b.filled).map((b) => b.id));
    expect(filled.has('y4')).toBe(false);
    expect(filled.has('y-4')).toBe(false);
    expect(filled.has('y0') && filled.has('y2') && filled.has('y-2')).toBe(true);
  });

  it('times out with a usable (frontal-only) result if the user never turns', () => {
    const ctrl = new CaptureController({ timeoutMs: 20_000 });
    let st!: ScanStatus;
    for (let t = 0; t < 30_000 && !(st && st.done); t += TICK) st = ctrl.update(obs(t, { yawDeg: 0, pitchDeg: 0, rollDeg: 0 }), frame);
    expect(st.done).toBe(true);
    expect(st.doneReason).toBe('timeout');
    const r = ctrl.result()!;
    expect(r.views.length).toBe(1);
    expect(r.frontalIndex).toBe(0);
  });

  it('manual finish returns what was captured', () => {
    const ctrl = new CaptureController();
    expect(ctrl.finish()).toBeNull();
    for (let t = 0; t < 1500; t += TICK) ctrl.update(obs(t, { yawDeg: 0, pitchDeg: 0, rollDeg: 0 }), frame);
    const r = ctrl.finish()!;
    expect(r.views.length).toBe(1);
    expect(ctrl.done).toBe(true);
  });
});

describe('tablets, laptops and webcams', () => {
  const f = (h: number, vfov: number) => (h / 2) / Math.tan((vfov * Math.PI) / 360);
  const cams: [string, SyntheticCamera, { cx: number; cy: number; w: number; h: number }][] = [
    // Guides are the oval as the screen shows it, mapped into the (cover-cropped) camera frame.
    ['laptop 720p, 1366x768 window', { width: 1280, height: 720, focalPx: f(720, 42), distanceCm: 55 }, { cx: 0.5, cy: 0.44, w: 0.21, h: 0.5 }],
    ['480p webcam', { width: 640, height: 480, focalPx: f(480, 45), distanceCm: 55 }, { cx: 0.5, cy: 0.44, w: 0.3, h: 0.78 }],
    ['1080p webcam, far', { width: 1920, height: 1080, focalPx: f(1080, 40), distanceCm: 65 }, { cx: 0.5, cy: 0.44, w: 0.2, h: 0.5 }],
    ['tablet landscape', { width: 1440, height: 1080, focalPx: f(1080, 55), distanceCm: 42 }, { cx: 0.5, cy: 0.44, w: 0.3, h: 0.5 }],
    ['tablet portrait', { width: 1080, height: 1440, focalPx: f(1440, 55), distanceCm: 42 }, { cx: 0.5, cy: 0.44, w: 0.5, h: 0.43 }],
  ];
  for (const [name, cam, guide] of cams) {
    it(`${name}: the guided scan completes even when the head moves in the frame while tilting`, () => {
      const ctrl = new CaptureController();
      ctrl.setGuide(guide);
      const { st, instructions } = simulateUser(ctrl, { cam, pitchShiftCm: 8 });
      expect(st.doneReason, instructions.join(',')).toBe('complete');
      expect(st.bins.every((b) => b.filled)).toBe(true);
    });
  }
});

describe('CaptureController problems and frame rejection', () => {
  const still = (ctrl: CaptureController, ms: number, make: (t: number) => FrameObservation, t0 = 0) => {
    let st!: ScanStatus; let grabs = 0;
    for (let t = t0; t < t0 + ms; t += TICK) st = ctrl.update(make(t), () => { grabs++; return frame(); });
    return { st, grabs };
  };
  const P0 = { yawDeg: 0, pitchDeg: 0, rollDeg: 0 };

  it('no face: asks to fit the face, reports after a delay, and does not advance the clock', () => {
    const ctrl = new CaptureController();
    const none = (t: number): FrameObservation => ({ timestamp: t, faceCount: 0, landmarks: null, frameWidth: W, frameHeight: H, quality: null });
    const W = 720, H = 1280;
    expect(ctrl.update(none(0), frame).problem).toBeNull();
    const { st } = still(ctrl, 1000, none, 60);
    expect(st.instruction.key).toBe('findFace');
    expect(st.problem?.key).toBe('noFace');
    expect(st.elapsedMs).toBe(0);
  });

  it('too dark: no capture, problem shown only after it persists', () => {
    const ctrl = new CaptureController();
    const dark = (t: number) => obs(t, P0, { quality: { sharpness: 150, brightness: 30 } });
    const early = still(ctrl, 400, dark);
    expect(early.st.problem).toBeNull();
    const later = still(ctrl, 800, dark, 400);
    expect(later.st.problem?.key).toBe('dark');
    expect(early.grabs + later.grabs).toBe(0);
    expect(later.st.turn).toBeNull();
    // Light fixed -> problem clears and the frontal view gets captured.
    const fixed = still(ctrl, 1200, (t) => obs(t, P0), 1200);
    expect(fixed.st.problem).toBeNull();
    expect(fixed.grabs).toBeGreaterThan(0);
  });

  it('too far / off-centre are reported', () => {
    const far = new CaptureController();
    expect(still(far, 1000, (t) => obs(t, P0, {}, { ...DEFAULT_CAMERA, distanceCm: 90 })).st.problem?.key).toBe('closer');
    const off = new CaptureController();
    expect(still(off, 1000, (t) => obs(t, P0, {}, { ...DEFAULT_CAMERA, offsetCm: [13, 0] })).st.problem?.key).toBe('center');
    const near = new CaptureController();
    near.setGuide({ cx: 0.5, cy: 0.5, w: 0.3, h: 0.15 });
    expect(still(near, 1000, (t) => obs(t, P0)).st.problem?.key).toBe('back');
  });

  it('blinks are never captured and a long eye closure is reported', () => {
    const ctrl = new CaptureController({ settleMs: 0 });
    // Build an openness baseline while looking slightly away (no frontal capture yet).
    still(ctrl, 900, (t) => obs(t, { yawDeg: 3, pitchDeg: 30, rollDeg: 0 }));
    const shut = still(ctrl, 1200, (t) => obs(t, P0, {}, DEFAULT_CAMERA, closeEyes), 900);
    expect(shut.grabs).toBe(0);
    expect(shut.st.problem?.key).toBe('eyes');
  });

  it('fast motion: no capture and a slow-down hint', () => {
    const ctrl = new CaptureController();
    const { st, grabs } = still(ctrl, 1500, (t) => {
      // Shaking the head at a constant ~170 deg/s (triangle wave between -25 and +25 deg).
      const phase = (t % 600) / 600;
      return obs(t, { yawDeg: -25 + 50 * (phase < 0.5 ? phase * 2 : 2 - phase * 2), pitchDeg: 0, rollDeg: 0 });
    });
    expect(grabs).toBe(0);
    expect(st.problem?.key).toBe('fast');
  });

  it('blurry frames (relative to recent sharpness) are rejected', () => {
    const ctrl = new CaptureController();
    still(ctrl, 900, (t) => obs(t, { yawDeg: 3, pitchDeg: 30, rollDeg: 0 })); // sharpness history at 180
    const blurry = still(ctrl, 600, (t) => obs(t, P0, { quality: { sharpness: 40, brightness: 140 } }), 900);
    expect(blurry.grabs).toBe(0);
    expect(blurry.st.instruction.key).toBe('hold');
  });

  it('multiple faces are reported and block captures', () => {
    const ctrl = new CaptureController();
    const { st, grabs } = still(ctrl, 1000, (t) => obs(t, P0, { faceCount: 2 }));
    expect(st.problem?.key).toBe('multiFace');
    expect(grabs).toBe(0);
  });

  it('a phone held low (face seen from below) asks to raise it', () => {
    const ctrl = new CaptureController();
    const { st, grabs } = still(ctrl, 800, (t) => obs(t, { yawDeg: 0, pitchDeg: 20, rollDeg: 0 }));
    expect(st.instruction.key).toBe('phoneUp');
    expect(grabs).toBe(0);
  });

  it('a better frame replaces the bin view, a worse one does not', () => {
    const ctrl = new CaptureController();
    still(ctrl, 1000, (t) => obs(t, P0, { quality: { sharpness: 60, brightness: 140 } }));
    const first = ctrl.views()[0];
    still(ctrl, 600, (t) => obs(t, P0, { quality: { sharpness: 50, brightness: 140 } }), 1000);
    expect(ctrl.views()[0]).toBe(first);
    still(ctrl, 600, (t) => obs(t, P0, { quality: { sharpness: 400, brightness: 140 } }), 1600);
    expect(ctrl.views()[0]).not.toBe(first);
    expect(ctrl.views()[0].sharpness).toBe(400);
  });
});

describe('handheld phones', () => {
  const P0 = { yawDeg: 0, pitchDeg: 0, rollDeg: 0 };
  it('captures the frontal view even when detection runs at ~3 fps (slow CPU tracking)', () => {
    const ctrl = new CaptureController();
    let grabs = 0, st = null as ReturnType<CaptureController['update']> | null;
    for (let t = 0; t <= 3000; t += 330) {
      st = ctrl.update(obs(t, P0), () => { grabs++; return createImage(4, 4); });
    }
    expect(grabs).toBeGreaterThan(0);
    expect(st!.bins.find((b) => b.id === 'y0')!.filled).toBe(true);
  });

  it('relaxes the stillness gate instead of asking to hold still forever', () => {
    const ctrl = new CaptureController();
    // Constant small jitter above the normal capture threshold.
    let grabs = 0;
    for (let t = 0; t <= 9000; t += 33) {
      const wobble = 1.6 * Math.sin(t / 60);
      ctrl.update(obs(t, { yawDeg: wobble, pitchDeg: 0, rollDeg: 0 }), () => { grabs++; return createImage(4, 4); });
    }
    expect(grabs).toBeGreaterThan(0);
  });
});

describe('near-profile angles never trap the user', () => {
  it('a jittery 60° head turn is captured or skipped within a few seconds', () => {
    const ctrl = new CaptureController();
    const P = (yaw: number) => ({ yawDeg: yaw, pitchDeg: 0, rollDeg: 0 });
    let t = 0;
    const img = () => createImage(4, 4);
    for (; t < 2500; t += 33) ctrl.update(obs(t, P(0)), img);               // frontal
    for (const y of [11, 19, 27, 40]) for (let e = t + 1200; t < e; t += 33) ctrl.update(obs(t, P(y)), img);
    let st = ctrl.update(obs(t, P(60)), img);
    const t0 = t;
    // Heavy jitter (±6° at 15 Hz) at 60°: way above the capture motion limit.
    while (t - t0 < 6000) { st = ctrl.update(obs(t, P(60 + 6 * Math.sin(t / 10))), img); t += 33; if (st.bins.find((b) => b.id === 'y5')!.filled || st.instruction.key !== 'hold') break; }
    expect(t - t0).toBeLessThan(5000);
  });
});

describe('scan detail level', () => {
  const st = (filled: string[], canFinish: boolean) => ({
    bins: BINS.map((b) => ({ id: b.id, side: b.side, filled: filled.includes(b.id) })), canFinish,
  }) as unknown as ScanStatus;
  it('rises from basic to good to great as more angles are captured', async () => {
    const { scanDetail } = await import('./captureController');
    expect(scanDetail(st(['y0'], false)).level).toBe('basic');
    expect(scanDetail(st(['y0', 'y1', 'y2', 'y-1', 'y-2'], true)).level).toBe('good');
    expect(scanDetail(st(['y0', 'y1', 'y2', 'y3', 'y4', 'y-1', 'y-2', 'y-3', 'y-4', 'up'], true)).level).toBe('great');
    expect(scanDetail(st(['y0', 'y1', 'y2', 'y-1', 'y-2'], true)).en).toMatch(/keep turning/i);
  });
});

describe('the guided scan never flips its prompts back and forth', () => {
  const f = (h: number, vfov: number) => (h / 2) / Math.tan((vfov * Math.PI) / 360);
  const cams: [string, SyntheticCamera | undefined, { cx: number; cy: number; w: number; h: number } | null][] = [
    ['phone front camera', undefined, null],
    ['laptop 720p', { width: 1280, height: 720, focalPx: f(720, 42), distanceCm: 55 }, { cx: 0.5, cy: 0.44, w: 0.21, h: 0.5 }],
    ['480p webcam', { width: 640, height: 480, focalPx: f(480, 45), distanceCm: 55 }, { cx: 0.5, cy: 0.44, w: 0.3, h: 0.78 }],
    ['tablet portrait', { width: 1080, height: 1440, focalPx: f(1440, 55), distanceCm: 42 }, { cx: 0.5, cy: 0.44, w: 0.5, h: 0.43 }],
  ];
  // Measured: every camera completes at 12 / 25 / 45 deg/s of head turn in 7-20 s with 9-10 prompt changes (hold, turn left, further left,
  // turn right, further right, face the camera, chin up, chin down, done) and nothing repeated but one final "hold still".
  for (const speed of [12, 25, 45]) {
    for (const [name, cam, guide] of cams) {
      it(`${name} at ${speed} deg/s: completes, in order, with no oscillation`, () => {
        const ctrl = new CaptureController();
        if (guide) ctrl.setGuide(guide);
        const { st, instructions } = simulateUser(ctrl, { speed, cam, pitchShiftCm: cam ? 8 : 0 });
        expect(st.doneReason, instructions.join(',')).toBe('complete');
        expect(st.elapsedMs).toBeLessThan(25_000);
        expect(instructions.length, instructions.join(',')).toBeLessThanOrEqual(12);
        const counts = new Map<string, number>();
        for (const k of instructions) counts.set(k, (counts.get(k) ?? 0) + 1);
        for (const [k, n] of counts) expect(n, `${k} repeated in ${instructions.join(',')}`).toBeLessThanOrEqual(2);
      });
    }
  }
});

describe('the guided scan does not depend on the detection rate', () => {
  /** Like simulateUser, but with detections every `tickMs` (slow phones track at 3-8 fps, a desktop at 30-60). */
  function replay(fps: number, speed: number) {
    const tick = 1000 / fps, ctrl = new CaptureController();
    const pose: HeadPose = { yawDeg: 0, pitchDeg: 0, rollDeg: 0 };
    const instructions: MessageKey[] = []; let st!: ScanStatus;
    for (let t = 0; t < 120_000; t += tick) {
      st = ctrl.update(obs(t, pose), frame);
      if (instructions[instructions.length - 1] !== st.instruction.key) instructions.push(st.instruction.key);
      if (st.done) break;
      const step = (speed * tick) / 1000;
      switch (st.turn) {
        case 'left': pose.yawDeg = Math.min(60, pose.yawDeg + step); break;
        case 'right': pose.yawDeg = Math.max(-60, pose.yawDeg - step); break;
        case 'up': pose.pitchDeg += step; break;
        case 'down': pose.pitchDeg -= step; break;
      }
    }
    return { st, instructions };
  }

  // Measured with a time-based controller: 25 deg/s completes in 11.6 / 11.6 / 11.3 / 10.8 / 10.7 s at 5 / 8 / 15 / 30 / 60 fps (same nine prompts).
  for (const speed of [12, 25, 45]) {
    it(`${speed} deg/s: the same scan, in about the same time, from 5 to 60 fps`, () => {
      const base = replay(30, speed);
      expect(base.st.doneReason).toBe('complete');
      for (const fps of [5, 8, 15, 60]) {
        const r = replay(fps, speed);
        expect(r.st.doneReason, `${fps} fps: ${r.instructions.join(',')}`).toBe('complete');
        expect(Math.abs(r.st.elapsedMs - base.st.elapsedMs) / base.st.elapsedMs, `${fps} fps`).toBeLessThan(0.25);
        expect(r.instructions.length, `${fps} fps: ${r.instructions.join(',')}`).toBeLessThanOrEqual(12);
      }
    });
  }
});
