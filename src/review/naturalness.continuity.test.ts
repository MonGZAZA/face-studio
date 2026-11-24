/**
 * REVIEW (naturalness lens): slider continuity, monotonicity and cross-region coupling of the edit engine.
 *
 * A user drags one slider at a time. A natural-looking editor must respond smoothly: a 0.01 slider step
 * must give a small shape change, the dragged feature must keep moving the way the user pulls until the
 * limit, other features must not jump, and a nose slider must not move the jaw.
 *
 * Reference scale: the fastest single control (chin.projection, 6 mm at |v| = 1) moves at most
 * 0.06 mm per 0.01 step. A step change above 0.25 mm is a visible "pop" (4x that).
 *
 * Tests whose name starts with "BUG:" reproduce a real problem and are expected to FAIL until fixed.
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import type { EditEngine, EditParams, FeatureId } from '../core/types';
import { createEditEngine } from '../edit';
import { mulberry32 } from '../edit/math';
import { allAt, makeModel, maxDisp, verticesOf } from './naturalnessHarness';

const base = new Float32Array(CANONICAL_POSITIONS);
const engine = createEditEngine(makeModel(base));
const ids = engine.controls.map((c) => c.id);

const POP_MM = 0.25;

/** Max per-vertex motion (cm) of a -> b beyond the dragged control's own field (alone - base). */
function coupling(a: Float32Array, b: Float32Array, alone: Float32Array, verts: number[]): number {
  let m = 0;
  for (const i of verts) {
    const dx = (b[3 * i] - a[3 * i]) - (alone[3 * i] - base[3 * i]);
    const dy = (b[3 * i + 1] - a[3 * i + 1]) - (alone[3 * i + 1] - base[3 * i + 1]);
    const dz = (b[3 * i + 2] - a[3 * i + 2]) - (alone[3 * i + 2] - base[3 * i + 2]);
    m = Math.max(m, Math.hypot(dx, dy, dz));
  }
  return m;
}

interface Sweep {
  /** Largest mesh change between consecutive steps (mm) and where it happened. */
  maxStepMm: number; at: number;
  /** Largest DROP in |effective| of the dragged control while |v| grows. */
  maxDrop: number; dropAt: number;
  /** Largest per-step change of any OTHER control's effective value. */
  maxOther: number; otherId: string;
}

/** Drags `id` from 0 to +-1 in `step` increments on top of `bg`. */
function sweep(eng: EditEngine, bg: EditParams, id: string, dir: 1 | -1, natural = true, step = 0.01): Sweep {
  let prev = eng.apply({ ...bg, [id]: 0 }, { natural });
  const s: Sweep = { maxStepMm: 0, at: 0, maxDrop: 0, dropAt: 0, maxOther: 0, otherId: '' };
  const n = Math.round(1 / step);
  for (let k = 1; k <= n; k++) {
    const v = dir * Math.round(k * step * 1000) / 1000;
    const r = eng.apply({ ...bg, [id]: v }, { natural });
    const mm = 10 * maxDisp(r.positions, prev.positions);
    if (mm > s.maxStepMm) { s.maxStepMm = mm; s.at = v; }
    const drop = Math.abs(prev.effective[id]) - Math.abs(r.effective[id]);
    if (drop > s.maxDrop) { s.maxDrop = drop; s.dropAt = v; }
    for (const o of ids) {
      if (o === id) continue;
      const d = Math.abs(r.effective[o] - prev.effective[o]);
      if (d > s.maxOther) { s.maxOther = d; s.otherId = `${o}@${v}`; }
    }
    prev = r;
  }
  return s;
}

describe('BUG: natural-mode limiter is discontinuous when the unconstrained target crosses the mesh-validity boundary', () => {
  // Root cause (src/edit/engine.ts offenderShares/apply): the scale-back direction `share` is computed at the
  // UNCONSTRAINED target. When that target turns mesh-invalid, byMesh adds a weight of 2 to the controls near the
  // bad vertices, which dwarfs the score/proportion contributions (~0.1-0.3), so those controls' share jumps to 1
  // and they are scaled to ~0 at l = 0 — even though the final, score-limited point is nowhere near invalid.

  it('BUG: 4 sliders — pushing Jaw width harder (-0.96 -> -0.97) makes the applied jaw edit shrink by 27% with a 1 mm pop', () => {
    // A realistic session: smaller eyes, sharper jaw angle, rounder tip, then slim the jaw.
    const bg: EditParams = { 'eyes.size': -1, 'jaw.angle': 1, 'nose.tipSize': 1 };
    const a = engine.apply({ ...bg, 'jaw.width': -0.96 });
    const b = engine.apply({ ...bg, 'jaw.width': -0.97 });
    // Measured: jaw.width effective -0.781 -> -0.572 while the slider moves further; mesh pops by 1.03 mm.
    expect.soft(Math.abs(b.effective['jaw.width']), `jaw.width eff ${a.effective['jaw.width'].toFixed(3)} -> ${b.effective['jaw.width'].toFixed(3)}`)
      .toBeGreaterThanOrEqual(Math.abs(a.effective['jaw.width']) - 0.02);
    expect.soft(10 * maxDisp(a.positions, b.positions), 'mesh change for a 0.01 slider step (mm)').toBeLessThan(POP_MM);
    const s = sweep(engine, bg, 'jaw.width', -1);
    expect.soft(s.maxStepMm, `worst step ${s.maxStepMm.toFixed(2)} mm at ${s.at}`).toBeLessThan(POP_MM);
    expect.soft(s.maxDrop, `|effective| drops by ${s.maxDrop.toFixed(3)} at ${s.dropAt}`).toBeLessThan(0.02);
  });

  it('BUG: lengthening the nose (0.71 -> 0.72) collapses the whole nose edit to ~0', () => {
    const bg: EditParams = {
      'face.vline': 1, 'face.cheekbones': 1, 'chin.width': 1, 'nose.tipProjection': -1, 'nose.tipRotation': -1,
      'eyes.spacing': 1, 'brows.tilt': 1, 'lips.corners': 1,
    };
    const a = engine.apply({ ...bg, 'nose.length': 0.71 });
    const b = engine.apply({ ...bg, 'nose.length': 0.72 });
    // Measured: nose.length 0.475 -> 0.035, tipProjection -0.499 -> -0.074, tipRotation -0.481 -> -0.056; 2.47 mm pop;
    // note changes from "Nose eased back..." to "Nose softened to keep the surface smooth".
    for (const id of ['nose.length', 'nose.tipProjection', 'nose.tipRotation']) {
      expect.soft(Math.abs(b.effective[id]), `${id}: ${a.effective[id].toFixed(3)} -> ${b.effective[id].toFixed(3)}`)
        .toBeGreaterThan(0.7 * Math.abs(a.effective[id]));
    }
    expect.soft(10 * maxDisp(a.positions, b.positions), 'mesh change for a 0.01 step (mm)').toBeLessThan(POP_MM);
  });

  it('BUG: nudging V-line 0.03 -> 0.02 wipes out an unrelated Jaw width = -1 edit completely', () => {
    const bg: EditParams = {
      'face.cheekbones': 1, 'jaw.width': -1, 'jaw.angle': 1, 'chin.width': -1, 'nose.bridge': 1, 'nose.length': 1,
      'eyes.size': 1, 'eyes.spacing': 1, 'lips.lower': 1, 'lips.width': -1, 'lips.corners': 1,
    };
    const a = engine.apply({ ...bg, 'face.vline': 0.03 });
    const b = engine.apply({ ...bg, 'face.vline': 0.02 });
    // Measured: jaw.width -0.486 -> 0.000, jaw.angle 0.51 -> 0.18; 2.24 mm pop.
    expect.soft(Math.abs(b.effective['jaw.width']), `jaw.width ${a.effective['jaw.width'].toFixed(3)} -> ${b.effective['jaw.width'].toFixed(3)}`)
      .toBeGreaterThan(0.3);
    expect.soft(10 * maxDisp(a.positions, b.positions), 'mesh change (mm)').toBeLessThan(POP_MM);
  });

  it('BUG: prevalence — power-user sessions (~half the sliders at an end): no slider may pop, reverse, or yank another feature', () => {
    // 6 sessions x 27 sliders x 2 directions, 0.02 steps. Each session has every slider at +-1 with probability 0.5.
    const rnd = mulberry32(7);
    let sweeps = 0, pops = 0, reversals = 0, yanks = 0, worst = 0;
    const examples: string[] = [];
    for (let t = 0; t < 6; t++) {
      const session: EditParams = {};
      for (const id of ids) if (rnd() < 0.5) session[id] = rnd() < 0.5 ? -1 : 1;
      for (const id of ids) {
        const bg = { ...session };
        delete bg[id];
        for (const dir of [1, -1] as const) {
          const s = sweep(engine, bg, id, dir, true, 0.02);
          sweeps++;
          worst = Math.max(worst, s.maxStepMm);
          const pop = s.maxStepMm > 2 * POP_MM, rev = s.maxDrop > 0.04, yank = s.maxOther > 0.1;
          if (pop) pops++;
          if (rev) reversals++;
          if (yank) yanks++;
          if ((pop || rev || yank) && examples.length < 4) {
            examples.push(`session ${t}: ${id} dir ${dir}: step ${s.maxStepMm.toFixed(2)} mm @${s.at}, drop ${s.maxDrop.toFixed(2)}, other ${s.maxOther.toFixed(2)} ${s.otherId}`);
          }
        }
      }
    }
    // Measured: 324 sweeps -> 13 pops (> 0.5 mm per 0.02 step), 11 reversals, 13 yanks of another control.
    expect({ sweeps, pops, reversals, yanks, worstMm: +worst.toFixed(2), examples }).toMatchObject({ pops: 0, reversals: 0, yanks: 0 });
  }, 180_000);
});

describe('continuity that currently holds (regression guards)', () => {
  it('free mode sweeps are continuous (it only backs off for mesh validity)', () => {
    const rnd = mulberry32(99);
    for (let t = 0; t < 25; t++) {
      const bg: EditParams = {};
      const k = 3 + Math.floor(rnd() * 4);
      while (Object.keys(bg).length < k) bg[ids[Math.floor(rnd() * ids.length)]] = rnd() < 0.5 ? -1 : 1;
      const id = ids[Math.floor(rnd() * ids.length)];
      delete bg[id];
      const s = sweep(engine, bg, id, rnd() < 0.5 ? 1 : -1, false, 0.02);
      expect(s.maxStepMm, `${id} on ${JSON.stringify(bg)} @${s.at}`).toBeLessThan(2 * POP_MM);
    }
  }, 60_000);

  it('every single slider alone is smooth and monotone in natural mode (soft knee only)', () => {
    for (const id of ids) {
      for (const dir of [1, -1] as const) {
        const s = sweep(engine, {}, id, dir);
        expect(s.maxStepMm, id).toBeLessThan(0.07);
        expect(s.maxDrop, id).toBeLessThan(1e-9);
      }
    }
  });

  it('a preset survives pushing any other slider to the end (keeps >= 80% of each preset value)', () => {
    for (const p of engine.presets) {
      for (const c of engine.controls) {
        if (p.params[c.id] !== undefined) continue;
        for (const v of [-1, 1]) {
          const r = engine.apply({ ...p.params, [c.id]: v });
          for (const [k, x] of Object.entries(p.params)) expect(r.effective[k] / x, `${p.id} + ${c.id}=${v}: ${k}`).toBeGreaterThan(0.8);
        }
      }
    }
  });

  it('rapid toggling: apply() is a pure function of (params, mode) regardless of call history', () => {
    const rnd = mulberry32(5);
    const sets: [EditParams, boolean][] = Array.from({ length: 30 }, (_, t) => {
      const p: EditParams = {};
      for (const id of ids) if (rnd() < 0.4) p[id] = rnd() < 0.3 ? (rnd() < 0.5 ? -1 : 1) : rnd() * 2 - 1;
      return [p, t % 3 !== 0];
    });
    const first = sets.map(([p, nat]) => engine.apply(p, { natural: nat }));
    // Replay in reverse and interleaved with natural/free toggles of the same params.
    for (let i = sets.length - 1; i >= 0; i--) {
      engine.apply(sets[i][0], { natural: !sets[i][1] });
      const again = engine.apply(sets[i][0], { natural: sets[i][1] });
      expect(again.positions).toEqual(first[i].positions);
      expect(again.effective).toEqual(first[i].effective);
      expect(again.naturalness).toBe(first[i].naturalness);
    }
  });
});

describe('BUG: the shared naturalness budget makes far-away regions move when an unrelated slider is dragged', () => {
  // Once the score sits on the floor (55), every additional slider movement is paid for by scaling back ALL other
  // controls, so their regions visibly move. A user dragging Brow height sees the jaw retract.
  const feature = (f: string) => verticesOf(engine, f as FeatureId);

  it('BUG: dragging Nose width / Brow height / Lips upper moves the jaw by ~0.5 mm (jaw + chin session)', () => {
    const bg: EditParams = { 'face.vline': 1, 'jaw.width': -1, 'chin.projection': 1, 'chin.length': 1, 'face.cheekFullness': -1 };
    const jaw = feature('jaw');
    for (const [id, v] of [['nose.width', -1], ['brows.height', 1], ['lips.upper', 1], ['eyes.size', 1]] as [string, number][]) {
      const a = engine.apply({ ...bg, [id]: 0 }), b = engine.apply({ ...bg, [id]: v });
      // Measured: jaw region moves 0.50 / 0.53 / 0.50 / 0.45 mm (face region up to 0.57 mm) for these four sliders.
      expect.soft(10 * maxDisp(a.positions, b.positions, jaw), `${id}=${v} moves the jaw region (mm)`).toBeLessThan(0.15);
    }
  });

  it('BUG: on top of the Thai-trend look, a nose-width drag moves jaw, cheeks, eyes and lips', () => {
    const thai = engine.presets.find((p) => p.id === 'thai-trend')!.params;
    const bg: EditParams = { ...thai, 'eyes.size': 1, 'lips.upper': 1, 'face.vline': 1 };
    const a = engine.apply({ ...bg, 'nose.width': 0 }), b = engine.apply({ ...bg, 'nose.width': -1 });
    // Measured: face 0.69 mm, jaw 0.58 mm, lips 0.33 mm, eyes 0.22 mm; the nose itself only 1.06 mm.
    // CORRECTED: the nose-width field itself legitimately reaches a few 'face'-labelled vertices beside the alae
    // (0.88 mm on its own), so coupling is measured as the motion BEYOND what the drag does by itself, plus
    // parameter-space locality (no other feature's applied value may change).
    const alone = engine.apply({ 'nose.width': b.effective['nose.width'] });
    for (const f of ['face', 'jaw', 'lips', 'eyes']) {
      expect.soft(10 * coupling(a.positions, b.positions, alone.positions, feature(f)), `nose.width drag moves ${f} (mm)`).toBeLessThan(0.15);
    }
    for (const c of engine.controls) {
      if (c.feature === 'nose') continue;
      expect.soft(Math.abs(b.effective[c.id] - a.effective[c.id]), c.id).toBeLessThan(0.01);
    }
  });

  it('control: the same drags on an un-saturated face leave far regions alone (< 0.15 mm)', () => {
    const jaw = feature('jaw');
    for (const [id, v] of [['nose.width', -1], ['brows.height', 1], ['eyes.size', 1]] as [string, number][]) {
      const a = engine.apply({ 'jaw.width': -0.4, [id]: 0 }), b = engine.apply({ 'jaw.width': -0.4, [id]: v });
      expect(10 * maxDisp(a.positions, b.positions, jaw), id).toBeLessThan(0.15);
    }
  });

  it('(all +1 background shows the same coupling, smaller)', () => {
    const a = engine.apply({ ...allAt(engine, 1), 'brows.height': 0 }), b = engine.apply(allAt(engine, 1));
    // Measured 0.30 mm in the face (cheek) region from a brow drag; recorded, not asserted as a bug threshold.
    // CORRECTED: brows are now far less over-limited (0.89 instead of ~0.32), and the brow field itself moves the
    // 'face'-labelled forehead skin above the brow, so coupling is measured beyond the brows' own motion (brow
    // height + the brow tilt it shares a budget with), plus parameter-space locality.
    const own1 = engine.apply({ 'brows.height': b.effective['brows.height'], 'brows.tilt': b.effective['brows.tilt'] });
    const own0 = engine.apply({ 'brows.tilt': a.effective['brows.tilt'] });
    let m = 0;
    for (const i of feature('face')) {
      for (let k = 0; k < 3; k++) {
        const own = own1.positions[3 * i + k] - own0.positions[3 * i + k];
        m = Math.max(m, Math.abs((b.positions[3 * i + k] - a.positions[3 * i + k]) - own));
      }
    }
    expect(10 * m).toBeLessThan(0.5);
    for (const c of engine.controls) if (c.feature !== 'brows') expect(Math.abs(b.effective[c.id] - a.effective[c.id]), c.id).toBeLessThan(0.01);
  });
});
