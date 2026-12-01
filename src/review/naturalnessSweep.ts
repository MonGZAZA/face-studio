/**
 * Shared by the naturalness continuity review: the slider sweep, and the "power-user session" prevalence run, split in three slices so the
 * slices run in parallel test files (the whole run was 24 s in ONE test, now ~8 s a file).
 */
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import type { EditEngine, EditParams } from '../core/types';
import { createEditEngine } from '../edit';
import { mulberry32 } from '../edit/math';
import { makeModel, maxDisp } from './naturalnessHarness';

export const base = new Float32Array(CANONICAL_POSITIONS);
export const engine = createEditEngine(makeModel(base));
export const ids = engine.controls.map((c) => c.id);

export const POP_MM = 0.25;

export interface Sweep {
  /** Largest mesh change between consecutive steps (mm) and where it happened. */
  maxStepMm: number; at: number;
  /** Largest DROP in |effective| of the dragged control while |v| grows. */
  maxDrop: number; dropAt: number;
  /** Largest per-step change of any OTHER control's effective value. */
  maxOther: number; otherId: string;
}

/** Drags `id` from 0 to +-1 in `step` increments on top of `bg`. */
export function sweep(eng: EditEngine, bg: EditParams, id: string, dir: 1 | -1, natural = true, step = 0.01): Sweep {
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

/** The six power-user sessions (every slider at +-1 with probability 0.5), drawn in order from one seeded generator so slices see the same sessions as one run would. */
export function sessions(): EditParams[] {
  const rnd = mulberry32(7);
  const out: EditParams[] = [];
  for (let t = 0; t < 6; t++) {
    const session: EditParams = {};
    for (const id of ids) if (rnd() < 0.5) session[id] = rnd() < 0.5 ? -1 : 1;
    out.push(session);
  }
  return out;
}

/** Sweeps every slider in both directions over sessions [from, to) in 0.02 steps and counts pops, reversals and yanks of another control. */
export function prevalence(from: number, to: number) {
  const all = sessions();
  let sweeps = 0, pops = 0, reversals = 0, yanks = 0, worst = 0;
  const examples: string[] = [];
  for (let t = from; t < to; t++) {
    const session = all[t];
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
  return { sweeps, pops, reversals, yanks, worstMm: +worst.toFixed(2), examples };
}
