/**
 * "Balance proportions": finds a small, natural set of control values that brings a feature's
 * measurements into their typical ranges (the "ideal proportions" suggestion clinic software offers).
 *
 * Greedy coordinate descent over the feature's controls on the engine's own output (natural mode, so
 * the limiter is respected), minimising: how far each target metric is outside its typical range
 * (normalised by the range width) + a small cost per unit of slider movement (prefer subtle changes).
 * Pure (no DOM), so it is unit-testable.
 */
import { computeMetrics, type Metric } from '../analysis/metrics';
import type { EditEngine, EditParams } from '../core/types';

export interface BalanceResult {
  params: EditParams;
  /** Penalty before / after (0 = every target metric in range). */
  before: number;
  after: number;
  /** Target metrics that were out of range before and are in range after. */
  fixed: string[];
}

function penalty(ms: Metric[], targets: string[]): number {
  let p = 0;
  for (const id of targets) {
    const m = ms.find((x) => x.id === id);
    if (!m) continue;
    const w = Math.max(1e-6, m.range[1] - m.range[0]);
    const out = m.value < m.range[0] ? m.range[0] - m.value : m.value > m.range[1] ? m.value - m.range[1] : 0;
    // Aim a little inside the range edge (looks intentional, not borderline).
    const margin = 0.15 * w;
    const soft = m.value < m.range[0] + margin ? m.range[0] + margin - m.value : m.value > m.range[1] - margin ? m.value - (m.range[1] - margin) : 0;
    p += (out / w) * 4 + (soft / w) * 0.5;
  }
  return p;
}

export function balanceFeature(
  engine: Pick<EditEngine, 'apply'>, start: EditParams, controls: string[], targets: string[],
  opts: { iterations?: number; moveCost?: number } = {},
): BalanceResult {
  const iterations = opts.iterations ?? 6;
  const moveCost = opts.moveCost ?? 0.06;
  const evalAt = (p: EditParams) => {
    const r = engine.apply(p);
    const ms = computeMetrics(r.positions);
    let move = 0;
    for (const id of controls) move += Math.abs((p[id] ?? 0) - (start[id] ?? 0));
    return { cost: penalty(ms, targets) + moveCost * move, pen: penalty(ms, targets), ms };
  };
  const p: EditParams = { ...start };
  const first = evalAt(p);
  let best = first;
  for (let it = 0; it < iterations; it++) {
    const step = it < 2 ? 0.3 : it < 4 ? 0.15 : 0.07;
    let improved = false;
    for (const id of controls) {
      for (const dir of [1, -1]) {
        const cur = p[id] ?? 0;
        const next = Math.max(-0.9, Math.min(0.9, cur + dir * step));
        if (next === cur) continue;
        p[id] = next;
        const e = evalAt(p);
        if (e.cost < best.cost - 1e-6) { best = e; improved = true; break; }
        p[id] = cur;
      }
    }
    if (!improved && step <= 0.07) break;
  }
  for (const id of controls) if (Math.abs(p[id] ?? 0) < 0.02) delete p[id];
  const inRange = (ms: Metric[], id: string) => { const m = ms.find((x) => x.id === id); return !!m && m.value >= m.range[0] && m.value <= m.range[1]; };
  const fixed = targets.filter((id) => !inRange(first.ms, id) && inRange(best.ms, id));
  return { params: p, before: first.pen, after: best.pen, fixed };
}

/** Nose: controls the search may use and the measurements it balances. */
export const NOSE_BALANCE = {
  controls: ['nose.bridge', 'nose.radix', 'nose.hump', 'nose.bridgeLower', 'nose.width', 'nose.tipProjection', 'nose.tipRotation', 'nose.tipSize', 'nose.tipWidth', 'nose.length'],
  targets: ['nose-icd', 'goode', 'nasofrontal', 'nasolabial'],
};

/** Profile / lower face: chin and lip position against the E-line and the facial thirds. */
export const PROFILE_BALANCE = {
  controls: ['chin.projection', 'chin.length', 'lips.position', 'face.length'],
  targets: ['eline', 'thirds', 'lower-split'],
};
