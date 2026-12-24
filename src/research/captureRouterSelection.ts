import type { CapturedView } from '../core/types';

export type CaptureRouterSelection =
  | { ok: true; views: [CapturedView, CapturedView, CapturedView, CapturedView, CapturedView] }
  | { ok: false; reason: 'missing-frontal' | 'missing-side-views' | 'insufficient-yaw-span' };

/** Pick the five full frames that best match the router's frontal, ±35°, and ±60° protocol. */
export function selectCaptureRouterViews(
  views: readonly CapturedView[],
  frontalIndex?: number,
): CaptureRouterSelection {
  const full = views.filter((view) => !view.geometryOnly && view.image.width >= 3 && view.image.height >= 3);
  const hintedFrontal = frontalIndex === undefined ? undefined : views[frontalIndex];
  const frontal = hintedFrontal && !hintedFrontal.geometryOnly && Math.abs(hintedFrontal.yawDeg) <= 12
    ? hintedFrontal
    : full.filter((view) => Math.abs(view.yawDeg) <= 12)
      .sort((a, b) => Math.abs(a.yawDeg) - Math.abs(b.yawDeg))[0];
  if (!frontal) return { ok: false, reason: 'missing-frontal' };

  const chooseSide = (direction: -1 | 1): [CapturedView, CapturedView] | null => {
    const side = full.filter((view) => view !== frontal && direction * view.yawDeg > 8);
    if (side.length < 2) return null;
    let best: [CapturedView, CapturedView] | null = null;
    let bestCost = Infinity;
    for (let first = 0; first < side.length; first++) {
      for (let second = first + 1; second < side.length; second++) {
        const pair = [side[first], side[second]] as const;
        const magnitudes = pair.map((view) => Math.abs(view.yawDeg));
        const separation = Math.abs(magnitudes[0] - magnitudes[1]);
        const farthest = Math.max(...magnitudes);
        if (separation < 12 || farthest < 28) continue;
        const cost = Math.min(
          (magnitudes[0] - 35) ** 2 + (magnitudes[1] - 60) ** 2,
          (magnitudes[1] - 35) ** 2 + (magnitudes[0] - 60) ** 2,
        );
        if (cost < bestCost) { bestCost = cost; best = [pair[0], pair[1]]; }
      }
    }
    if (!best) return null;
    return best.sort((a, b) => Math.abs(a.yawDeg) - Math.abs(b.yawDeg)) as [CapturedView, CapturedView];
  };

  const negative = chooseSide(-1);
  const positive = chooseSide(1);
  if (!negative || !positive) {
    const hasTwoEachSide = full.filter((view) => view.yawDeg < -8).length >= 2 &&
      full.filter((view) => view.yawDeg > 8).length >= 2;
    return { ok: false, reason: hasTwoEachSide ? 'insufficient-yaw-span' : 'missing-side-views' };
  }
  return { ok: true, views: [negative[1], negative[0], frontal, positive[0], positive[1]] };
}
