/**
 * Pure geometry for the scan overlay: mapping between the (object-fit: cover, optionally mirrored)
 * on-screen video and normalised frame coordinates, and the Face-ID-style tick ring layout.
 */
import type { BinSnapshot } from './captureController';

export interface CoverMapping {
  /** Normalised UNMIRRORED frame coords -> element pixels. */
  toScreen(u: number, v: number): [number, number];
  /** Element pixels -> normalised UNMIRRORED frame coords. */
  toFrame(x: number, y: number): [number, number];
  /** Element pixels per frame pixel. */
  scale: number;
}

/** Mapping for a videoW x videoH frame drawn with object-fit: cover into boxW x boxH, mirrored for a selfie view. */
export function coverMapping(videoW: number, videoH: number, boxW: number, boxH: number, mirror: boolean): CoverMapping {
  const scale = Math.max(boxW / videoW, boxH / videoH);
  const dw = videoW * scale, dh = videoH * scale;
  const ox = (boxW - dw) / 2, oy = (boxH - dh) / 2;
  return {
    scale,
    toScreen: (u, v) => [ox + (mirror ? 1 - u : u) * dw, oy + v * dh],
    toFrame: (x, y) => {
      const u = (x - ox) / dw;
      return [mirror ? 1 - u : u, (y - oy) / dh];
    },
  };
}

export type RingGroup = 'up' | 'screenLeft' | 'down' | 'screenRight' | 'gap';

export interface RingTick {
  /** Screen angle, degrees, 0 = right, counter-clockwise (y up). */
  angle: number;
  group: RingGroup;
  /** Distance rank from the group's centre (0 = centre), for centre-outward filling. */
  rank: number;
  /** Ticks in the group. */
  groupSize: number;
}

/** Arcs (screen angles). Sides are wide (4 bins each), up/down narrower (1 bin each); the gaps light with the frontal bin. */
const ARCS: { group: Exclude<RingGroup, 'gap'>; from: number; to: number; centre: number }[] = [
  { group: 'up', from: 62, to: 118, centre: 90 },
  { group: 'screenLeft', from: 128, to: 232, centre: 180 },
  { group: 'down', from: 242, to: 298, centre: 270 },
  { group: 'screenRight', from: 308, to: 412, centre: 360 },
];

export function ringTicks(count = 72): RingTick[] {
  const ticks: RingTick[] = [];
  for (let i = 0; i < count; i++) {
    const angle = (i * 360) / count;
    let group: RingGroup = 'gap', centre = 0;
    for (const a of ARCS) {
      const ang = angle < a.from ? angle + 360 : angle;
      if (ang >= a.from && ang <= a.to) { group = a.group; centre = a.centre; break; }
    }
    const ang = group === 'screenRight' && angle < 180 ? angle + 360 : angle;
    ticks.push({ angle, group, rank: group === 'gap' ? 0 : Math.abs(ang - centre), groupSize: 0 });
  }
  // Convert angular distance into integer ranks per group.
  for (const g of ['up', 'screenLeft', 'down', 'screenRight', 'gap'] as RingGroup[]) {
    const members = ticks.filter((t) => t.group === g).sort((a, b) => a.rank - b.rank);
    members.forEach((t, k) => { t.rank = k; t.groupSize = members.length; });
  }
  return ticks;
}

/**
 * Which ring group shows a capture side. In a MIRRORED selfie preview the subject's own left appears on
 * the screen's left, so side 'left' (yaw > 0) lights the left arc.
 */
export function groupForSide(side: BinSnapshot['side'], mirrored = true): RingGroup {
  switch (side) {
    case 'left': return mirrored ? 'screenLeft' : 'screenRight';
    case 'right': return mirrored ? 'screenRight' : 'screenLeft';
    case 'up': return 'up';
    case 'down': return 'down';
    case 'center': return 'gap';
  }
}

/** Fraction (0..1) of each ring group that should be lit given the bins. Arcs fill from their centre outward. */
export function groupFill(bins: BinSnapshot[], mirrored = true): Record<RingGroup, number> {
  const total: Record<RingGroup, number> = { up: 0, screenLeft: 0, down: 0, screenRight: 0, gap: 0 };
  const filled: Record<RingGroup, number> = { up: 0, screenLeft: 0, down: 0, screenRight: 0, gap: 0 };
  for (const b of bins) {
    const g = groupForSide(b.side, mirrored);
    total[g]++;
    if (b.filled) filled[g]++;
  }
  const out = { ...total };
  for (const g of Object.keys(total) as RingGroup[]) out[g] = total[g] ? filled[g] / total[g] : 0;
  return out;
}

/** Is a tick lit, given its group's fill fraction? */
export function tickLit(t: RingTick, fill: Record<RingGroup, number>): boolean {
  return t.rank < Math.round(fill[t.group] * t.groupSize);
}

/**
 * Screen angle (degrees, 0 = right, CCW) the head is pointing, for the live pointer on the ring, or null
 * near frontal. Mirrored preview: yaw > 0 (subject's left) points to screen-left.
 */
export function pointerAngle(yawDeg: number, pitchRelDeg: number, mirrored = true): number | null {
  const sx = (mirrored ? -1 : 1) * yawDeg;
  if (Math.hypot(sx, pitchRelDeg) < 4) return null;
  return ((Math.atan2(pitchRelDeg, sx) * 180) / Math.PI + 360) % 360;
}
