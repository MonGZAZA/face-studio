/**
 * Turned-head outline (note 89): on a head turned ~50 deg or more the far side's face oval is hidden behind the nose and lips, which form the
 * visible profile. The warp rings then start from that outline and carry its displacement, so the band just outside the nose moves with the
 * nose instead of with the hidden jaw line. Face-on nothing changes.
 */
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { buildWarpMesh, convexHullIdx, propagateRingDisplacement, FACE_VERTEX_COUNT } from './mesh';
import { LIVE_RINGS } from '../live/liveWarp';

const W = 1280, H = 720, S = 24, N = FACE_VERTEX_COUNT;

/** Canonical face turned by yaw degrees, orthographic, as pixel landmarks + depth. */
function project(yawDeg: number) {
  const a = (yawDeg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
  const px = new Float64Array(N * 2), depth = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const x = CANONICAL_POSITIONS[i * 3], y = CANONICAL_POSITIONS[i * 3 + 1], z = CANONICAL_POSITIONS[i * 3 + 2];
    px[i * 2] = W / 2 + S * (c * x + s * z); px[i * 2 + 1] = H / 2 - S * y; depth[i] = -s * x + c * z;
  }
  return { px, depth };
}
const opts = (profile: boolean) => ({ skipBackground: true, ringFractions: LIVE_RINGS, falloff: 'smooth' as const, profile });
/** A displacement field that pushes every face vertex right by 3 px and the nose region by 6 px. */
function field(px: Float64Array, V: number) {
  const dx = new Float64Array(V), dy = new Float64Array(V);
  for (let i = 0; i < N; i++) dx[i] = CANONICAL_POSITIONS[i * 3 + 2] > 3 ? 6 : 3;
  void px;
  return { dx, dy };
}

describe('warp mesh: turned-head outline', () => {
  it('convex hull: corners of a square with points inside', () => {
    const pts = [0, 0, 10, 0, 10, 10, 0, 10, 5, 5, 2, 7, 9, 1];
    expect(convexHullIdx(pts, 7).sort()).toEqual([0, 1, 2, 3]);
  });

  it('face-on and at 30 deg the mesh and its ring displacement are unchanged', () => {
    for (const yaw of [0, 30]) {
      const { px, depth } = project(yaw);
      const a = buildWarpMesh(px, W, H, CANONICAL_TRIANGLES, depth, opts(false));
      const b = buildWarpMesh(px, W, H, CANONICAL_TRIANGLES, depth, opts(true));
      expect(Array.from(b.srcX)).toEqual(Array.from(a.srcX));
      expect(Array.from(b.srcY)).toEqual(Array.from(a.srcY));
      const fa = field(px, a.vertexCount), fb = field(px, b.vertexCount);
      propagateRingDisplacement(a, fa.dx, fa.dy); propagateRingDisplacement(b, fb.dx, fb.dy);
      expect(Array.from(fb.dx)).toEqual(Array.from(fa.dx));
    }
  });

  it('turned 60 deg: the rings start outside the visible profile and follow its displacement', () => {
    const { px, depth } = project(60);
    const m = buildWarpMesh(px, W, H, CANONICAL_TRIANGLES, depth, opts(true));
    const pr = m.profile!;
    const used = Array.from(pr.w).map((w, j) => (w > 0.99 ? j : -1)).filter((j) => j >= 0);
    expect(used.length).toBeGreaterThan(2); // the far side's outline is the nose / lips
    // Every ring vertex on those rays lies outside the hull of all face points.
    const hull = convexHullIdx(px, N);
    const outside = (x: number, y: number) => hull.some((a, h) => {
      const b = hull[(h + 1) % hull.length];
      return (px[b * 2] - px[a * 2]) * (y - px[a * 2 + 1]) - (px[b * 2 + 1] - px[a * 2 + 1]) * (x - px[a * 2]) < 0;
    });
    for (const j of used) expect(outside(m.srcX[m.rings[0].start + j], m.srcY[m.rings[0].start + j])).toBe(true);
    // The nose moves 6 px, the hidden jaw 3 px: the first ring on those rays carries (close to) the nose's 6 px, not the jaw's 3.
    const f = field(px, m.vertexCount);
    propagateRingDisplacement(m, f.dx, f.dy);
    const without = buildWarpMesh(px, W, H, CANONICAL_TRIANGLES, depth, opts(false));
    const g = field(px, without.vertexCount);
    propagateRingDisplacement(without, g.dx, g.dy);
    const mean = (d: Float64Array, start: number) => used.reduce((s, j) => s + d[start + j], 0) / used.length;
    expect(mean(f.dx, m.rings[0].start)).toBeGreaterThan(mean(g.dx, without.rings[0].start) + 1);
  });
});
