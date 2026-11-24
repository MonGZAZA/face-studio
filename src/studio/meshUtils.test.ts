import { describe, expect, it } from 'vitest';
import {
  buildRefinePlan, computeNormals, refinePositions, refineLinear, sourceVertices, distanceToLoop, edgeFade, flipRowsOpaque,
} from './meshUtils';
import { BOUNDARY_LOOPS, CANONICAL_POSITIONS, CANONICAL_TRIANGLES, CANONICAL_UVS, VERTEX_COUNT } from '../data/canonicalFace';

/** Octahedron: 6 vertices on the unit sphere, CCW outward. */
const OCTA_P = new Float32Array([1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1]);
const OCTA_T = new Uint16Array([0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5]);

describe('refinement', () => {
  it('builds 4x triangles and one vertex per unique edge', () => {
    const plan = buildRefinePlan(OCTA_T, 6);
    expect(plan.edges.length / 2).toBe(12);
    expect(plan.vertexCount).toBe(18);
    expect(plan.triangles.length).toBe(OCTA_T.length * 4);
    for (let i = 0; i < plan.triangles.length; i++) expect(plan.triangles[i]).toBeLessThan(18);
  });

  it('keeps original vertices and bulges midpoints toward the curved surface', () => {
    const plan = buildRefinePlan(OCTA_T, 6);
    const n = computeNormals(OCTA_P, OCTA_T, 6);
    // Octahedron vertex normals point radially.
    expect(n[0]).toBeCloseTo(1); expect(n[1]).toBeCloseTo(0);
    const r = refinePositions(plan, OCTA_P, n);
    for (let i = 0; i < 18; i++) expect(r[i]).toBe(OCTA_P[i]);
    const flatMid = Math.SQRT1_2; // |(a+b)/2| for two orthogonal unit vectors
    for (let v = 6; v < 18; v++) {
      const len = Math.hypot(r[v * 3], r[v * 3 + 1], r[v * 3 + 2]);
      expect(len).toBeGreaterThan(flatMid + 0.05);
      expect(len).toBeLessThan(1.05);
    }
  });

  it('a flat mesh stays flat', () => {
    const P = new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]);
    const T = new Uint16Array([0, 1, 2, 0, 2, 3]);
    const plan = buildRefinePlan(T, 4);
    const r = refinePositions(plan, P, computeNormals(P, T, 4));
    for (let v = 0; v < plan.vertexCount; v++) expect(Math.abs(r[v * 3 + 2])).toBeLessThan(1e-6);
  });

  it('linear attributes average edge endpoints; sourceVertices maps back', () => {
    const plan = buildRefinePlan(OCTA_T, 6);
    const attr = new Float32Array([0, 1, 2, 3, 4, 5]);
    const r = refineLinear(plan, attr, 1);
    for (let e = 0; e < 12; e++) {
      const [a, b] = sourceVertices(plan, 6 + e);
      expect(r[6 + e]).toBeCloseTo((a + b) / 2);
    }
    expect(sourceVertices(plan, 3)).toEqual([3]);
  });

  it('refines the canonical face without degenerate output', () => {
    const plan = buildRefinePlan(CANONICAL_TRIANGLES, VERTEX_COUNT);
    const r = refinePositions(plan, CANONICAL_POSITIONS, computeNormals(CANONICAL_POSITIONS, CANONICAL_TRIANGLES, VERTEX_COUNT));
    expect(r.every(Number.isFinite)).toBe(true);
    const uv = refineLinear(plan, CANONICAL_UVS, 2);
    expect(uv.length).toBe(plan.vertexCount * 2);
    // Midpoints never move far from their chord (sanity: < 30% of edge length).
    for (let e = 0; e < plan.edges.length / 2; e++) {
      const a = plan.edges[e * 2], b = plan.edges[e * 2 + 1];
      const len = Math.hypot(...[0, 1, 2].map((k) => CANONICAL_POSITIONS[a * 3 + k] - CANONICAL_POSITIONS[b * 3 + k]) as [number, number, number]);
      const off = Math.hypot(...[0, 1, 2].map((k) => r[(VERTEX_COUNT + e) * 3 + k] - (CANONICAL_POSITIONS[a * 3 + k] + CANONICAL_POSITIONS[b * 3 + k]) / 2) as [number, number, number]);
      expect(off).toBeLessThan(len * 0.3 + 1e-6);
    }
  });

  it('canonical normals face the viewer at the nose tip (+Z)', () => {
    const n = computeNormals(CANONICAL_POSITIONS, CANONICAL_TRIANGLES, VERTEX_COUNT);
    expect(n[1 * 3 + 2]).toBeGreaterThan(0.8);
  });
});

describe('silhouette fade', () => {
  it('is 0 on the silhouette and 1 in the face interior', () => {
    const loop = BOUNDARY_LOOPS.silhouette;
    const d = distanceToLoop(CANONICAL_POSITIONS, CANONICAL_TRIANGLES, VERTEX_COUNT, loop);
    const f = edgeFade(d, 1.6);
    for (const i of loop) expect(f[i]).toBe(0);
    expect(f[1]).toBe(1); // nose tip
    expect(f[168]).toBe(1); // nose bridge
    for (let i = 0; i < VERTEX_COUNT; i++) { expect(f[i]).toBeGreaterThanOrEqual(0); expect(f[i]).toBeLessThanOrEqual(1); }
  });
});

describe('texture upload', () => {
  it('flips rows and forces opaque alpha', () => {
    // 1x2 image: top red (alpha 0), bottom blue.
    const src = new Uint8ClampedArray([255, 0, 0, 0, 0, 0, 255, 255]);
    const out = flipRowsOpaque(src, 1, 2, new Uint8Array(8));
    expect(Array.from(out)).toEqual([0, 0, 255, 255, 255, 0, 0, 255]);
  });
});
