/**
 * REVIEW (naturalness lens): adversarial geometry checks of the edit engine on several different faces.
 *
 * Every metric is computed independently of the engine's own guards (see naturalnessHarness.ts).
 * Tests whose name starts with "BUG:" document a reproduced problem and are expected to FAIL until fixed.
 */
import { beforeAll, describe, expect, it } from 'vitest';
import type { EditEngine, EditParams } from '../core/types';
import { createEditEngine } from '../edit';
import { mulberry32 } from '../edit/math';
import { allFaces, type NamedFace } from './naturalnessFaces';
import {
  allAt, displacementAsymmetry, frameOf, maxDisp, measure, meshQuality, N, newFrontalOverlapDepthMm, vtx,
} from './naturalnessHarness';
import { MIRROR_MAP } from '../data/canonicalFace';

let faces: (NamedFace & { engine: EditEngine })[] = [];

beforeAll(async () => {
  faces = (await allFaces()).map((f) => ({ ...f, engine: createEditEngine(f.model) }));
}, 120_000);

/** Adversarial combinations a curious user will try ("make me an alien"). */
function adversarialCombos(engine: EditEngine): [string, EditParams][] {
  return [
    ['all +1', allAt(engine, 1)],
    ['all -1', allAt(engine, -1)],
    ['alien: huge eyes, tiny nose, wide mouth, pointy chin', {
      'eyes.size': 1, 'eyes.spacing': 1, 'nose.width': -1, 'nose.tipSize': -1, 'lips.width': 1,
      'face.vline': 1, 'chin.width': -1, 'jaw.width': -1,
    }],
    ['short philtrum: long droopy nose + high full mouth', { 'nose.length': 1, 'nose.tipRotation': -1, 'lips.position': 1, 'lips.upper': 1 }],
    ['crushed brow-eye gap', { 'eyes.height': 1, 'eyes.size': 1, 'brows.height': -1, 'brows.tilt': -1 }],
    ['collapsed lower face', { 'face.length': -1, 'chin.length': -1, 'lips.position': -1, 'lips.lower': 1 }],
    ['pinhead lower face', { 'face.width': -1, 'jaw.width': -1, 'face.vline': 1, 'chin.width': -1, 'face.cheekFullness': -1, 'jaw.angle': 1 }],
    ['ski-jump nose', { 'nose.bridge': -1, 'nose.tipProjection': 1, 'nose.tipRotation': 1, 'nose.length': -1, 'nose.tipSize': 1 }],
    ['witch chin', { 'chin.projection': 1, 'chin.length': 1, 'chin.width': -1, 'face.length': 1, 'lips.corners': -1 }],
  ];
}

describe('natural mode never produces a broken surface (independent metrics, 7 faces)', () => {
  it('single controls at +-1: no flips, bounded stretch, no new frontal folds', () => {
    for (const { name, model, engine } of faces) {
      const f = frameOf(model.positions);
      for (const c of engine.controls) {
        for (const v of [-1, 1]) {
          const r = engine.apply({ [c.id]: v });
          const q = meshQuality(model.positions, r.positions, f);
          const tag = `${name} ${c.id}=${v}`;
          expect(q.flips3d, tag).toBe(0);
          expect(q.frontalFlips, tag).toBe(0);
          expect(q.maxNormalTurnDeg, tag).toBeLessThan(35);
          expect(q.minAreaRatio, tag).toBeGreaterThan(0.6);
          expect(q.maxAreaRatio, tag).toBeLessThan(1.6);
          expect(q.maxEdgeStretch, tag).toBeLessThan(1.6);
          expect(maxDisp(r.positions, model.positions) * 10, tag).toBeLessThan(7 * (f.ipd / 6.32)); // < 7 mm (average face) anywhere
        }
      }
    }
  });

  it('adversarial combinations: no flips, no folds deeper than 0.2 mm, plausible displacement', () => {
    for (const { name, model, engine } of faces) {
      const f = frameOf(model.positions);
      for (const [label, params] of adversarialCombos(engine)) {
        const r = engine.apply(params);
        const q = meshQuality(model.positions, r.positions, f);
        const tag = `${name} / ${label}`;
        expect(q.flips3d, tag).toBe(0);
        expect(q.frontalFlips, tag).toBe(0);
        expect(q.minAreaRatio, tag).toBeGreaterThanOrEqual(0.6 - 1e-6);
        expect(q.maxAreaRatio, tag).toBeLessThan(1.6);
        // Nostril-sill micro folds of ~0.03-0.14 mm exist (nose.length/tipRotation at -1); anything bigger is visible.
        expect(newFrontalOverlapDepthMm(model.positions, r.positions, f), tag).toBeLessThan(0.2);
        expect(maxDisp(r.positions, model.positions) * 10, tag).toBeLessThan(8 * (f.ipd / 6.32));
      }
    }
  });

  it('adversarial combinations keep every anthropometric ratio within +-15% of the person (except the gap below)', () => {
    for (const { name, model, engine } of faces) {
      const f = frameOf(model.positions);
      const p0 = measure(model.positions, f);
      for (const [label, params] of adversarialCombos(engine)) {
        if (label === 'crushed brow-eye gap') continue; // covered by its own BUG test
        const p1 = measure(engine.apply(params).positions, f);
        for (const k of Object.keys(p0) as (keyof typeof p0)[]) {
          if (k === 'philtrumCm' || k === 'upperLipLowerFace') continue; // a 3 mm lip lift is a real procedure; checked below
          const rel = Math.abs(p1[k] - p0[k]) / Math.abs(p0[k]);
          expect(rel, `${name} / ${label}: ${k} ${p0[k].toFixed(3)} -> ${p1[k].toFixed(3)}`).toBeLessThan(0.15);
        }
        // Philtrum: never shorter than 9 mm or shortened by more than 4 mm (beyond any lip lift).
        expect(p1.philtrumCm * 10, `${name} / ${label} philtrum`).toBeGreaterThan(9 * (f.ipd / 6.32));
        expect((p0.philtrumCm - p1.philtrumCm) * 10, `${name} / ${label} philtrum`).toBeLessThan(4 * (f.ipd / 6.32));
      }
    }
  });

  it('BUG: "crushed brow-eye gap" — natural mode squeezes the upper lid to the HARD mesh limit and is no safer than free mode', () => {
    // eyes.height +1, eyes.size +1, brows.height -1, brows.tilt -1.
    // Measured on the canonical face: natural -> min triangle area ratio 0.600 (exactly validity.AREA_MIN),
    // edges compressed to 61% (stretch 1.63), brow-to-lid height 0.341 -> 0.260 IPD (-24%, ~5 mm), score 56.7.
    // Free mode gives brow-lid 0.262 — natural mode is MORE extreme than free mode for this combination.
    const params: EditParams = { 'eyes.height': 1, 'eyes.size': 1, 'brows.height': -1, 'brows.tilt': -1 };
    for (const { name, model, engine } of faces) {
      const f = frameOf(model.positions);
      const nat = engine.apply(params);
      const free = engine.apply(params, { natural: false });
      const q = meshQuality(model.positions, nat.positions, f);
      const p0 = measure(model.positions, f).browEyeIpd;
      const pn = measure(nat.positions, f).browEyeIpd;
      const pf = measure(free.positions, f).browEyeIpd;
      // Natural mode should keep a margin from the hard mesh guard...
      expect.soft(q.minAreaRatio, `${name} min area ratio (natural)`).toBeGreaterThan(0.65);
      expect.soft(q.maxEdgeStretch, `${name} edge compression (natural)`).toBeLessThan(1.5);
      // ...should not shrink the brow-to-lid height by more than 20%...
      expect.soft((p0 - pn) / p0, `${name} brow-lid ${p0.toFixed(3)} -> ${pn.toFixed(3)}`).toBeLessThan(0.2);
      // ...and must never be more extreme than free mode.
      expect.soft(pn, `${name} natural brow-lid ${pn.toFixed(3)} vs free ${pf.toFixed(3)}`).toBeGreaterThanOrEqual(pf - 1e-4);
    }
  });
});

describe('symmetry and person-preservation', () => {
  it('random natural edits are mirror-symmetric on symmetric faces (incl. 0.8x / 1.25x)', () => {
    const rnd = mulberry32(31337);
    for (const { name, model, engine, symmetric } of faces) {
      if (!symmetric) continue;
      const f = frameOf(model.positions);
      for (let t = 0; t < 25; t++) {
        const p: EditParams = {};
        for (const c of engine.controls) if (rnd() < 0.5) p[c.id] = rnd() * 2 - 1;
        const r = engine.apply(p);
        expect(displacementAsymmetry(model.positions, r.positions, f), `${name} #${t}`).toBeLessThan(1e-4);
      }
    }
  });

  it('an asymmetric person keeps their own asymmetry (edits neither fix nor amplify it)', () => {
    const asym = faces.find((f) => f.name === 'asymmetric')!;
    const f = frameOf(asym.model.positions);
    // Mirror asymmetry (cm) of a mesh, measured in the base frame.
    const asymOf = (p: ArrayLike<number>) => {
      let s = 0;
      for (let i = 0; i < N; i++) {
        const a = vtx(p, i), b = vtx(p, MIRROR_MAP[i]);
        const da = [a[0] - f.o[0], a[1] - f.o[1], a[2] - f.o[2]], db = [b[0] - f.o[0], b[1] - f.o[1], b[2] - f.o[2]];
        const dot = (d: number[], e: number[]) => d[0] * e[0] + d[1] * e[1] + d[2] * e[2];
        s += Math.abs(dot(da, f.ex) + dot(db, f.ex)) + Math.abs(dot(da, f.ey) - dot(db, f.ey));
      }
      return s / N;
    };
    const a0 = asymOf(asym.model.positions);
    for (const [label, combo] of adversarialCombos(asym.engine)) {
      // face.symmetry exists precisely to fix asymmetry; every other edit must preserve it.
      const params = { ...combo, 'face.symmetry': 0 };
      const a1 = asymOf(asym.engine.apply(params).positions);
      expect(Math.abs(a1 - a0) / a0, label).toBeLessThan(0.05);
    }
  });

  it('the same params give a proportionally identical result on 0.8x and 1.25x faces', () => {
    const c = faces.find((f) => f.name === 'canonical')!;
    for (const name of ['canonical-0.8x', 'canonical-1.25x']) {
      const s = faces.find((f) => f.name === name)!;
      const k = frameOf(s.model.positions).ipd / frameOf(c.model.positions).ipd;
      for (const [label, params] of adversarialCombos(c.engine)) {
        const rc = c.engine.apply(params), rs = s.engine.apply(params);
        expect(rs.naturalness, `${name} ${label}`).toBeCloseTo(rc.naturalness, 1);
        expect(maxDisp(rs.positions, s.model.positions), `${name} ${label}`).toBeCloseTo(k * maxDisp(rc.positions, c.model.positions), 3);
      }
    }
  });
});
