import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES, CANONICAL_UVS, MIRROR_MAP, VERTEX_COUNT } from '../data/canonicalFace';
import type { EditParams, FaceModel } from '../core/types';
import { createEditEngine, NATURAL_FLOOR } from './index';
import { buildFrame } from './frame';
import { mulberry32, softKnee } from './math';
import { countInvalid, initValidity, type ValidityRef } from './validity';
import { PROPORTIONS, initProportions, measureAll, proportionExcess } from './proportions';

const N = VERTEX_COUNT;

function makeModel(positions: Float32Array): FaceModel {
  return {
    positions,
    uvs: CANONICAL_UVS,
    triangles: CANONICAL_TRIANGLES,
    texture: { width: 1, height: 1, data: new Uint8ClampedArray(4) },
    coverage: new Uint8Array(1),
    source: 'sample',
    stats: { viewsUsed: 0, yawRangeDeg: [0, 0], meanResidualCm: 0 },
  };
}

function transformed(scale: number, rot?: { yaw: number; pitch: number; roll: number }, t: [number, number, number] = [0, 0, 0]) {
  const out = new Float32Array(N * 3);
  const R = rotation(rot ?? { yaw: 0, pitch: 0, roll: 0 });
  for (let i = 0; i < N; i++) {
    const x = CANONICAL_POSITIONS[3 * i] * scale, y = CANONICAL_POSITIONS[3 * i + 1] * scale, z = CANONICAL_POSITIONS[3 * i + 2] * scale;
    for (let k = 0; k < 3; k++) out[3 * i + k] = R[k][0] * x + R[k][1] * y + R[k][2] * z + t[k];
  }
  return { positions: out, R };
}

function rotation({ yaw, pitch, roll }: { yaw: number; pitch: number; roll: number }): number[][] {
  const d = Math.PI / 180;
  const cy = Math.cos(yaw * d), sy = Math.sin(yaw * d), cp = Math.cos(pitch * d), sp = Math.sin(pitch * d);
  const cr = Math.cos(roll * d), sr = Math.sin(roll * d);
  const Ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]];
  const Rx = [[1, 0, 0], [0, cp, -sp], [0, sp, cp]];
  const Rz = [[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]];
  const mul = (a: number[][], b: number[][]) => a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]));
  return mul(Rz, mul(Ry, Rx));
}

function displacement(res: Float32Array, base: ArrayLike<number>): Float64Array {
  const d = new Float64Array(N * 3);
  for (let k = 0; k < N * 3; k++) d[k] = res[k] - base[k];
  return d;
}

const magAt = (d: Float64Array, i: number) => Math.hypot(d[3 * i], d[3 * i + 1], d[3 * i + 2]);

function validityFor(pos: ArrayLike<number>): ValidityRef {
  const f = buildFrame(pos);
  return initValidity(pos, CANONICAL_TRIANGLES, f.ez, f.scale);
}

const engine = createEditEngine(makeModel(new Float32Array(CANONICAL_POSITIONS)));
const baseRef = validityFor(CANONICAL_POSITIONS);
const allIds = engine.controls.map((c) => c.id);
/**
 * Anatomical shape controls. Texture-only controls (eyelid crease, dimples) never move the mesh, and
 * face.symmetry is zero on a symmetric face; it has its own tests in symmetry.test.ts.
 */
const ids = engine.controls.filter((c) => !c.textureOnly && c.id !== 'face.symmetry').map((c) => c.id);

function randomParams(rnd: () => number, density: number, extreme: boolean): EditParams {
  const p: EditParams = {};
  for (const id of ids) {
    if (rnd() > density) continue;
    p[id] = extreme ? (rnd() < 0.5 ? -1 : 1) : rnd() * 2 - 1;
  }
  return p;
}

// ---------------------------------------------------------------------------------------------

describe('catalogue', () => {
  it('exposes ~25+ well-formed controls grouped into the six shape features', () => {
    expect(engine.controls.length).toBeGreaterThanOrEqual(25);
    expect(new Set(ids).size).toBe(ids.length);
    for (const c of engine.controls) {
      expect(c.label.length).toBeGreaterThan(0);
      expect(c.hint.length).toBeGreaterThan(5);
      if (!c.textureOnly && !c.positiveOnly) expect(c.rangeLabel).toMatch(/±/);
      expect(c.softLimit).toBeGreaterThan(0);
      expect(c.softLimit).toBeLessThanOrEqual(1);
    }
    expect(engine.features.map((f) => f.id).sort()).toEqual(['brows', 'eyes', 'face', 'jaw', 'lips', 'nose']);
    const grouped = engine.features.flatMap((f) => f.controlIds);
    expect(grouped.sort()).toEqual([...allIds].sort());
    for (const f of engine.features) {
      for (const id of f.controlIds) expect(engine.controls.find((c) => c.id === id)!.feature).toBe(f.id);
    }
  });

  it('has 5-6 presets that only use known controls with values inside the slider range', () => {
    expect(engine.presets.length).toBeGreaterThanOrEqual(5);
    for (const p of engine.presets) {
      expect(p.label.length).toBeGreaterThan(0);
      for (const [id, v] of Object.entries(p.params)) {
        expect(allIds).toContain(id);
        expect(Math.abs(v)).toBeLessThanOrEqual(1); // sizes follow the typical surgical amounts (note 91), not 'subtle' fractions
      }
    }
  });
});

describe('identity', () => {
  it('zero / empty / unknown params return the base mesh exactly', () => {
    for (const params of [{}, Object.fromEntries(ids.map((id) => [id, 0])), { 'not.a.control': 1 }, { 'nose.width': NaN }]) {
      for (const natural of [true, false]) {
        const r = engine.apply(params, { natural });
        expect(r.positions).toEqual(new Float32Array(CANONICAL_POSITIONS));
        expect(r.naturalness).toBe(100);
        expect(r.notes).toEqual([]);
        for (const id of ids) expect(r.effective[id]).toBe(0);
      }
    }
  });

  it('does not mutate the model positions', () => {
    const pos = new Float32Array(CANONICAL_POSITIONS);
    const e = createEditEngine(makeModel(pos));
    e.apply({ 'nose.width': 1, 'chin.projection': 1 });
    expect(pos).toEqual(new Float32Array(CANONICAL_POSITIONS));
  });
});

// Landmarks that must move noticeably (>= 30% of the control's max displacement) and landmarks that
// must stay essentially still (< 3%). Canonical landmark ids, subject-left/right as in LM.
const LOCALITY: Record<string, { moves: number[]; still: number[] }> = {
  'face.width': { moves: [93, 323], still: [1, 159, 0, 152, 10, 168] },
  'face.length': { moves: [152, 175], still: [10, 159, 168, 6, 105] },
  'face.vline': { moves: [136, 365], still: [1, 159, 10, 152, 0] },
  'face.cheekbones': { moves: [117, 346], still: [1, 0, 152, 159, 10] },
  'face.cheekFullness': { moves: [192, 416], still: [1, 0, 152, 159, 10] },
  'jaw.width': { moves: [58, 172, 288], still: [1, 0, 152, 159, 10] },
  'jaw.angle': { moves: [172, 397], still: [1, 0, 152, 159, 10] },
  'chin.projection': { moves: [199, 175, 152], still: [0, 1, 159, 172, 13] },
  'chin.length': { moves: [152, 175], still: [0, 1, 159, 13, 10] },
  'chin.width': { moves: [176, 400], still: [0, 1, 159, 10, 61] },
  'nose.bridge': { moves: [6, 197, 195], still: [152, 0, 159, 9, 133, 61] },
  'nose.width': { moves: [129, 358], still: [1, 152, 159, 0, 61, 6] },
  'nose.tipProjection': { moves: [4, 1], still: [168, 152, 0, 159, 61] },
  'nose.tipRotation': { moves: [4, 1], still: [168, 152, 0, 159, 61] },
  'nose.tipSize': { moves: [44, 274], still: [168, 152, 0, 159, 61] },
  'nose.length': { moves: [4, 1], still: [10, 152, 159, 0, 61] },
  'eyes.size': { moves: [33, 263, 133], still: [1, 0, 152, 105, 334, 6] },
  'eyes.spacing': { moves: [33, 133, 159], still: [1, 6, 0, 152, 105] },
  'eyes.height': { moves: [33, 133, 159], still: [1, 6, 0, 152, 105] },
  'eyes.tilt': { moves: [33, 263], still: [1, 0, 152, 105, 6] },
  'brows.height': { moves: [105, 334, 70], still: [159, 386, 1, 0, 152, 10] },
  'brows.tilt': { moves: [70, 300], still: [159, 386, 1, 0, 152, 10, 107] },
  'lips.upper': { moves: [0], still: [17, 1, 152, 159, 2] },
  'lips.lower': { moves: [17], still: [0, 1, 152, 159, 2] },
  'lips.width': { moves: [61, 291], still: [0, 1, 152, 159, 6] },
  'lips.position': { moves: [0, 17, 13, 14], still: [1, 152, 159, 10] },
  'lips.corners': { moves: [61, 291], still: [0, 1, 152, 159] },
  'lips.philtrum': { moves: [0, 13], still: [1, 152, 159, 2, 17] },
  'lips.cupidBow': { moves: [37, 267], still: [1, 152, 159, 61, 17, 13] },
  'face.forehead': { moves: [151, 337, 108], still: [1, 0, 152, 159, 105, 334] },
  'face.temples': { moves: [251, 21], still: [1, 0, 152, 159, 10, 168] },
  'face.midface': { moves: [330, 101], still: [1, 0, 152, 159, 10, 61] },
  'face.nasolabial': { moves: [203, 423], still: [1, 0, 152, 159, 10, 61] },
  'face.jowls': { moves: [365, 136], still: [1, 0, 152, 159, 10, 61] },
  'nose.radix': { moves: [168], still: [1, 0, 152, 159, 4, 197] },
  'nose.hump': { moves: [197], still: [1, 0, 152, 159, 168, 4] },
  'nose.bridgeWidth': { moves: [188, 412], still: [1, 0, 152, 159, 168, 6] },
  'nose.bridgeLower': { moves: [195, 5], still: [168, 6, 1, 0, 152, 159] },
  'nose.supratip': { moves: [5], still: [168, 6, 197, 1, 0, 152, 159] },
  'nose.tipWidth': { moves: [237, 457], still: [168, 6, 64, 294, 0, 152, 159] },
  'nose.tipDefinition': { moves: [4], still: [168, 6, 197, 0, 152, 159] },
  'nose.columella': { moves: [94], still: [4, 168, 0, 152, 159, 64, 294] },
  'nose.nostrilFlare': { moves: [64, 294], still: [1, 4, 168, 0, 152, 159, 2] },
  'eyes.opening': { moves: [27, 257], still: [1, 0, 152, 105, 334, 6] },
  'eyes.innerCorner': { moves: [133, 362], still: [1, 0, 152, 33, 263, 6] },
  'eyes.outerCorner': { moves: [33, 263], still: [1, 0, 152, 133, 362, 6] },
  'eyes.underEye': { moves: [119, 348], still: [1, 0, 152, 159, 133, 33] },
};

describe('locality', () => {
  it('has a locality expectation for every control', () => {
    expect(Object.keys(LOCALITY).sort()).toEqual([...ids].sort());
  });

  for (const id of Object.keys(LOCALITY)) {
    it(`${id} moves its own region and nothing far away`, () => {
      for (const v of [1, -1]) {
        const r = engine.apply({ [id]: v }, { natural: false });
        const d = displacement(r.positions, CANONICAL_POSITIONS);
        let mx = 0;
        for (let i = 0; i < N; i++) mx = Math.max(mx, magAt(d, i));
        expect(mx).toBeGreaterThan(0.01); // > 0.1 mm
        expect(mx).toBeLessThan(0.75);    // < 7.5 mm: plausible procedure scale
        for (const i of LOCALITY[id].moves) expect(magAt(d, i) / mx, `${id} should move ${i}`).toBeGreaterThan(0.3);
        for (const i of LOCALITY[id].still) expect(magAt(d, i) / mx, `${id} should not move ${i}`).toBeLessThan(0.03);
      }
    });
  }

  it('controls are linear in their value (single control, free mode)', () => {
    for (const id of ids) {
      const a = displacement(engine.apply({ [id]: 0.3 }, { natural: false }).positions, CANONICAL_POSITIONS);
      const b = displacement(engine.apply({ [id]: 0.6 }, { natural: false }).positions, CANONICAL_POSITIONS);
      for (let k = 0; k < N * 3; k++) expect(Math.abs(b[k] - 2 * a[k])).toBeLessThan(2e-5);
    }
  });
});

describe('symmetry', () => {
  it('every control produces a left/right mirrored displacement', () => {
    for (const id of ids) {
      const d = displacement(engine.apply({ [id]: 1 }, { natural: false }).positions, CANONICAL_POSITIONS);
      for (let i = 0; i < N; i++) {
        const m = MIRROR_MAP[i];
        expect(Math.abs(d[3 * i] + d[3 * m])).toBeLessThan(1e-5);
        expect(Math.abs(d[3 * i + 1] - d[3 * m + 1])).toBeLessThan(1e-5);
        expect(Math.abs(d[3 * i + 2] - d[3 * m + 2])).toBeLessThan(1e-5);
      }
    }
  });

  it('a random combination stays symmetric (including overlap smoothing and limiting)', () => {
    const rnd = mulberry32(99);
    for (let t = 0; t < 20; t++) {
      const d = displacement(engine.apply(randomParams(rnd, 0.5, false)).positions, CANONICAL_POSITIONS);
      for (let i = 0; i < N; i++) {
        const m = MIRROR_MAP[i];
        expect(Math.abs(d[3 * i] + d[3 * m])).toBeLessThan(1e-5);
        expect(Math.abs(d[3 * i + 1] - d[3 * m + 1])).toBeLessThan(1e-5);
      }
    }
  });

  it('featureOfVertex is symmetric, total, and sensible on key landmarks', () => {
    const counts: Record<string, number> = {};
    for (let i = 0; i < N; i++) {
      const f = engine.featureOfVertex(i);
      counts[f] = (counts[f] ?? 0) + 1;
      expect(engine.featureOfVertex(MIRROR_MAP[i])).toBe(f);
    }
    for (const f of ['face', 'eyes', 'brows', 'nose', 'lips', 'jaw']) expect(counts[f]).toBeGreaterThan(5);
    const expectFeature: [number, string][] = [
      [1, 'nose'], [4, 'nose'], [6, 'nose'], [129, 'nose'], [358, 'nose'],
      [0, 'lips'], [17, 'lips'], [13, 'lips'], [61, 'lips'], [291, 'lips'],
      [33, 'eyes'], [133, 'eyes'], [159, 'eyes'], [145, 'eyes'], [263, 'eyes'],
      [105, 'brows'], [70, 'brows'], [334, 'brows'],
      [152, 'jaw'], [175, 'jaw'], [172, 'jaw'], [397, 'jaw'], [136, 'jaw'],
      [10, 'face'], [151, 'face'], [50, 'face'], [280, 'face'], [234, 'face'],
    ];
    for (const [i, f] of expectFeature) expect(engine.featureOfVertex(i), `vertex ${i}`).toBe(f);
  });
});

describe('naturalness guarantees', () => {
  it('every control alone at ±1 (natural) is valid, natural and keeps its direction', () => {
    for (const id of ids) {
      for (const v of [-1, -0.5, 0.5, 1]) {
        const r = engine.apply({ [id]: v });
        expect(countInvalid(r.positions, baseRef), `${id}=${v}`).toBe(0);
        expect(r.naturalness).toBeGreaterThanOrEqual(NATURAL_FLOOR);
        const e = r.effective[id];
        expect(Math.sign(e)).toBe(Math.sign(v));
        expect(Math.abs(e)).toBeLessThanOrEqual(Math.abs(v) + 1e-12);
        expect(Math.abs(e)).toBeGreaterThan(0.6 * Math.abs(softKnee(v, 0.65, 1.1)));
      }
    }
  });

  it('small edits pass through untouched (below the soft knee)', () => {
    const r = engine.apply({ 'nose.width': -0.3, 'eyes.size': 0.2, 'chin.projection': 0.4 });
    expect(r.effective['nose.width']).toBeCloseTo(-0.3, 10);
    expect(r.effective['eyes.size']).toBeCloseTo(0.2, 10);
    expect(r.effective['chin.projection']).toBeCloseTo(0.4, 10);
    expect(r.notes).toEqual([]);
    expect(r.naturalness).toBeGreaterThan(85);
  });

  it('hundreds of seeded random combinations stay valid and natural', () => {
    const rnd = mulberry32(12345);
    for (let t = 0; t < 300; t++) {
      const extreme = t % 3 === 0;
      const params = randomParams(rnd, t % 2 ? 0.35 : 0.8, extreme);
      const r = engine.apply(params);
      expect(countInvalid(r.positions, baseRef), `combo ${t}`).toBe(0);
      expect(r.naturalness).toBeGreaterThanOrEqual(NATURAL_FLOOR);
      for (const id of ids) {
        const raw = params[id] ?? 0;
        const e = r.effective[id];
        expect(e).toBeGreaterThanOrEqual(-1);
        expect(e).toBeLessThanOrEqual(1);
        expect(Math.abs(e)).toBeLessThanOrEqual(Math.abs(raw) + 1e-12);
        if (e !== 0) expect(Math.sign(e)).toBe(Math.sign(raw));
      }
      for (const v of r.positions) expect(Number.isFinite(v)).toBe(true);
    }
  });

  it('natural mode reins in extreme combinations while free mode keeps them (but stays valid)', () => {
    const rnd = mulberry32(4242);
    let natSum = 0, freeSum = 0, rawSum = 0;
    for (let t = 0; t < 60; t++) {
      const params = randomParams(rnd, 1, true);
      const nat = engine.apply(params);
      const free = engine.apply(params, { natural: false });
      expect(countInvalid(free.positions, baseRef)).toBe(0);
      expect(countInvalid(nat.positions, baseRef)).toBe(0);
      expect(nat.notes.length).toBeGreaterThan(0);
      expect(nat.naturalness).toBeGreaterThan(free.naturalness);
      for (const id of ids) {
        natSum += Math.abs(nat.effective[id]);
        freeSum += Math.abs(free.effective[id]);
        rawSum += Math.abs(params[id] ?? 0);
        // Free mode only backs off for mesh validity: never amplifies, never flips.
        expect(Math.abs(free.effective[id])).toBeLessThanOrEqual(Math.abs(params[id] ?? 0) + 1e-12);
      }
    }
    expect(natSum).toBeLessThan(0.6 * freeSum);
    expect(freeSum).toBeGreaterThan(0.6 * rawSum);
  });

  it('free mode applies a single full-strength control exactly', () => {
    for (const id of ['nose.bridge', 'chin.projection', 'eyes.size', 'face.vline']) {
      const r = engine.apply({ [id]: 1 }, { natural: false });
      expect(r.effective[id]).toBe(1);
    }
  });

  it('proportion guard: big eyes set wide apart get limited with a proportion note', () => {
    const r = engine.apply({ 'eyes.size': -1, 'eyes.spacing': 1 });
    expect(r.notes.some((n) => /Eyes limited to keep proportions natural/.test(n))).toBe(true);
    expect(Math.abs(r.effective['eyes.spacing'])).toBeLessThan(0.85);
  });

  it('combination guard: many simultaneous large edits are scaled back with notes', () => {
    const all = Object.fromEntries(ids.map((id) => [id, 1]));
    const r = engine.apply(all);
    expect(r.naturalness).toBeGreaterThanOrEqual(NATURAL_FLOOR);
    // The limiter's own energy sits right at the floor; the displayed score may read a little higher
    // because 27 small edits look less different than their slider values suggest.
    expect(r.naturalness).toBeLessThan(NATURAL_FLOOR + 12);
    expect(r.notes.length).toBeGreaterThan(2);
    for (const id of ids) expect(r.effective[id]).toBeGreaterThan(0.1);
  });

  it('clamping is smooth: dragging a slider gives gentle resistance, never jumps', () => {
    const others: EditParams = { 'nose.bridge': 0.8, 'chin.projection': 0.8, 'face.vline': 0.8, 'lips.upper': 0.7, 'eyes.tilt': 0.7 };
    for (const id of ['eyes.size', 'nose.width', 'jaw.width']) {
      let prevE = 0, prevScore = engine.apply(others).naturalness;
      for (let v = 0.01; v <= 1.0001; v += 0.01) {
        const r = engine.apply({ ...others, [id]: id === 'nose.width' ? -v : v });
        const e = Math.abs(r.effective[id]);
        expect(e - prevE, `${id} at ${v.toFixed(2)}`).toBeGreaterThan(-0.015); // (almost) monotone
        expect(Math.abs(e - prevE)).toBeLessThan(0.03);                        // no jumps
        expect(Math.abs(r.naturalness - prevScore)).toBeLessThan(3);
        for (const [oid, ov] of Object.entries(others)) {
          expect(r.effective[oid]).toBeGreaterThan(0.3 * ov); // others are never wiped out
        }
        prevE = e;
        prevScore = r.naturalness;
      }
    }
  });

  it('presets are natural-mode safe and applied as authored', () => {
    for (const p of engine.presets) {
      const r = engine.apply(p.params);
      expect(r.notes, p.id).toEqual([]);
      expect(r.naturalness).toBeGreaterThan(80);
      expect(countInvalid(r.positions, baseRef)).toBe(0);
      for (const [id, v] of Object.entries(p.params)) expect(r.effective[id]).toBeCloseTo(v, 6);
    }
  });
});

describe('robustness', () => {
  it('displacements scale with the face (0.8x / 1.2x)', () => {
    const params: EditParams = { 'nose.width': -0.7, 'chin.projection': 0.6, 'eyes.size': 0.5, 'face.vline': 0.8, 'lips.upper': 0.5 };
    for (const natural of [true, false]) {
      const ref = engine.apply(params, { natural });
      const dRef = displacement(ref.positions, CANONICAL_POSITIONS);
      for (const k of [0.8, 1.2]) {
        const { positions } = transformed(k);
        const e = createEditEngine(makeModel(positions));
        const r = e.apply(params, { natural });
        const d = displacement(r.positions, positions);
        for (let i = 0; i < N * 3; i++) expect(Math.abs(d[i] - k * dRef[i])).toBeLessThan(2e-5);
        expect(r.naturalness).toBeCloseTo(ref.naturalness, 1);
        for (const id of ids) expect(r.effective[id]).toBeCloseTo(ref.effective[id], 4);
      }
    }
  });

  it('is pose invariant: a rotated + translated scan gets the same edit in its own frame', () => {
    const params: EditParams = { 'nose.bridge': 0.6, 'jaw.width': -0.6, 'eyes.tilt': 0.5, 'lips.corners': 0.5 };
    const dRef = displacement(engine.apply(params).positions, CANONICAL_POSITIONS);
    const { positions, R } = transformed(1, { yaw: 18, pitch: -8, roll: 6 }, [3, -2, 40]);
    const r = createEditEngine(makeModel(positions)).apply(params);
    const d = displacement(r.positions, positions);
    for (let i = 0; i < N; i++) {
      // Back-rotate: R^T d
      for (let k = 0; k < 3; k++) {
        const back = R[0][k] * d[3 * i] + R[1][k] * d[3 * i + 1] + R[2][k] * d[3 * i + 2];
        expect(Math.abs(back - dRef[3 * i + k])).toBeLessThan(2e-4);
      }
    }
  });

  it('works for differently shaped faces (wide/narrow, long/short, flat/deep profile)', () => {
    // Anisotropic variations about the nose bridge stand in for different people.
    const shapes: [number, number, number][] = [[1.12, 0.95, 0.9], [0.9, 1.08, 1.1], [1.0, 1.0, 0.8], [1.05, 0.92, 1.2]];
    const rnd = mulberry32(31);
    for (const [sx, sy, sz] of shapes) {
      const pos = new Float32Array(N * 3);
      for (let i = 0; i < N; i++) {
        pos[3 * i] = CANONICAL_POSITIONS[3 * i] * sx;
        pos[3 * i + 1] = CANONICAL_POSITIONS[3 * i + 1] * sy;
        pos[3 * i + 2] = CANONICAL_POSITIONS[3 * i + 2] * sz;
      }
      const e = createEditEngine(makeModel(pos));
      const ref = validityFor(pos);
      for (const p of e.presets) {
        const r = e.apply(p.params);
        expect(countInvalid(r.positions, ref), `${p.id} on ${sx},${sy},${sz}`).toBe(0);
        expect(r.naturalness).toBeGreaterThan(75);
      }
      for (let t = 0; t < 40; t++) {
        const r = e.apply(randomParams(rnd, 0.7, t % 2 === 0));
        expect(countInvalid(r.positions, ref)).toBe(0);
        expect(r.naturalness).toBeGreaterThanOrEqual(NATURAL_FLOOR);
      }
    }
  });

  it('handles an asymmetric, noisy scan: still valid and natural', () => {
    const rnd = mulberry32(5);
    const pos = new Float32Array(CANONICAL_POSITIONS);
    for (let i = 0; i < N; i++) {
      const x = pos[3 * i];
      pos[3 * i + 1] += x > 0 ? 0.08 : 0;            // left side 0.8 mm higher
      for (let k = 0; k < 3; k++) pos[3 * i + k] += (rnd() - 0.5) * 0.04; // +-0.2 mm noise
    }
    const e = createEditEngine(makeModel(pos));
    const ref = validityFor(pos);
    const r0 = e.apply({});
    expect(r0.positions).toEqual(pos);
    for (let t = 0; t < 60; t++) {
      const r = e.apply(randomParams(rnd, 0.6, t % 2 === 0));
      expect(countInvalid(r.positions, ref)).toBe(0);
      expect(r.naturalness).toBeGreaterThanOrEqual(NATURAL_FLOOR);
    }
  });
});

describe('performance', () => {
  it('apply() takes well under 5 ms for 468 vertices', () => {
    const rnd = mulberry32(777);
    const sets = Array.from({ length: 150 }, (_, t) => randomParams(rnd, 0.7, t % 2 === 0));
    for (let i = 0; i < 20; i++) engine.apply(sets[i]); // warm up the JIT
    const t0 = performance.now();
    for (const p of sets) engine.apply(p);
    const avg = (performance.now() - t0) / sets.length;
    expect(avg).toBeLessThan(5);
    const t1 = performance.now();
    for (let i = 0; i < 100; i++) engine.apply({ 'nose.width': (i % 20) / 20 });
    expect((performance.now() - t1) / 100).toBeLessThan(2);
  });

  it('createEditEngine precomputation is fast enough for interactive use', () => {
    const t0 = performance.now();
    createEditEngine(makeModel(new Float32Array(CANONICAL_POSITIONS)));
    expect(performance.now() - t0).toBeLessThan(250);
  });
});

describe('proportion guards (unit)', () => {
  it('the canonical face is inside its own allowed zones', () => {
    const f = buildFrame(CANONICAL_POSITIONS);
    const st = initProportions(CANONICAL_POSITIONS, f);
    const ex = proportionExcess(measureAll(CANONICAL_POSITIONS, f), st, new Float64Array(PROPORTIONS.length));
    for (const v of ex) expect(v).toBe(0);
  });

  it('never pushes toward the average: moving back toward the norm is free', () => {
    const st = {
      allowLo: new Float64Array([0.7]), allowHi: new Float64Array([1.0]), halfBand: new Float64Array([0.1]), original: new Float64Array([0.7]),
    };
    const out = new Float64Array(1);
    expect(proportionExcess(new Float64Array([0.85]), st, out)[0]).toBe(0);
    expect(proportionExcess(new Float64Array([0.6]), st, out)[0]).toBeCloseTo(1, 10);
  });
});

describe('nose shapes', () => {
  it('use only nose controls, stay valid, and keep a natural score', async () => {
    const { NOSE_SHAPES } = await import('./controls');
    expect(NOSE_SHAPES.length).toBeGreaterThanOrEqual(5);
    for (const p of NOSE_SHAPES) {
      for (const id of Object.keys(p.params)) {
        expect(ids.includes(id), `${p.id}: ${id} exists`).toBe(true);
        expect(id.startsWith('nose.'), `${p.id}: ${id} is a nose control`).toBe(true);
      }
      const r = engine.apply(p.params);
      expect(countInvalid(r.positions, baseRef), p.id).toBe(0);
      expect(r.naturalness, p.id).toBeGreaterThanOrEqual(70);
      // Each shape visibly changes the nose (> 0.8 mm somewhere).
      let mx = 0;
      for (let i = 0; i < N; i++) mx = Math.max(mx, Math.hypot(r.positions[3 * i] - CANONICAL_POSITIONS[3 * i], r.positions[3 * i + 1] - CANONICAL_POSITIONS[3 * i + 1], r.positions[3 * i + 2] - CANONICAL_POSITIONS[3 * i + 2]));
      expect(mx * 10, p.id).toBeGreaterThan(0.8);
    }
  });
});
