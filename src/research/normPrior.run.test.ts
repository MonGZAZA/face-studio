/**
 * RESEARCH ONLY. How much of the population-mean prior's gain is kept by a prior that is the generic face with ONLY
 * nose, lip and chin depth moved to three target numbers (the kind of figures that come from open anthropometric
 * literature, so they could ship without licensed scans)? Targets here are the AST mean of the three measures (an
 * upper bound for what literature numbers could give). Leave-one-out truth = real faces, front-only and 3-view scans.
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { PHONE_CAM, project, rng, similarityError, with478 } from '../review/reconstructionSynth';
import { fuseShape } from '../reconstruct/fusion';

const FILE = path.resolve(__dirname, '../../research-data/ast-face/registered.f32');
const have = fs.existsSync(FILE);
const N3 = 468 * 3;
const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / a.length;
const alar = (p: ArrayLike<number>): number => (p[129 * 3 + 2] + p[358 * 3 + 2]) / 2;
const measures = (p: ArrayLike<number>, s = 1) => ({ nose: (p[4 * 3 + 2] - alar(p)) * s, chin: (p[152 * 3 + 2] - p[17 * 3 + 2]) * s, lip: (p[17 * 3 + 2] - p[2 * 3 + 2]) * s });

/** The generic face with z bumps (nose tip, lower lip, chin) whose amplitudes make the three measures hit the targets. */
function bumpPrior(target: { nose: number; chin: number; lip: number }): Float64Array {
  const c = Float64Array.from(CANONICAL_POSITIONS);
  const centre = (i: number): number[] => [c[i * 3], c[i * 3 + 1], c[i * 3 + 2]];
  const bump = (i: number, r: number): Float64Array => {
    const ctr = centre(i), b = new Float64Array(468);
    for (let v = 0; v < 468; v++) { const d = Math.hypot(c[v * 3] - ctr[0], c[v * 3 + 1] - ctr[1], c[v * 3 + 2] - ctr[2]); b[v] = Math.exp(-(d * d) / (2 * r * r)); }
    return b;
  };
  const bases = [bump(4, 1.4), bump(17, 1.3), bump(152, 1.6)];
  let amp = [0, 0, 0];
  const build = (a: number[]): Float64Array => { const p = Float64Array.from(c); for (let v = 0; v < 468; v++) p[v * 3 + 2] += a[0] * bases[0][v] + a[1] * bases[1][v] + a[2] * bases[2][v]; return p; };
  for (let it = 0; it < 12; it++) {
    const m = measures(build(amp));
    amp = [amp[0] + (target.nose - m.nose), amp[1] + (target.lip - m.lip), amp[2] + (target.chin - m.chin)];
  }
  return build(amp);
}

describe.skipIf(!have)('research: a prior with only three numbers changed', () => {
  it('compares generic, three-number and full-mean priors on held-out real faces', () => {
    const buf = fs.readFileSync(FILE);
    const all = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    const count = all.length / N3;
    const sum = new Float64Array(N3);
    for (let j = 0; j < count; j++) for (let i = 0; i < N3; i++) sum[i] += all[j * N3 + i];
    const populationMean = Float64Array.from(sum, (v) => v / count);
    const t = measures(populationMean);
    const three = bumpPrior(t);
    const canon478 = with478(Float64Array.from(CANONICAL_POSITIONS));
    const R = rng(33);
    const scen: [string, [number, number][]][] = [['front only', [[0, 0]]], ['3 views', [[0, 0], [-30, 0], [30, 0]]]];
    const subjects = Array.from({ length: Math.min(count, Number(process.env.PRIOR_N ?? 20)) }, (_, k) => Math.round((k * (count - 1)) / 19));
    const lines: string[] = [`targets nose ${(t.nose * 10).toFixed(1)} chin ${(t.chin * 10).toFixed(1)} lip ${(t.lip * 10).toFixed(1)} mm; three-number prior reaches ${JSON.stringify(Object.fromEntries(Object.entries(measures(three)).map(([k, v]) => [k, +(v * 10).toFixed(1)])))}`];
    for (const [name, poses] of scen) {
      const acc: Record<string, { v: number[]; nose: number[]; chin: number[]; lip: number[] }> = {};
      for (const j of subjects) {
        const truth = Float64Array.from(all.subarray(j * N3, (j + 1) * N3)), t478 = with478(truth), tm = measures(truth);
        const loo = Float64Array.from(sum, (v, i) => (v - all[j * N3 + i]) / (count - 1));
        const views = poses.map(([yaw, pitch]) => {
          const pt = project(t478, yaw, pitch, PHONE_CAM), pc = project(canon478, yaw, pitch, PHONE_CAM);
          const lm = Float32Array.from(pt.landmarks);
          for (let i = 0; i < 478; i++) { lm[i * 3 + 2] = pc.landmarks[i * 3 + 2]; lm[i * 3] += (R.g() * 0.8) / PHONE_CAM.width; lm[i * 3 + 1] += (R.g() * 0.8) / PHONE_CAM.height; }
          return { landmarks: lm, width: PHONE_CAM.width, height: PHONE_CAM.height, distanceCm: PHONE_CAM.distanceCm };
        });
        for (const [label, prior] of [['generic', undefined], ['three numbers', three], ['full mean (LOO)', loo]] as const) {
          const f = fuseShape(views, prior ? { priorShape: prior } : {}).positions;
          const e = similarityError(f, truth), m = measures(f, e.scale);
          const a = (acc[label] ??= { v: [], nose: [], chin: [], lip: [] });
          a.v.push(e.mean * 10); a.nose.push(Math.abs(m.nose - tm.nose) * 10); a.chin.push(Math.abs(m.chin - tm.chin) * 10); a.lip.push(Math.abs(m.lip - tm.lip) * 10);
        }
      }
      for (const [k, a] of Object.entries(acc)) lines.push(`${name.padEnd(11)} ${k.padEnd(16)} vertex ${mean(a.v).toFixed(2)} nose ${mean(a.nose).toFixed(2)} chin ${mean(a.chin).toFixed(2)} lip ${mean(a.lip).toFixed(2)}`);
    }
    console.info(`[norm] ${subjects.length} held-out faces, mm\n${lines.join('\n')}`);
    expect(lines.length).toBeGreaterThan(3);
  }, 900_000);
});
