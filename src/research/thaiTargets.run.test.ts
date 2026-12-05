/**
 * RESEARCH ONLY. Sets the three-number prior from PUBLISHED THAI cephalometric figures (Sutthiprapaporn et al., Khon Kaen Dent J
 * 2020, Table 3, n = 200 pleasing profiles: Pn to SnV 13.1, Li to SnV 1.4, Pg' to SnV -3.8 mm) and tests it on the real AST-Face
 * East Asian faces (leave-one-out), against the generic prior, the AST mean three numbers, and the full AST mean.
 * Definitions in mesh terms: depth (z) of the point minus depth of the subnasale (vertex 2); Pn = most forward of {1, 4, 5};
 * Li = vertex 17; Pg' = most forward of {152, 175, 199}.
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
const sd = (a: number[]): number => { const m = mean(a); return Math.sqrt(mean(a.map((x) => (x - m) ** 2))); };
const zmax = (p: ArrayLike<number>, ids: number[]): number => Math.max(...ids.map((i) => p[i * 3 + 2]));
const measures = (p: ArrayLike<number>, s = 1) => ({
  nose: (zmax(p, [1, 4, 5]) - p[2 * 3 + 2]) * s,
  lip: (p[17 * 3 + 2] - p[2 * 3 + 2]) * s,
  chin: (zmax(p, [152, 175, 199]) - p[2 * 3 + 2]) * s,
});
type M = ReturnType<typeof measures>;

function bumpPrior(target: M): Float64Array {
  const c = Float64Array.from(CANONICAL_POSITIONS);
  const bump = (i: number, r: number): Float64Array => {
    const b = new Float64Array(468);
    for (let v = 0; v < 468; v++) { const d = Math.hypot(c[v * 3] - c[i * 3], c[v * 3 + 1] - c[i * 3 + 1], c[v * 3 + 2] - c[i * 3 + 2]); b[v] = Math.exp(-(d * d) / (2 * r * r)); }
    return b;
  };
  const bases = [bump(1, 1.4), bump(17, 1.3), bump(152, 1.6)];
  let amp = [0, 0, 0];
  const build = (a: number[]): Float64Array => { const p = Float64Array.from(c); for (let v = 0; v < 468; v++) p[v * 3 + 2] += a[0] * bases[0][v] + a[1] * bases[1][v] + a[2] * bases[2][v]; return p; };
  for (let it = 0; it < 14; it++) {
    const m = measures(build(amp));
    amp = [amp[0] + (target.nose - m.nose), amp[1] + (target.lip - m.lip), amp[2] + (target.chin - m.chin)];
  }
  return build(amp);
}

describe.skipIf(!have)('research: prior from published Thai cephalometric numbers', () => {
  it('compares priors on held-out real East Asian faces', () => {
    const buf = fs.readFileSync(FILE);
    const all = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    const count = all.length / N3;
    const sum = new Float64Array(N3);
    for (let j = 0; j < count; j++) for (let i = 0; i < N3; i++) sum[i] += all[j * N3 + i];
    const popMean = Float64Array.from(sum, (v) => v / count);
    const per = Array.from({ length: count }, (_, j) => measures(all.subarray(j * N3, (j + 1) * N3)));
    const stat = (k: keyof M): string => `${(mean(per.map((m) => m[k])) * 10).toFixed(1)} +- ${(sd(per.map((m) => m[k])) * 10).toFixed(1)}`;
    const gen = measures(CANONICAL_POSITIONS);
    const lines: string[] = [
      `AST faces (mesh definitions), mm: nose Pn-Sn ${stat('nose')}, lower lip Li-Sn ${stat('lip')}, chin Pg-Sn ${stat('chin')}; generic face ${(gen.nose * 10).toFixed(1)}, ${(gen.lip * 10).toFixed(1)}, ${(gen.chin * 10).toFixed(1)}; Thai ceph 13.1 +- 4.3, 1.4 +- 3.1, -3.8 +- 5.1`,
    ];
    const thai: M = { nose: 1.31, lip: 0.14, chin: -0.38 };
    const priors: [string, Float64Array | undefined][] = [['generic', undefined], ['Thai ceph numbers', bumpPrior(thai)], ['AST mean numbers', bumpPrior(measures(popMean))], ['Thai lip only', bumpPrior({ ...gen, lip: 0.14 })], ['Thai nose+lip', bumpPrior({ ...gen, nose: 1.31, lip: 0.14 })]];
    const canon478 = with478(Float64Array.from(CANONICAL_POSITIONS));
    const R = rng(44);
    const subjects = Array.from({ length: Math.min(count, Number(process.env.PRIOR_N ?? 20)) }, (_, k) => Math.round((k * (count - 1)) / 19));
    for (const [sname, poses] of [['front only', [[0, 0]]], ['3 views', [[0, 0], [-30, 0], [30, 0]]]] as [string, [number, number][]][]) {
      const acc: Record<string, { v: number[]; nose: number[]; chin: number[]; lip: number[] }> = {};
      for (const j of subjects) {
        const truth = Float64Array.from(all.subarray(j * N3, (j + 1) * N3)), t478 = with478(truth), tm = measures(truth);
        const loo = Float64Array.from(sum, (v, i) => (v - all[j * N3 + i]) / (count - 1));
        const views = poses.map(([yaw, pitch]) => {
          const pt = project(t478, yaw, pitch, PHONE_CAM), pc = project(canon478, yaw, pitch, PHONE_CAM);
          const lm = Float32Array.from(pt.landmarks);
          for (let i = 0; i < 478; i++) { if (!process.env.UNBIASED) lm[i * 3 + 2] = pc.landmarks[i * 3 + 2]; else lm[i * 3 + 2] += (R.g() * 4) / PHONE_CAM.width; lm[i * 3] += (R.g() * 0.8) / PHONE_CAM.width; lm[i * 3 + 1] += (R.g() * 0.8) / PHONE_CAM.height; }
          return { landmarks: lm, width: PHONE_CAM.width, height: PHONE_CAM.height, distanceCm: PHONE_CAM.distanceCm };
        });
        for (const [label, prior] of [...priors, ['full AST mean (LOO)', loo]] as [string, Float64Array | undefined][]) {
          const f = fuseShape(views, prior ? { priorShape: prior } : {}).positions;
          const e = similarityError(f, truth), m = measures(f, e.scale);
          const a = (acc[label] ??= { v: [], nose: [], chin: [], lip: [] });
          a.v.push(e.mean * 10); a.nose.push(Math.abs(m.nose - tm.nose) * 10); a.chin.push(Math.abs(m.chin - tm.chin) * 10); a.lip.push(Math.abs(m.lip - tm.lip) * 10);
        }
      }
      for (const [k, a] of Object.entries(acc)) lines.push(`${sname.padEnd(11)} ${k.padEnd(20)} vertex ${mean(a.v).toFixed(2)} nose ${mean(a.nose).toFixed(2)} chin ${mean(a.chin).toFixed(2)} lip ${mean(a.lip).toFixed(2)}`);
    }
    console.info(`[thai] ${subjects.length} held-out faces, mm\n${lines.join('\n')}`);
    expect(lines.length).toBeGreaterThan(4);
  }, 900_000);
});
