/**
 * RESEARCH ONLY. Does a population-mean prior (from the registered AST-Face scans) beat the generic face as the
 * fusion's prior when the truth is a REAL face? Leave-one-out: the held-out person is not in the mean.
 * The detector's depth is set to the generic face's depth in every view (worst case of regression to the mean).
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { ARC_POSES, PHONE_CAM, project, rng, similarityError, with478 } from '../review/reconstructionSynth';
import { fuseShape } from '../reconstruct/fusion';

const FILE = path.resolve(__dirname, '../../research-data/ast-face/registered.f32');
const have = fs.existsSync(FILE);
const N3 = 468 * 3;
const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / a.length;

const alar = (p: ArrayLike<number>): number => (p[129 * 3 + 2] + p[358 * 3 + 2]) / 2;
const measures = (p: ArrayLike<number>, s: number) => ({
  nose: (p[4 * 3 + 2] - alar(p)) * s, chin: (p[152 * 3 + 2] - p[17 * 3 + 2]) * s, lip: (p[17 * 3 + 2] - p[2 * 3 + 2]) * s,
});

describe.skipIf(!have)('research: population-mean prior vs the generic face (real faces as truth)', () => {
  it('measures nose / chin / lip depth error for front-only, 3-view and full-arc scans', () => {
    const buf = fs.readFileSync(FILE);
    const all = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    const count = all.length / N3;
    const face = (j: number): Float64Array => Float64Array.from(all.subarray(j * N3, (j + 1) * N3));
    const sum = new Float64Array(N3);
    for (let j = 0; j < count; j++) for (let i = 0; i < N3; i++) sum[i] += all[j * N3 + i];
    const canon478 = with478(Float64Array.from(CANONICAL_POSITIONS));
    const scenarios: [string, [number, number][]][] = [['front only', [[0, 0]]], ['3 views +-30', [[0, 0], [-30, 0], [30, 0]]], ['full arc', ARC_POSES]];
    const R = rng(5);
    const subjects = Array.from({ length: Math.min(count, Number(process.env.PRIOR_N ?? 24)) }, (_, k) => Math.round((k * (count - 1)) / 23));
    const out: string[] = [];
    for (const [name, poses] of scenarios) {
      const err: Record<'generic' | 'mean', { mean: number[]; nose: number[]; chin: number[]; lip: number[] }> = {
        generic: { mean: [], nose: [], chin: [], lip: [] }, mean: { mean: [], nose: [], chin: [], lip: [] },
      };
      for (const j of subjects) {
        const truth = face(j);
        const t478 = with478(truth);
        const loo = new Float64Array(N3);
        for (let i = 0; i < N3; i++) loo[i] = (sum[i] - all[j * N3 + i]) / (count - 1);
        const views = poses.map(([yaw, pitch]) => {
          const pt = project(t478, yaw, pitch, PHONE_CAM), pc = project(canon478, yaw, pitch, PHONE_CAM);
          const lm = Float32Array.from(pt.landmarks);
          for (let i = 0; i < 478; i++) {
            lm[i * 3 + 2] = pc.landmarks[i * 3 + 2];
            lm[i * 3] += (R.g() * 0.8) / PHONE_CAM.width; lm[i * 3 + 1] += (R.g() * 0.8) / PHONE_CAM.height;
          }
          return { landmarks: lm, width: PHONE_CAM.width, height: PHONE_CAM.height, distanceCm: PHONE_CAM.distanceCm };
        });
        const tm = measures(truth, 1);
        for (const [label, prior] of [['generic', undefined], ['mean', loo]] as const) {
          const f = fuseShape(views, prior ? { priorShape: prior } : {});
          const e = similarityError(f.positions, truth);
          const m = measures(f.positions, e.scale);
          err[label].mean.push(e.mean * 10);
          err[label].nose.push(Math.abs(m.nose - tm.nose) * 10);
          err[label].chin.push(Math.abs(m.chin - tm.chin) * 10);
          err[label].lip.push(Math.abs(m.lip - tm.lip) * 10);
        }
      }
      const f2 = (a: number[]): string => mean(a).toFixed(2);
      out.push(`${name}: mean vertex error generic ${f2(err.generic.mean)} -> mean prior ${f2(err.mean.mean)} mm | nose depth error ${f2(err.generic.nose)} -> ${f2(err.mean.nose)} | chin ${f2(err.generic.chin)} -> ${f2(err.mean.chin)} | lip ${f2(err.generic.lip)} -> ${f2(err.mean.lip)} mm (${subjects.length} held-out faces)`);
    }
    console.info(`[prior]\n${out.join('\n')}`);
    expect(out.length).toBe(3);
  }, 600_000);
});
