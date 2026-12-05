/**
 * RESEARCH ONLY. Step 1 of training the learned depth correction: for each of the 98 registered AST-Face faces, render
 * synthetic scans (front only / 3 views / full arc; landmark noise varies; detector depth = the generic face's depth,
 * the worst case of regression to the mean), fuse them with the population-mean prior, and store the fused faces.
 * Output: research-data/ast-face/fused_<scenario>.f32 (samples x 1404) and sample_subject.i32.
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { ARC_POSES, PHONE_CAM, project, rng, with478 } from '../review/reconstructionSynth';
import { fuseShape } from '../reconstruct/fusion';

const DIR = path.resolve(__dirname, '../../research-data/ast-face');
const FILE = path.join(DIR, 'registered.f32');
const have = fs.existsSync(FILE);
const N3 = 468 * 3;
export const SCENARIOS: [string, [number, number][]][] = [['front', [[0, 0]]], ['three', [[0, 0], [-30, 0], [30, 0]]], ['arc', ARC_POSES]];

describe.skipIf(!have)('research: generate fused training samples', () => {
  it('fuses synthetic captures of every registered face', () => {
    const buf = fs.readFileSync(FILE);
    const all = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    const count = all.length / N3;
    const mean = new Float64Array(N3);
    for (let j = 0; j < count; j++) for (let i = 0; i < N3; i++) mean[i] += all[j * N3 + i] / count;
    const canon478 = with478(Float64Array.from(CANONICAL_POSITIONS));
    const R = rng(21);
    const reps = Number(process.env.REPS ?? 3);
    for (const [name, poses] of SCENARIOS) {
      const out = new Float32Array(count * reps * N3);
      const subj = new Int32Array(count * reps);
      let n = 0;
      for (let j = 0; j < count; j++) {
        const t478 = with478(Float64Array.from(all.subarray(j * N3, (j + 1) * N3)));
        for (let r = 0; r < reps; r++) {
          const noise = 0.5 + 0.8 * R.u();
          const views = poses.map(([yaw, pitch]) => {
            const pt = project(t478, yaw + (R.u() - 0.5) * 4, pitch + (R.u() - 0.5) * 4, PHONE_CAM), pc = project(canon478, yaw, pitch, PHONE_CAM);
            const lm = Float32Array.from(pt.landmarks);
            for (let i = 0; i < 478; i++) { lm[i * 3 + 2] = pc.landmarks[i * 3 + 2]; lm[i * 3] += (R.g() * noise) / PHONE_CAM.width; lm[i * 3 + 1] += (R.g() * noise) / PHONE_CAM.height; }
            return { landmarks: lm, width: PHONE_CAM.width, height: PHONE_CAM.height, distanceCm: PHONE_CAM.distanceCm };
          });
          out.set(fuseShape(views, { priorShape: mean }).positions, n * N3);
          subj[n] = j; n++;
        }
      }
      fs.writeFileSync(path.join(DIR, `fused_${name}.f32`), Buffer.from(out.buffer));
      fs.writeFileSync(path.join(DIR, `sample_subject_${name}.i32`), Buffer.from(subj.buffer));
      console.info(`[learn] ${name}: ${n} fused samples written`);
    }
    expect(true).toBe(true);
  }, 1_800_000);
});
