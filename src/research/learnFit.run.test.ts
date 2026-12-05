/**
 * RESEARCH ONLY. Step 2: train a linear depth correction from the fused samples and cross-validate it by PERSON (7 folds):
 * features = scores of the fused face on a PCA basis built from the training faces, targets = scores of the true face,
 * ridge regression, plus the part of the fused face outside the basis kept as it is. Reports nose / chin / lip depth error
 * and mean vertex error for fusion only vs the learned correction.
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { similarityError } from '../review/reconstructionSynth';
import { solveLinear } from '../reconstruct/math';
import { buildShapeModel } from './shapeModel';

const DIR = path.resolve(__dirname, '../../research-data/ast-face');
const have = fs.existsSync(path.join(DIR, 'fused_arc.f32'));
const N3 = 468 * 3;
const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / a.length;
const alar = (p: ArrayLike<number>): number => (p[129 * 3 + 2] + p[358 * 3 + 2]) / 2;
const measures = (p: ArrayLike<number>, s: number) => ({ nose: (p[4 * 3 + 2] - alar(p)) * s, chin: (p[152 * 3 + 2] - p[17 * 3 + 2]) * s, lip: (p[17 * 3 + 2] - p[2 * 3 + 2]) * s });
const rd = (f: string): Float32Array => { const b = fs.readFileSync(path.join(DIR, f)); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); };

describe.skipIf(!have)('research: learned correction, cross-validated by person', () => {
  it('compares fusion only with the learned correction', () => {
    const truthAll = rd('registered.f32');
    const count = truthAll.length / N3;
    const truth = (j: number): Float64Array => Float64Array.from(truthAll.subarray(j * N3, (j + 1) * N3));
    const FOLDS = 7;
    const K = Number(process.env.K ?? 40);
    const out: string[] = [];
    for (const name of ['front', 'three', 'arc']) {
      const fused = rd(`fused_${name}.f32`);
      const subjBuf = fs.readFileSync(path.join(DIR, `sample_subject_${name}.i32`));
      const subj = new Int32Array(subjBuf.buffer, subjBuf.byteOffset, subjBuf.byteLength / 4);
      const n = subj.length;
      const lambdas = [0.03, 0.3, 3, 30];
      const acc: Record<string, { v: number[]; nose: number[]; chin: number[]; lip: number[] }> = {};
      const add = (k: string, p: ArrayLike<number>, t: Float64Array): void => {
        const e = similarityError(p, t), m = measures(p, e.scale), tm = measures(t, 1);
        const a = (acc[k] ??= { v: [], nose: [], chin: [], lip: [] });
        a.v.push(e.mean * 10); a.nose.push(Math.abs(m.nose - tm.nose) * 10); a.chin.push(Math.abs(m.chin - tm.chin) * 10); a.lip.push(Math.abs(m.lip - tm.lip) * 10);
      };
      for (let fold = 0; fold < FOLDS; fold++) {
        const trainFaces = Array.from({ length: count }, (_, j) => j).filter((j) => j % FOLDS !== fold);
        const model = buildShapeModel(trainFaces.map(truth), K);
        const k = model.comps.length;
        const proj = (x: ArrayLike<number>): Float64Array => {
          const a = new Float64Array(k);
          for (let c = 0; c < k; c++) { let s = 0; const u = model.comps[c]; for (let d = 0; d < N3; d++) s += u[d] * (x[d] - model.mean[d]); a[c] = s; }
          return a;
        };
        const recon = (a: ArrayLike<number>): Float64Array => {
          const o = Float64Array.from(model.mean);
          for (let c = 0; c < k; c++) { const u = model.comps[c]; for (let d = 0; d < N3; d++) o[d] += a[c] * u[d]; }
          return o;
        };
        // Training pairs: fused sample of a training person -> that person's true shape.
        const A: Float64Array[] = [], B: Float64Array[] = [];
        for (let s = 0; s < n; s++) if (subj[s] % FOLDS !== fold) { A.push(proj(fused.subarray(s * N3, (s + 1) * N3))); B.push(proj(truth(subj[s]))); }
        const m = A.length;
        // Ridge with intercept: [a,1] -> b, regularise slopes only.
        const sol: Record<number, Float64Array[]> = {};
        for (const lam of lambdas) {
          const G = new Float64Array((k + 1) * (k + 1));
          for (let i = 0; i < k + 1; i++) for (let j = i; j < k + 1; j++) {
            let s = 0; for (let r = 0; r < m; r++) s += (i < k ? A[r][i] : 1) * (j < k ? A[r][j] : 1);
            G[i * (k + 1) + j] = G[j * (k + 1) + i] = s;
          }
          for (let i = 0; i < k; i++) G[i * (k + 1) + i] += lam * model.sigma[i] * model.sigma[i] * 0 + lam * (m / 100);
          const cols: Float64Array[] = [];
          for (let o = 0; o < k; o++) {
            const rhs = new Float64Array(k + 1);
            for (let i = 0; i < k + 1; i++) { let s = 0; for (let r = 0; r < m; r++) s += (i < k ? A[r][i] : 1) * B[r][o]; rhs[i] = s; }
            cols.push(solveLinear(G, rhs, k + 1) ?? new Float64Array(k + 1));
          }
          sol[lam] = cols;
        }
        for (let s = 0; s < n; s++) {
          if (subj[s] % FOLDS !== fold) continue;
          const f = fused.subarray(s * N3, (s + 1) * N3), t = truth(subj[s]);
          add('fusion only', f, t);
          const a = proj(f);
          const rec = recon(a);
          const resid = new Float64Array(N3); for (let d = 0; d < N3; d++) resid[d] = f[d] - rec[d];
          for (const lam of lambdas) {
            const b = new Float64Array(k);
            for (let o = 0; o < k; o++) { let v = sol[lam][o][k]; for (let i = 0; i < k; i++) v += sol[lam][o][i] * a[i]; b[o] = v; }
            const p = recon(b);
            for (let d = 0; d < N3; d++) p[d] += resid[d];
            add(`learned lambda ${lam}`, p, t);
          }
        }
      }
      for (const [key, a] of Object.entries(acc)) out.push(`${name.padEnd(6)} ${key.padEnd(20)} vertex ${mean(a.v).toFixed(2)} nose ${mean(a.nose).toFixed(2)} chin ${mean(a.chin).toFixed(2)} lip ${mean(a.lip).toFixed(2)}`);
    }
    if (process.env.FINAL) {
      // Final front-only model on ALL faces (lambda 0.3): written to research-data (derived from non-commercial data, never committed).
      const fused = rd('fused_front.f32'); const sb = fs.readFileSync(path.join(DIR, 'sample_subject_front.i32')); const subj = new Int32Array(sb.buffer, sb.byteOffset, sb.byteLength / 4);
      const model = buildShapeModel(Array.from({ length: count }, (_, j) => truth(j)), K); const k = model.comps.length;
      const proj = (x: ArrayLike<number>): Float64Array => { const a = new Float64Array(k); for (let c = 0; c < k; c++) { let s = 0; for (let d = 0; d < N3; d++) s += model.comps[c][d] * (x[d] - model.mean[d]); a[c] = s; } return a; };
      const A = Array.from(subj, (_, s) => proj(fused.subarray(s * N3, (s + 1) * N3))), B = Array.from(subj, (j) => proj(truth(j))), m = A.length;
      const G = new Float64Array((k + 1) * (k + 1));
      for (let i = 0; i < k + 1; i++) for (let j = i; j < k + 1; j++) { let s = 0; for (let r = 0; r < m; r++) s += (i < k ? A[r][i] : 1) * (j < k ? A[r][j] : 1); G[i * (k + 1) + j] = G[j * (k + 1) + i] = s; }
      for (let i = 0; i < k; i++) G[i * (k + 1) + i] += 0.3 * (m / 100);
      const W = new Float64Array(k * (k + 1));
      for (let o = 0; o < k; o++) { const rhs = new Float64Array(k + 1); for (let i = 0; i < k + 1; i++) { let s = 0; for (let r = 0; r < m; r++) s += (i < k ? A[r][i] : 1) * B[r][o]; rhs[i] = s; } W.set(solveLinear(G, rhs, k + 1) ?? new Float64Array(k + 1), o * (k + 1)); }
      const flat = Float32Array.from([...model.mean, ...model.comps.flatMap((u) => Array.from(u)), ...W]);
      fs.writeFileSync(path.join(DIR, 'model_front_k' + k + '.f32'), Buffer.from(flat.buffer));
      console.info('[learnfit] wrote model_front_k' + k + '.f32 (mean, ' + k + ' components, ' + k + 'x' + (k + 1) + ' weights)');
    }
    console.info(`[learnfit] K=${K}, ${FOLDS}-fold by person, mm\n${out.join('\n')}`);
    expect(out.length).toBeGreaterThan(5);
  }, 900_000);
});
