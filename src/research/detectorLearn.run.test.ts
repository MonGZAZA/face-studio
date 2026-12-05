/**
 * RESEARCH ONLY. Trains a correction on the REAL detector's output: for each registered face the detector ran on shaded
 * renders (5 random poses / lights / skin tones, exported by research-detector.html?export=1), the detector's landmarks are
 * aligned onto the generic face (similarity on the rigid landmarks), projected on a PCA basis of the training people's true
 * shapes, and mapped to the true shape's scores by ridge regression. Cross-validated by PERSON (7 folds). Baselines: the
 * aligned detector landmarks as they are, and the training-mean face.
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { applySim, hornSimilarity } from '../reconstruct/align';
import { solveLinear } from '../reconstruct/math';
import { similarityError } from '../review/reconstructionSynth';
import { buildShapeModel } from './shapeModel';

const DIR = path.resolve(__dirname, '../../research-data');
const have = fs.existsSync(path.join(DIR, 'detector_samples_0_98.f32'));
const N3 = 468 * 3;
const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / a.length;
const zmax = (p: ArrayLike<number>, ids: number[]): number => Math.max(...ids.map((i) => p[i * 3 + 2]));
const d2 = (p: ArrayLike<number>, a: number, b: number): number => Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1]);
const M = (p: ArrayLike<number>, s: number) => ({
  nose: (zmax(p, [1, 4, 5]) - p[2 * 3 + 2]) * s, lip: (p[17 * 3 + 2] - p[2 * 3 + 2]) * s, chin: (zmax(p, [152, 175, 199]) - p[2 * 3 + 2]) * s,
  noseW: d2(p, 129, 358) * s, mouthW: d2(p, 61, 291) * s, faceW: d2(p, 234, 454) * s, noseL: d2(p, 168, 2) * s,
});
type K = keyof ReturnType<typeof M>;
const KEYS: K[] = ['nose', 'lip', 'chin', 'noseW', 'mouthW', 'faceW', 'noseL'];

describe.skipIf(!have)('research: learned correction on the real detector output', () => {
  it('cross-validates by person', () => {
    const truthBuf = fs.readFileSync(path.join(DIR, 'ast-face/registered.f32'));
    const truthAll = new Float32Array(truthBuf.buffer, truthBuf.byteOffset, truthBuf.byteLength / 4);
    const count = truthAll.length / N3;
    const dBuf = fs.readFileSync(path.join(DIR, 'detector_samples_0_98.f32'));
    const det = new Float32Array(dBuf.buffer, dBuf.byteOffset, dBuf.byteLength / 4);
    const meta: { face: number }[] = JSON.parse(fs.readFileSync(path.join(DIR, 'detector_meta_0_98.json'), 'utf8'));
    const n = meta.length;
    const shiftFile = path.join(DIR, 'detector_samples_shift_0_98.f32');
    const hasShift = fs.existsSync(shiftFile);
    const sBuf = hasShift ? fs.readFileSync(shiftFile) : null;
    const sDet = sBuf ? new Float32Array(sBuf.buffer, sBuf.byteOffset, sBuf.byteLength / 4) : new Float32Array(0);
    const sMeta: { face: number }[] = hasShift ? JSON.parse(fs.readFileSync(path.join(DIR, 'detector_meta_shift_0_98.json'), 'utf8')) : [];
    const sn = sMeta.length;
    // Align every detector sample onto the generic face (rigid landmarks).
    const w = new Float64Array(468); for (const i of LM.rigid) w[i] = 1;
    const aligned = new Float64Array(n * N3);
    for (let s = 0; s < n; s++) {
      const src = det.subarray(s * N3, (s + 1) * N3);
      const sim = hornSimilarity(src, CANONICAL_POSITIONS, w);
      for (let i = 0; i < 468; i++) { const p = applySim(sim, src, i); aligned.set(p, s * N3 + i * 3); }
    }
    const sAligned = new Float64Array(sn * N3);
    for (let s = 0; s < sn; s++) {
      const src = sDet.subarray(s * N3, (s + 1) * N3);
      const sim = hornSimilarity(src, CANONICAL_POSITIONS, w);
      for (let i = 0; i < 468; i++) { const p = applySim(sim, src, i); sAligned.set(p, s * N3 + i * 3); }
    }
    const truth = (j: number): Float64Array => Float64Array.from(truthAll.subarray(j * N3, (j + 1) * N3));
    const FOLDS = 7, KC = Number(process.env.KC ?? 30);
    const lambdas = [0.1, 1, 10, 100];
    const acc: Record<string, Record<string, number[]>> = {};
    const add = (name: string, p: ArrayLike<number>, t: Float64Array): void => {
      const e = similarityError(p, t);
      const a = (acc[name] ??= { vertex: [], ...Object.fromEntries(KEYS.map((k) => [k, [] as number[]])) } as Record<string, number[]>);
      a.vertex.push(e.mean * 10);
      const mp = M(p, e.scale), mt = M(t, 1);
      for (const k of KEYS) a[k].push(Math.abs(mp[k] - mt[k]) * 10);
    };
    for (let fold = 0; fold < FOLDS; fold++) {
      const trainFaces = Array.from({ length: count }, (_, j) => j).filter((j) => j % FOLDS !== fold);
      const model = buildShapeModel(trainFaces.map(truth), KC), k = model.comps.length;
      const proj = (x: ArrayLike<number>): Float64Array => { const a = new Float64Array(k); for (let c = 0; c < k; c++) { let s = 0; for (let d = 0; d < N3; d++) s += model.comps[c][d] * (x[d] - model.mean[d]); a[c] = s; } return a; };
      const recon = (a: ArrayLike<number>): Float64Array => { const o = Float64Array.from(model.mean); for (let c = 0; c < k; c++) for (let d = 0; d < N3; d++) o[d] += a[c] * model.comps[c][d]; return o; };
      const A: Float64Array[] = [], B: Float64Array[] = [];
      for (let s = 0; s < n; s++) if (meta[s].face % FOLDS !== fold) { A.push(proj(aligned.subarray(s * N3, (s + 1) * N3))); B.push(proj(truth(meta[s].face))); }
      const m = A.length;
      const sol: Record<number, Float64Array[]> = {};
      for (const lam of lambdas) {
        const G = new Float64Array((k + 1) * (k + 1));
        for (let i = 0; i < k + 1; i++) for (let j = i; j < k + 1; j++) { let s = 0; for (let r = 0; r < m; r++) s += (i < k ? A[r][i] : 1) * (j < k ? A[r][j] : 1); G[i * (k + 1) + j] = G[j * (k + 1) + i] = s; }
        for (let i = 0; i < k; i++) G[i * (k + 1) + i] += lam * (m / 100);
        sol[lam] = Array.from({ length: k }, (_, o) => { const rhs = new Float64Array(k + 1); for (let i = 0; i < k + 1; i++) { let s = 0; for (let r = 0; r < m; r++) s += (i < k ? A[r][i] : 1) * B[r][o]; rhs[i] = s; } return solveLinear(G, rhs, k + 1) ?? new Float64Array(k + 1); });
      }
      for (let s = 0; s < n; s++) {
        if (meta[s].face % FOLDS !== fold) continue;
        const f = aligned.subarray(s * N3, (s + 1) * N3), t = truth(meta[s].face);
        add('detector (aligned)', f, t);
        void 0;
        add('training mean face', model.mean, t);
        const a = proj(f), rec = recon(a);
        for (const lam of lambdas) {
          const b = new Float64Array(k);
          for (let o = 0; o < k; o++) { let v = sol[lam][o][k]; for (let i = 0; i < k; i++) v += sol[lam][o][i] * a[i]; b[o] = v; }
          const p = recon(b);
          add(`learned (subspace only) lam ${lam}`, p, t);
          const q = Float64Array.from(p); for (let d = 0; d < N3; d++) q[d] += 0.5 * (f[d] - rec[d]);
          add(`learned + half residual lam ${lam}`, q, t);
        }
      }
      // Shifted picture style (different camera, glossy mottled skin): same fold models, never trained on this style.
      for (let s = 0; s < sn; s++) {
        if (sMeta[s].face % FOLDS !== fold) continue;
        const f = sAligned.subarray(s * N3, (s + 1) * N3), t = truth(sMeta[s].face);
        add('SHIFTED style: detector (aligned)', f, t);
        add('SHIFTED style: training mean face', model.mean, t);
        const a = proj(f);
        for (const lam of [1, 10]) {
          const b = new Float64Array(k);
          for (let o = 0; o < k; o++) { let v = sol[lam][o][k]; for (let i = 0; i < k; i++) v += sol[lam][o][i] * a[i]; b[o] = v; }
          add(`SHIFTED style: learned lam ${lam}`, recon(b), t);
        }
      }
    }
    const lines = Object.entries(acc).map(([name, a]) => `${name.padEnd(36)} vertex ${mean(a.vertex).toFixed(2)} | ${KEYS.map((k) => `${k} ${mean(a[k]).toFixed(2)}`).join(' ')}`);
    console.info(`[detlearn] ${n} detector samples, ${FOLDS}-fold by person, mean abs error mm\n${lines.join('\n')}`);
    expect(lines.length).toBeGreaterThan(4);
  }, 900_000);
});
