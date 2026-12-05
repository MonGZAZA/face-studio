/**
 * RESEARCH ONLY. Does training the correction on several picture styles make it survive a style it has never seen?
 * Styles: A (camera 35 cm, 45 deg, matte), B (48 cm, 38 deg, glossy, mottled), C (28 cm, 58 deg, mid-gloss, dark background).
 * 7-fold by person; test on C only. Training on A only, on A + B, and the training-mean face as the baseline.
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
const have = fs.existsSync(path.join(DIR, 'detector_samples_shift2_0_98.f32')) && fs.existsSync(path.join(DIR, 'detector_samples_shift_0_98.f32'));
const N3 = 468 * 3;
const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / a.length;
const zmax = (p: ArrayLike<number>, ids: number[]): number => Math.max(...ids.map((i) => p[i * 3 + 2]));
const d2 = (p: ArrayLike<number>, a: number, b: number): number => Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1]);
const M = (p: ArrayLike<number>, s: number) => ({
  nose: (zmax(p, [1, 4, 5]) - p[2 * 3 + 2]) * s, lip: (p[17 * 3 + 2] - p[2 * 3 + 2]) * s, chin: (zmax(p, [152, 175, 199]) - p[2 * 3 + 2]) * s,
  noseW: d2(p, 129, 358) * s, mouthW: d2(p, 61, 291) * s, faceW: d2(p, 234, 454) * s,
});
type K = keyof ReturnType<typeof M>;
const KEYS: K[] = ['nose', 'lip', 'chin', 'noseW', 'mouthW', 'faceW'];
const w = new Float64Array(468); for (const i of LM.rigid) w[i] = 1;

function loadAligned(tag: string): { al: Float64Array; face: number[] } {
  const b = fs.readFileSync(path.join(DIR, `detector_samples_${tag}.f32`));
  const det = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  const meta: { face: number }[] = JSON.parse(fs.readFileSync(path.join(DIR, `detector_meta_${tag}.json`), 'utf8'));
  const al = new Float64Array(meta.length * N3);
  for (let s = 0; s < meta.length; s++) {
    const src = det.subarray(s * N3, (s + 1) * N3), sim = hornSimilarity(src, CANONICAL_POSITIONS, w);
    for (let i = 0; i < 468; i++) al.set(applySim(sim, src, i), s * N3 + i * 3);
  }
  return { al, face: meta.map((m) => m.face) };
}

describe.skipIf(!have)('research: training on several picture styles', () => {
  it('tests on a style never seen in training', () => {
    const tb = fs.readFileSync(path.join(DIR, 'ast-face/registered.f32'));
    const truthAll = new Float32Array(tb.buffer, tb.byteOffset, tb.byteLength / 4);
    const count = truthAll.length / N3;
    const truth = (j: number): Float64Array => Float64Array.from(truthAll.subarray(j * N3, (j + 1) * N3));
    const A = loadAligned('0_98'), B = loadAligned('shift_0_98'), C = loadAligned('shift2_0_98');
    const FOLDS = 7, KC = 30, lam = 1;
    const acc: Record<string, Record<string, number[]>> = {};
    const add = (name: string, p: ArrayLike<number>, t: Float64Array): void => {
      const e = similarityError(p, t), mp = M(p, e.scale), mt = M(t, 1);
      const a = (acc[name] ??= { vertex: [], ...Object.fromEntries(KEYS.map((k) => [k, [] as number[]])) } as Record<string, number[]>);
      a.vertex.push(e.mean * 10); for (const k of KEYS) a[k].push(Math.abs(mp[k] - mt[k]) * 10);
    };
    for (let fold = 0; fold < FOLDS; fold++) {
      const train = Array.from({ length: count }, (_, j) => j).filter((j) => j % FOLDS !== fold);
      const model = buildShapeModel(train.map(truth), KC), k = model.comps.length;
      const proj = (x: ArrayLike<number>): Float64Array => { const a = new Float64Array(k); for (let c = 0; c < k; c++) { let s = 0; for (let d = 0; d < N3; d++) s += model.comps[c][d] * (x[d] - model.mean[d]); a[c] = s; } return a; };
      const recon = (a: ArrayLike<number>): Float64Array => { const o = Float64Array.from(model.mean); for (let c = 0; c < k; c++) for (let d = 0; d < N3; d++) o[d] += a[c] * model.comps[c][d]; return o; };
      const fit = (sets: { al: Float64Array; face: number[] }[]): Float64Array[] => {
        const X: Float64Array[] = [], Y: Float64Array[] = [];
        for (const S of sets) for (let s = 0; s < S.face.length; s++) if (S.face[s] % FOLDS !== fold) { X.push(proj(S.al.subarray(s * N3, (s + 1) * N3))); Y.push(proj(truth(S.face[s]))); }
        const m = X.length, G = new Float64Array((k + 1) * (k + 1));
        for (let i = 0; i < k + 1; i++) for (let j = i; j < k + 1; j++) { let s = 0; for (let r = 0; r < m; r++) s += (i < k ? X[r][i] : 1) * (j < k ? X[r][j] : 1); G[i * (k + 1) + j] = G[j * (k + 1) + i] = s; }
        for (let i = 0; i < k; i++) G[i * (k + 1) + i] += lam * (m / 100);
        return Array.from({ length: k }, (_, o) => { const rhs = new Float64Array(k + 1); for (let i = 0; i < k + 1; i++) { let s = 0; for (let r = 0; r < m; r++) s += (i < k ? X[r][i] : 1) * Y[r][o]; rhs[i] = s; } return solveLinear(G, rhs, k + 1) ?? new Float64Array(k + 1); });
      };
      const apply = (W: Float64Array[], x: ArrayLike<number>): Float64Array => { const a = proj(x), b = new Float64Array(k); for (let o = 0; o < k; o++) { let v = W[o][k]; for (let i = 0; i < k; i++) v += W[o][i] * a[i]; b[o] = v; } return recon(b); };
      const WA = fit([A]), WAB = fit([A, B]);
      for (let s = 0; s < C.face.length; s++) {
        if (C.face[s] % FOLDS !== fold) continue;
        const f = C.al.subarray(s * N3, (s + 1) * N3), t = truth(C.face[s]);
        add('style C: detector (aligned)', f, t);
        add('style C: training-mean face', model.mean, t);
        add('style C: trained on A only', apply(WA, f), t);
        add('style C: trained on A + B', apply(WAB, f), t);
      }
    }
    const lines = Object.entries(acc).map(([n, a]) => `${n.padEnd(34)} vertex ${mean(a.vertex).toFixed(2)} | ${KEYS.map((k) => `${k} ${mean(a[k]).toFixed(2)}`).join(' ')}`);
    console.info(`[style] 7-fold by person, mean abs error mm\n${lines.join('\n')}`);
    expect(lines.length).toBe(4);
  }, 900_000);
});
