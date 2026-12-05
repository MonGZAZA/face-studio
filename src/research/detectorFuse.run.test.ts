/**
 * RESEARCH ONLY. The product's own fusion run on REAL detector outputs: for each registered face, one near-frontal export sample,
 * one yaw +35 and one yaw -35 sample (all produced by the app's MediaPipe on shaded renders, camera 35 cm) are turned back into
 * normalised landmarks and fused with fuseShape (generic prior, then the population-mean prior). The fused nose / lip / chin depth
 * and widths are compared with the true shape: slope and correlation, and the error against the generic and the mean face.
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { fuseShape } from '../reconstruct/fusion';
import { similarityError } from '../review/reconstructionSynth';

const DIR = path.resolve(__dirname, '../../research-data');
const have = fs.existsSync(path.join(DIR, 'detector_samples_yawm35_0_98.f32')) && fs.existsSync(path.join(DIR, 'detector_samples_yaw35_0_98.f32'));
const N3 = 468 * 3, W = 640, H = 640;
const PX_PER_CM = (H / 2) / (Math.tan((45 * Math.PI) / 360) * 35);
const zmax = (p: ArrayLike<number>, ids: number[]): number => Math.max(...ids.map((i) => p[i * 3 + 2]));
const d2 = (p: ArrayLike<number>, a: number, b: number): number => Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1]);
const M = (p: ArrayLike<number>, s = 1) => ({
  nose: (zmax(p, [1, 4, 5]) - p[2 * 3 + 2]) * 10 * s, lip: (p[17 * 3 + 2] - p[2 * 3 + 2]) * 10 * s, chin: (zmax(p, [152, 175, 199]) - p[2 * 3 + 2]) * 10 * s,
  noseW: d2(p, 129, 358) * 10 * s, mouthW: d2(p, 61, 291) * 10 * s, faceW: d2(p, 234, 454) * 10 * s,
});
type K = keyof ReturnType<typeof M>;
const KEYS: K[] = ['nose', 'lip', 'chin', 'noseW', 'mouthW', 'faceW'];
const mean = (a: number[]): number => a.reduce((s, v) => s + v, 0) / a.length;

function load(tag: string): { det: Float32Array; meta: { face: number }[] } {
  const b = fs.readFileSync(path.join(DIR, `detector_samples_${tag}.f32`));
  return { det: new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4), meta: JSON.parse(fs.readFileSync(path.join(DIR, `detector_meta_${tag}.json`), 'utf8')) };
}
/** Detector cm-frame points (x*W/ppc, -y*H/ppc, -z*W/ppc) back to normalised MediaPipe landmarks (478 values per point set; iris left at 0). */
function toLandmarks(det: Float32Array, s: number): Float32Array {
  const lm = new Float32Array(478 * 3);
  for (let i = 0; i < 468; i++) {
    lm[i * 3] = (det[s * N3 + i * 3] * PX_PER_CM) / W;
    lm[i * 3 + 1] = (-det[s * N3 + i * 3 + 1] * PX_PER_CM) / H;
    lm[i * 3 + 2] = (-det[s * N3 + i * 3 + 2] * PX_PER_CM) / W;
  }
  return lm;
}

describe.skipIf(!have)('research: product fusion on real detector outputs', () => {
  it('measures how the fused face follows the true face', () => {
    const tb = fs.readFileSync(path.join(DIR, 'ast-face/registered.f32'));
    const truthAll = new Float32Array(tb.buffer, tb.byteOffset, tb.byteLength / 4);
    const count = truthAll.length / N3;
    const front = load('0_98'), plus = load('yaw35_0_98'), minus = load('yawm35_0_98');
    const idx = (m: { face: number }[]): Map<number, number> => { const r = new Map<number, number>(); m.forEach((x, i) => { if (!r.has(x.face)) r.set(x.face, i); }); return r; };
    const fi = idx(front.meta), pi = idx(plus.meta), mi = idx(minus.meta);
    const sum = new Float64Array(N3); for (let j = 0; j < count; j++) for (let i = 0; i < N3; i++) sum[i] += truthAll[j * N3 + i];
    const configs: [string, (j: number) => { prior?: Float64Array; views: number }][] = [
      ['3 views, generic prior', () => ({ views: 3 })],
      ['3 views, mean prior (LOO)', (j) => ({ views: 3, prior: Float64Array.from(sum, (v, i) => (v - truthAll[j * N3 + i]) / (count - 1)) })],
      ['front only, generic prior', () => ({ views: 1 })],
      ['front only, mean prior (LOO)', (j) => ({ views: 1, prior: Float64Array.from(sum, (v, i) => (v - truthAll[j * N3 + i]) / (count - 1)) })],
    ];
    const lines: string[] = [];
    for (const [name, cfg] of configs) {
      const xs: Record<K, number[]> = Object.fromEntries(KEYS.map((k) => [k, [] as number[]])) as Record<K, number[]>;
      const ys: Record<K, number[]> = Object.fromEntries(KEYS.map((k) => [k, [] as number[]])) as Record<K, number[]>;
      const err: number[] = [], absErr: Record<K, number[]> = Object.fromEntries(KEYS.map((k) => [k, [] as number[]])) as Record<K, number[]>;
      for (let j = 0; j < count; j++) {
        if (!fi.has(j) || !pi.has(j) || !mi.has(j)) continue;
        const c = cfg(j);
        const obs = [{ landmarks: toLandmarks(front.det, fi.get(j)!), width: W, height: H, distanceCm: 35 }];
        if (c.views === 3) obs.push({ landmarks: toLandmarks(plus.det, pi.get(j)!), width: W, height: H, distanceCm: 35 }, { landmarks: toLandmarks(minus.det, mi.get(j)!), width: W, height: H, distanceCm: 35 });
        const f = fuseShape(obs, c.prior ? { priorShape: c.prior } : {}).positions;
        const truth = Float64Array.from(truthAll.subarray(j * N3, (j + 1) * N3));
        const e = similarityError(f, truth);
        err.push(e.mean * 10);
        const mt = M(truth), mf = M(f, e.scale);
        for (const k of KEYS) { xs[k].push(mt[k]); ys[k].push(mf[k]); absErr[k].push(Math.abs(mf[k] - mt[k])); }
      }
      const slope = (k: K): string => {
        const a = xs[k], b = ys[k], n = a.length, ma = mean(a), mb = mean(b);
        let sxy = 0, sxx = 0, syy = 0; for (let i = 0; i < n; i++) { sxy += (a[i] - ma) * (b[i] - mb); sxx += (a[i] - ma) ** 2; syy += (b[i] - mb) ** 2; }
        return `${k} slope ${(sxy / sxx).toFixed(2)} corr ${(sxy / Math.sqrt(sxx * syy)).toFixed(2)} err ${mean(absErr[k]).toFixed(2)}`;
      };
      lines.push(`${name.padEnd(30)} vertex ${mean(err).toFixed(2)} mm | ${KEYS.map(slope).join(' | ')}`);
    }
    console.info(`[fuse] ${count} faces, real detector outputs\n${lines.join('\n')}`);
    expect(lines.length).toBe(4);
  }, 900_000);
});
