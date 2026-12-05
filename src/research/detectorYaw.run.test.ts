/**
 * RESEARCH ONLY. Does the real detector's depth follow the real face better on a turned head (about 35 degrees) than on a
 * frontal one? Aligned detector landmarks (similarity onto the generic face) against the registered true shape, slope and
 * correlation per measure, for the frontal-ish export and the yaw-35 export.
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { applySim, hornSimilarity } from '../reconstruct/align';

const DIR = path.resolve(__dirname, '../../research-data');
const have = fs.existsSync(path.join(DIR, 'detector_samples_yaw35_0_98.f32'));
const N3 = 468 * 3;
const zmax = (p: ArrayLike<number>, ids: number[]): number => Math.max(...ids.map((i) => p[i * 3 + 2]));
const d2 = (p: ArrayLike<number>, a: number, b: number): number => Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1]);
const M = (p: ArrayLike<number>) => ({
  nose: (zmax(p, [1, 4, 5]) - p[2 * 3 + 2]) * 10, lip: (p[17 * 3 + 2] - p[2 * 3 + 2]) * 10, chin: (zmax(p, [152, 175, 199]) - p[2 * 3 + 2]) * 10,
  noseW: d2(p, 129, 358) * 10, mouthW: d2(p, 61, 291) * 10, faceW: d2(p, 234, 454) * 10, noseL: d2(p, 168, 2) * 10,
});
type K = keyof ReturnType<typeof M>;
const KEYS: K[] = ['nose', 'lip', 'chin', 'noseW', 'mouthW', 'faceW', 'noseL'];

function load(file: string): { det: Float32Array; meta: { face: number }[] } {
  const b = fs.readFileSync(path.join(DIR, `detector_samples_${file}.f32`));
  return { det: new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4), meta: JSON.parse(fs.readFileSync(path.join(DIR, `detector_meta_${file}.json`), 'utf8')) };
}

describe.skipIf(!have)('research: detector depth on turned heads', () => {
  it('compares slope and correlation, frontal against yaw 35', () => {
    const tb = fs.readFileSync(path.join(DIR, 'ast-face/registered.f32'));
    const truthAll = new Float32Array(tb.buffer, tb.byteOffset, tb.byteLength / 4);
    const w = new Float64Array(468); for (const i of LM.rigid) w[i] = 1;
    const out: string[] = [];
    for (const [label, file] of [['frontal-ish (+-12 deg)', '0_98'], ['turned (yaw 35 +-4 deg)', 'yaw35_0_98']] as const) {
      const { det, meta } = load(file);
      const x: Record<K, number[]> = Object.fromEntries(KEYS.map((k) => [k, [] as number[]])) as Record<K, number[]>;
      const y: Record<K, number[]> = Object.fromEntries(KEYS.map((k) => [k, [] as number[]])) as Record<K, number[]>;
      for (let s = 0; s < meta.length; s++) {
        const src = det.subarray(s * N3, (s + 1) * N3);
        const sim = hornSimilarity(src, CANONICAL_POSITIONS, w);
        const al = new Float64Array(N3); for (let i = 0; i < 468; i++) al.set(applySim(sim, src, i), i * 3);
        const mt = M(truthAll.subarray(meta[s].face * N3, (meta[s].face + 1) * N3)), md = M(al);
        for (const k of KEYS) { x[k].push(mt[k]); y[k].push(md[k]); }
      }
      const fit = (k: K): string => {
        const a = x[k], b = y[k], n = a.length, ma = a.reduce((s, v) => s + v, 0) / n, mb = b.reduce((s, v) => s + v, 0) / n;
        let sxy = 0, sxx = 0, syy = 0; for (let i = 0; i < n; i++) { sxy += (a[i] - ma) * (b[i] - mb); sxx += (a[i] - ma) ** 2; syy += (b[i] - mb) ** 2; }
        return `${k} truth ${ma.toFixed(1)}+-${Math.sqrt(sxx / n).toFixed(1)} det ${mb.toFixed(1)}+-${Math.sqrt(syy / n).toFixed(1)} slope ${(sxy / sxx).toFixed(2)} corr ${(sxy / Math.sqrt(sxx * syy)).toFixed(2)}`;
      };
      out.push(`${label} (${meta.length} samples)`, ...KEYS.map(fit));
    }
    console.info(`[yaw]\n${out.join('\n')}`);
    expect(out.length).toBeGreaterThan(10);
  });
});
