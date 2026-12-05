/**
 * RESEARCH ONLY. Leave-one-out: does fitting the fused face into a PCA shape model (built from the OTHER registered
 * scans) cut nose / chin / lip depth error on a held-out real face, beyond the population-mean prior alone?
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { ARC_POSES, PHONE_CAM, project, rng, similarityError, with478 } from '../review/reconstructionSynth';
import { fuseShape } from '../reconstruct/fusion';
import { buildShapeModel, fitShapeModel } from './shapeModel';

const FILE = path.resolve(__dirname, '../../research-data/ast-face/registered.f32');
const have = fs.existsSync(FILE);
const N3 = 468 * 3;
const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / a.length;
const alar = (p: ArrayLike<number>): number => (p[129 * 3 + 2] + p[358 * 3 + 2]) / 2;
const measures = (p: ArrayLike<number>, s: number) => ({
  nose: (p[4 * 3 + 2] - alar(p)) * s, chin: (p[152 * 3 + 2] - p[17 * 3 + 2]) * s, lip: (p[17 * 3 + 2] - p[2 * 3 + 2]) * s,
});

const CONFIGS: { name: string; k: number; zw: number; mu: number; alpha?: number }[] = [
  { name: 'none', k: 0, zw: 0, mu: 0 },
  { name: 'k20 z0.1 mu1 full', k: 20, zw: 0.1, mu: 1 },
  { name: 'k20 z0.1 mu1 zOnly1', k: 20, zw: 0.1, mu: 1, alpha: 1 },
  { name: 'k20 z0.1 mu1 zOnly.5', k: 20, zw: 0.1, mu: 1, alpha: 0.5 },
  { name: 'k20 z0.1 mu3 zOnly1', k: 20, zw: 0.1, mu: 3, alpha: 1 },
  { name: 'k10 z0.1 mu1 zOnly1', k: 10, zw: 0.1, mu: 1, alpha: 1 },
  { name: 'k20 z0.03 mu1 zOnly1', k: 20, zw: 0.03, mu: 1, alpha: 1 },
];

describe.skipIf(!have)('research: PCA shape model fit vs mean prior only', () => {
  it('compares depth error per scan type', () => {
    const buf = fs.readFileSync(FILE);
    const all = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    const count = all.length / N3;
    const faces = Array.from({ length: count }, (_, j) => Float64Array.from(all.subarray(j * N3, (j + 1) * N3)));
    const canon478 = with478(Float64Array.from(CANONICAL_POSITIONS));
    const scenarios: [string, [number, number][]][] = [['front only', [[0, 0]]], ['3 views +-30', [[0, 0], [-30, 0], [30, 0]]], ['full arc', ARC_POSES]];
    const R = rng(5);
    const subjects = Array.from({ length: Math.min(count, Number(process.env.PRIOR_N ?? 16)) }, (_, k) => Math.round((k * (count - 1)) / 15));
    type Acc = { v: number[]; nose: number[]; chin: number[]; lip: number[] };
    const acc: Record<string, Record<string, Acc>> = {};
    for (const [sn] of scenarios) { acc[sn] = {}; for (const c of CONFIGS) acc[sn][c.name] = { v: [], nose: [], chin: [], lip: [] }; }
    for (const j of subjects) {
      const others = faces.filter((_, i) => i !== j);
      const model = buildShapeModel(others, 40);
      const truth = faces[j], t478 = with478(truth), tm = measures(truth, 1);
      for (const [sn, poses] of scenarios) {
        const views = poses.map(([yaw, pitch]) => {
          const pt = project(t478, yaw, pitch, PHONE_CAM), pc = project(canon478, yaw, pitch, PHONE_CAM);
          const lm = Float32Array.from(pt.landmarks);
          for (let i = 0; i < 478; i++) {
            lm[i * 3 + 2] = pc.landmarks[i * 3 + 2];
            lm[i * 3] += (R.g() * 0.8) / PHONE_CAM.width; lm[i * 3 + 1] += (R.g() * 0.8) / PHONE_CAM.height;
          }
          return { landmarks: lm, width: PHONE_CAM.width, height: PHONE_CAM.height, distanceCm: PHONE_CAM.distanceCm };
        });
        const fused = fuseShape(views, { priorShape: model.mean }).positions;
        for (const c of CONFIGS) {
          let p: ArrayLike<number> = fused;
          if (c.k > 0) {
            const m = { ...model, comps: model.comps.slice(0, c.k), sigma: model.sigma.slice(0, c.k) };
            const w = new Float64Array(N3); for (let i = 0; i < 468; i++) { w[i * 3] = 1; w[i * 3 + 1] = 1; w[i * 3 + 2] = c.zw; }
            p = fitShapeModel(m, fused, w, c.mu);
            if (c.alpha !== undefined) { const q = Float64Array.from(fused); for (let i = 0; i < 468; i++) q[i * 3 + 2] = fused[i * 3 + 2] + c.alpha * (p[i * 3 + 2] - fused[i * 3 + 2]); p = q; }
          }
          const e = similarityError(p, truth), mm = measures(p, e.scale);
          const a = acc[sn][c.name];
          a.v.push(e.mean * 10); a.nose.push(Math.abs(mm.nose - tm.nose) * 10); a.chin.push(Math.abs(mm.chin - tm.chin) * 10); a.lip.push(Math.abs(mm.lip - tm.lip) * 10);
        }
      }
    }
    const lines: string[] = [];
    for (const [sn] of scenarios) for (const c of CONFIGS) {
      const a = acc[sn][c.name];
      lines.push(`${sn.padEnd(13)} ${c.name.padEnd(22)} vertex ${mean(a.v).toFixed(2)} nose ${mean(a.nose).toFixed(2)} chin ${mean(a.chin).toFixed(2)} lip ${mean(a.lip).toFixed(2)}`);
    }
    console.info(`[shapefit] ${subjects.length} held-out faces, mm\n${lines.join('\n')}`);
    expect(lines.length).toBe(scenarios.length * CONFIGS.length);
  }, 900_000);
});
