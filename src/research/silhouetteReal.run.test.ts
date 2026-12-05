/**
 * RESEARCH ONLY. Profile silhouette fit on REAL face shapes (registered AST-Face scans as truth) instead of a
 * distorted canonical face: does it still cut nose / chin / lip depth error after a full-arc fusion, with the
 * generic prior and with the population-mean prior? Masks are rendered from the true face (so mask quality,
 * hair and background are NOT tested).
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { ARC_POSES, PHONE_CAM, project, rng, similarityError, with478 } from '../review/reconstructionSynth';
import { fuseShape } from '../reconstruct/fusion';
import { refineWithSilhouettes, type SilhouetteView } from '../reconstruct/silhouette';

const FILE = path.resolve(__dirname, '../../research-data/ast-face/registered.f32');
const have = fs.existsSync(FILE);
const N3 = 468 * 3, W = 640, H = 640, S = 24;
const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / a.length;
const alar = (p: ArrayLike<number>): number => (p[129 * 3 + 2] + p[358 * 3 + 2]) / 2;
const measures = (p: ArrayLike<number>, s: number) => ({ nose: (p[4 * 3 + 2] - alar(p)) * s, chin: (p[152 * 3 + 2] - p[17 * 3 + 2]) * s, lip: (p[17 * 3 + 2] - p[2 * 3 + 2]) * s });

function simFor(yawDeg: number) {
  const a = (yawDeg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
  return { s: S, R: [c, 0, s, 0, 1, 0, -s, 0, c], t: [W / 2, -H / 2, 0] };
}
function rasterMask(pos: ArrayLike<number>, sim: ReturnType<typeof simFor>, D: number): Float32Array {
  const m = new Float32Array(W * H);
  const P = (i: number): [number, number] => {
    const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2], R = sim.R;
    let px = sim.s * (R[0] * x + R[1] * y + R[2] * z) + sim.t[0], py = -(sim.s * (R[3] * x + R[4] * y + R[5] * z) + sim.t[1]);
    const rho = 1 - (R[6] * x + R[7] * y + R[8] * z) / D; px = W / 2 + (px - W / 2) / rho; py = H / 2 + (py - H / 2) / rho;
    return [px, py];
  };
  for (let t = 0; t < CANONICAL_TRIANGLES.length; t += 3) {
    const [a, b, c] = [P(CANONICAL_TRIANGLES[t]), P(CANONICAL_TRIANGLES[t + 1]), P(CANONICAL_TRIANGLES[t + 2])];
    const x0 = Math.max(0, Math.floor(Math.min(a[0], b[0], c[0]))), x1 = Math.min(W - 1, Math.ceil(Math.max(a[0], b[0], c[0])));
    const y0 = Math.max(0, Math.floor(Math.min(a[1], b[1], c[1]))), y1 = Math.min(H - 1, Math.ceil(Math.max(a[1], b[1], c[1])));
    const area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    if (Math.abs(area) < 1e-9) continue;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const px = x + 0.5, py = y + 0.5;
      const w0 = ((b[0] - px) * (c[1] - py) - (c[0] - px) * (b[1] - py)) / area;
      const w1 = ((c[0] - px) * (a[1] - py) - (a[0] - px) * (c[1] - py)) / area;
      if (w0 >= 0 && w1 >= 0 && 1 - w0 - w1 >= 0) m[y * W + x] = 1;
    }
  }
  return m;
}

describe.skipIf(!have)('research: silhouette fit on real shapes', () => {
  it('measures depth error before and after the fit', () => {
    const buf = fs.readFileSync(FILE);
    const all = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    const count = all.length / N3;
    const sum = new Float64Array(N3);
    for (let j = 0; j < count; j++) for (let i = 0; i < N3; i++) sum[i] += all[j * N3 + i];
    const canon478 = with478(Float64Array.from(CANONICAL_POSITIONS));
    const R = rng(9);
    const D = PHONE_CAM.distanceCm;
    const subjects = Array.from({ length: Math.min(count, Number(process.env.PRIOR_N ?? 12)) }, (_, k) => Math.round((k * (count - 1)) / 11));
    const rows: Record<string, { nose: number[]; chin: number[]; lip: number[]; v: number[] }> = {};
    const add = (k: string, e: ReturnType<typeof similarityError>, m: ReturnType<typeof measures>, tm: ReturnType<typeof measures>): void => {
      rows[k] ??= { nose: [], chin: [], lip: [], v: [] };
      rows[k].v.push(e.mean * 10); rows[k].nose.push(Math.abs(m.nose - tm.nose) * 10); rows[k].chin.push(Math.abs(m.chin - tm.chin) * 10); rows[k].lip.push(Math.abs(m.lip - tm.lip) * 10);
    };
    for (const j of subjects) {
      const truth = Float64Array.from(all.subarray(j * N3, (j + 1) * N3)), truthF = Float32Array.from(truth);
      const loo = new Float64Array(N3); for (let i = 0; i < N3; i++) loo[i] = (sum[i] - all[j * N3 + i]) / (count - 1);
      const t478 = with478(truth), tm = measures(truth, 1);
      const views = ARC_POSES.map(([yaw, pitch]) => {
        const pt = project(t478, yaw, pitch, PHONE_CAM), pc = project(canon478, yaw, pitch, PHONE_CAM);
        const lm = Float32Array.from(pt.landmarks);
        for (let i = 0; i < 478; i++) { lm[i * 3 + 2] = pc.landmarks[i * 3 + 2]; lm[i * 3] += (R.g() * 0.8) / PHONE_CAM.width; lm[i * 3 + 1] += (R.g() * 0.8) / PHONE_CAM.height; }
        return { landmarks: lm, width: PHONE_CAM.width, height: PHONE_CAM.height, distanceCm: D };
      });
      const sil: SilhouetteView[] = [-45, 45, -38, 38].map((yaw) => {
        const sim = simFor(yaw);
        return { sim, mask: rasterMask(truthF, sim, D), maskWidth: W, maskHeight: H, width: W, height: H, yawDeg: yaw, distanceCm: D };
      });
      for (const [label, prior] of [['generic', undefined], ['mean', loo]] as const) {
        const fused = fuseShape(views, prior ? { priorShape: prior } : {}).positions;
        const e0 = similarityError(fused, truth);
        add(`${label} prior, fusion only`, e0, measures(fused, e0.scale), tm);
        // The silhouette sim is in the true-face frame at S px/cm; rescale the fused face into the same size first.
        const sc = e0.scale; const scaled = Float32Array.from(fused, (v) => v * sc);
        const rr = refineWithSilhouettes(scaled, sil, { perspectiveSensitivity: process.env.NOGUARD ? false : undefined }); console.info("[silreal] used", rr.viewsUsed, "max mm", rr.maxCorrectionMm.toFixed(2)); const r = rr.positions;
        const e1 = similarityError(r, truth);
        add(`${label} prior, + silhouette fit`, e1, measures(r, e1.scale), tm);
      }
    }
    const f = (a: number[]): string => mean(a).toFixed(2);
    const lines = Object.entries(rows).map(([k, v]) => `${k.padEnd(34)} vertex ${f(v.v)}  nose ${f(v.nose)}  chin ${f(v.chin)}  lip ${f(v.lip)}`);
    console.info(`[silreal] ${subjects.length} real faces, full-arc fusion, mm\n${lines.join('\n')}`);
    expect(lines.length).toBe(4);
  }, 900_000);
});
