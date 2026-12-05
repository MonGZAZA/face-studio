/**
 * RESEARCH ONLY. The side-outline fit on top of the fusion of REAL detector outputs (frontal + yaw +-35 samples): the fused nose is
 * average-like (detectorFuse.run.test.ts), so the outline, the only image evidence that does not pass through the detector, is
 * the thing that could still move it. Masks are drawn from the true shape with the same camera as the renders (perfect masks),
 * sims and distance come from the fusion exactly as in the product.
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { fuseShape } from '../reconstruct/fusion';
import { refineWithSilhouettes, type SilhouetteView } from '../reconstruct/silhouette';
import { project, similarityError, with478 } from '../review/reconstructionSynth';

const DIR = path.resolve(__dirname, '../../research-data');
const have = fs.existsSync(path.join(DIR, 'detector_samples_yawm35_0_98.f32')) && fs.existsSync(path.join(DIR, 'detector_samples_yaw35_0_98.f32'));
const ANG = process.env.ANG ?? '35';
const N3 = 468 * 3, W = 640, H = 640, D = 35;
const PPC = (H / 2) / (Math.tan((45 * Math.PI) / 360) * D);
const F = PPC * D;
const zmax = (p: ArrayLike<number>, ids: number[]): number => Math.max(...ids.map((i) => p[i * 3 + 2]));
const M = (p: ArrayLike<number>, s = 1) => ({ nose: (zmax(p, [1, 4, 5]) - p[2 * 3 + 2]) * 10 * s, lip: (p[17 * 3 + 2] - p[2 * 3 + 2]) * 10 * s, chin: (zmax(p, [152, 175, 199]) - p[2 * 3 + 2]) * 10 * s });
const mean = (a: number[]): number => a.reduce((s, v) => s + v, 0) / a.length;

type Meta = { face: number; yaw: number; pitch: number }[];
function load(tag: string): { det: Float32Array; meta: Meta } {
  const b = fs.readFileSync(path.join(DIR, `detector_samples_${tag}.f32`));
  return { det: new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4), meta: JSON.parse(fs.readFileSync(path.join(DIR, `detector_meta_${tag}.json`), 'utf8')) };
}
function toLandmarks(det: Float32Array, s: number): Float32Array {
  const lm = new Float32Array(478 * 3);
  for (let i = 0; i < 468; i++) { lm[i * 3] = (det[s * N3 + i * 3] * PPC) / W; lm[i * 3 + 1] = (-det[s * N3 + i * 3 + 1] * PPC) / H; lm[i * 3 + 2] = (-det[s * N3 + i * 3 + 2] * PPC) / W; }
  return lm;
}
/** Person mask of the true face (centred, rotated like the renderer), perspective camera at 35 cm. */
function maskOf(truth: ArrayLike<number>, yawDeg: number, pitchDeg: number): Float32Array {
  let cx = 0, cy = 0; for (let v = 0; v < 468; v++) { cx += truth[v * 3] / 468; cy += truth[v * 3 + 1] / 468; }
  const a = (yawDeg * Math.PI) / 180, b = (pitchDeg * Math.PI) / 180;
  const px = new Float64Array(468), py = new Float64Array(468);
  for (let v = 0; v < 468; v++) {
    const x = truth[v * 3] - cx, y = truth[v * 3 + 1] - cy, z = truth[v * 3 + 2];
    const x1 = Math.cos(a) * x + Math.sin(a) * z, z1 = -Math.sin(a) * x + Math.cos(a) * z;
    const y2 = Math.cos(b) * y - Math.sin(b) * z1, z2 = Math.sin(b) * y + Math.cos(b) * z1;
    px[v] = W / 2 + (F * x1) / (D - z2); py[v] = H / 2 - (F * y2) / (D - z2);
  }
  const m = new Float32Array(W * H);
  for (let t = 0; t < CANONICAL_TRIANGLES.length; t += 3) {
    const ia = CANONICAL_TRIANGLES[t], ib = CANONICAL_TRIANGLES[t + 1], ic = CANONICAL_TRIANGLES[t + 2];
    const x0 = Math.max(0, Math.floor(Math.min(px[ia], px[ib], px[ic]))), x1 = Math.min(W - 1, Math.ceil(Math.max(px[ia], px[ib], px[ic])));
    const y0 = Math.max(0, Math.floor(Math.min(py[ia], py[ib], py[ic]))), y1 = Math.min(H - 1, Math.ceil(Math.max(py[ia], py[ib], py[ic])));
    const area = (px[ib] - px[ia]) * (py[ic] - py[ia]) - (px[ic] - px[ia]) * (py[ib] - py[ia]);
    if (Math.abs(area) < 1e-9) continue;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const qx = x + 0.5, qy = y + 0.5;
      const w0 = ((px[ib] - qx) * (py[ic] - qy) - (px[ic] - qx) * (py[ib] - qy)) / area, w1 = ((px[ic] - qx) * (py[ia] - qy) - (px[ia] - qx) * (py[ic] - qy)) / area;
      if (w0 >= 0 && w1 >= 0 && 1 - w0 - w1 >= 0) m[y * W + x] = 1;
    }
  }
  return m;
}

describe.skipIf(!have)('research: outline fit on top of the real-detector fusion', () => {
  it('measures nose / lip / chin depth error before and after', () => {
    const tb = fs.readFileSync(path.join(DIR, 'ast-face/registered.f32'));
    const truthAll = new Float32Array(tb.buffer, tb.byteOffset, tb.byteLength / 4);
    const count = truthAll.length / N3;
    const front = load('0_98'), plus = load(`yaw${ANG}_0_98`), minus = load(`yawm${ANG}_0_98`);
    const idx = (m: Meta): Map<number, number> => { const r = new Map<number, number>(); m.forEach((x, i) => { if (!r.has(x.face)) r.set(x.face, i); }); return r; };
    const fi = idx(front.meta), pi = idx(plus.meta), mi = idx(minus.meta);
    const why: Record<string, number> = {}; const okDz: number[] = [];
    const keys = ['fusion only', 'outline fit (guard on)', 'outline fit (guard off)'];
    const acc: Record<string, { v: number[]; nose: number[]; lip: number[]; chin: number[]; mm: number[] }> = Object.fromEntries(keys.map((k) => [k, { v: [], nose: [], lip: [], chin: [], mm: [] }]));
    for (let j = 0; j < count; j++) {
      if (!fi.has(j) || !pi.has(j) || !mi.has(j)) continue;
      const truth = Float64Array.from(truthAll.subarray(j * N3, (j + 1) * N3)), tm = M(truth);
      const obs = [
        { landmarks: toLandmarks(front.det, fi.get(j)!), width: W, height: H, distanceCm: D },
        { landmarks: toLandmarks(plus.det, pi.get(j)!), width: W, height: H, distanceCm: D },
        { landmarks: toLandmarks(minus.det, mi.get(j)!), width: W, height: H, distanceCm: D },
      ];
      const fused = fuseShape(obs);
      // TRUEPOSE=1: take the view poses from the TRUE landmarks instead of the detector's (tests whether pose error is what ruins the outline fit).
      let sims = fused.alignments;
      let base = fused.positions;
      if (process.env.TRUEPOSE) {
        let cx = 0, cy = 0; for (let v = 0; v < 468; v++) { cx += truth[v * 3] / 468; cy += truth[v * 3 + 1] / 468; }
        const centred = Float64Array.from(truth); for (let v = 0; v < 468; v++) { centred[v * 3] -= cx; centred[v * 3 + 1] -= cy; }
        const t478 = with478(centred);
        const cam = { width: W, height: H, focalPx: F, distanceCm: D };
        const poses = [front.meta[fi.get(j)!], plus.meta[pi.get(j)!], minus.meta[mi.get(j)!]];
        const tobs = poses.map((p) => ({ landmarks: project(t478, p.yaw, p.pitch, cam).landmarks, width: W, height: H, distanceCm: D }));
        const ft = fuseShape(tobs);
        sims = ft.alignments;
        if (process.env.PERTURB) {
          // Model = the fusion of the TRUE landmarks (consistent with its sims) with the nose pushed forward 3 mm, the lower lip back 3 mm, the chin forward 3 mm.
          base = Float32Array.from(ft.positions);
          const bump = (c: number, r: number, dz: number): void => { for (let v = 0; v < 468; v++) { const d = Math.hypot(ft.positions[v * 3] - ft.positions[c * 3], ft.positions[v * 3 + 1] - ft.positions[c * 3 + 1], ft.positions[v * 3 + 2] - ft.positions[c * 3 + 2]); base[v * 3 + 2] += dz * Math.exp(-(d * d) / (2 * r * r)); } };
          bump(1, 1.2, 0.3); bump(17, 1.1, -0.3); bump(152, 1.4, 0.3);
        }
      }
      const views: SilhouetteView[] = [[1, plus.meta[pi.get(j)!]], [2, minus.meta[mi.get(j)!]]].map(([k, mt]) => ({
        sim: sims[k as number].sim, mask: maskOf(truth, (mt as Meta[number]).yaw, (mt as Meta[number]).pitch), maskWidth: W, maskHeight: H, width: W, height: H,
        yawDeg: sims[k as number].yawDeg, distanceCm: D,
      }));
      const record = (key: string, p: Float32Array, mm = 0): void => {
        const e = similarityError(p, truth), m = M(p, e.scale), a = acc[key];
        a.v.push(e.mean * 10); a.nose.push(Math.abs(m.nose - tm.nose)); a.lip.push(Math.abs(m.lip - tm.lip)); a.chin.push(Math.abs(m.chin - tm.chin)); a.mm.push(mm);
      };
      record('fusion only', base);
      const on = refineWithSilhouettes(base, views);
      record('outline fit (guard on)', on.positions, on.maxCorrectionMm);
      const dbg: { yaw: number; v: number; why: string; dzMm?: number }[] = [];
      const off = refineWithSilhouettes(base, views, { perspectiveSensitivity: false, debug: dbg });
      for (const d of dbg) { const k = d.why.replace(/[0-9.-]+/g, '#'); why[k] = (why[k] ?? 0) + 1; if (d.dzMm !== undefined && d.why.startsWith('ok')) okDz.push(d.dzMm); }
      record('outline fit (guard off)', off.positions, off.maxCorrectionMm);
    }
    const f = (a: number[]): string => mean(a).toFixed(2);
    const lines = keys.map((k) => `${k.padEnd(26)} vertex ${f(acc[k].v)} | nose ${f(acc[k].nose)} lip ${f(acc[k].lip)} chin ${f(acc[k].chin)} | mean max correction ${f(acc[k].mm)} mm`);
    console.info(`[outline] ${acc['fusion only'].v.length} faces, fused real-detector output, mm\n${lines.join('\n')}`);
    console.info('[outline] reasons: ' + JSON.stringify(why) + '; accepted readings ' + okDz.length + ', mean dz ' + (okDz.length ? mean(okDz).toFixed(2) : 'n/a') + ' mm, mean |dz| ' + (okDz.length ? mean(okDz.map(Math.abs)).toFixed(2) : 'n/a'));
    expect(lines.length).toBe(3);
  }, 900_000);
});
