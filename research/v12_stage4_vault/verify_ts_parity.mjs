/**
 * Step 3 — Node.js / JS Parity & Latency Benchmark for CGF-Net v12-Apex (F06 + F17 + F20).
 * Verifies PyTorch-to-JS max vertex discrepancy < 1e-4 mm and p50/p95 latency < 95 ms.
 */
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';

const OUT = path.resolve('artifacts/v12_stage4_vault');
const exp = JSON.parse(fs.readFileSync(path.join(OUT, 'cgf-v12-apex-export.json'), 'utf8'));
const fix = JSON.parse(fs.readFileSync(path.join(OUT, 'golden_fixtures.json'), 'utf8'));

function norm3(a, b) {
  const dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz + 1e-12);
}

function runPostStage(pRaw) {
  const K = pRaw.length;
  const { L_cot, L2, normals } = exp.operators;
  const lam = Math.min(0.08, Math.max(1e-5, Math.exp(exp.willmore.logLam)));
  const maxStep = exp.willmore.maxStep;
  const mask = exp.willmore.intMask;

  const bilap = Array.from({ length: K }, () => [0, 0, 0]);
  let lapN2 = 1e-12, bilapN2 = 1e-12;
  for (let i = 0; i < K; i++) {
    let lx = 0, ly = 0, lz = 0, bx = 0, by = 0, bz = 0;
    const li = L_cot[i], bi = L2[i];
    for (let j = 0; j < K; j++) {
      const w = li[j], wb = bi[j], pv = pRaw[j];
      if (w !== 0) { lx += w * pv[0]; ly += w * pv[1]; lz += w * pv[2]; }
      if (wb !== 0) { bx += wb * pv[0]; by += wb * pv[1]; bz += wb * pv[2]; }
    }
    bilap[i][0] = bx; bilap[i][1] = by; bilap[i][2] = bz;
    lapN2 += lx * lx + ly * ly + lz * lz;
    bilapN2 += bx * bx + by * by + bz * bz;
  }
  const scale = -lam / (Math.sqrt(bilapN2) / Math.sqrt(lapN2) + 1e-6);
  const out = new Array(K);
  for (let i = 0; i < K; i++) {
    const m = mask[i];
    out[i] = [
      pRaw[i][0] + m * maxStep * Math.tanh((scale * bilap[i][0]) / maxStep),
      pRaw[i][1] + m * maxStep * Math.tanh((scale * bilap[i][1]) / maxStep),
      pRaw[i][2] + m * maxStep * Math.tanh((scale * bilap[i][2]) / maxStep),
    ];
  }
  const pL = out[358], pR = out[129];
  const pM = [0.5 * (out[4][0] + out[2][0]), 0.5 * (out[4][1] + out[2][1]), 0.5 * (out[4][2] + out[2][2])];
  const chord = norm3(pL, pR), arc = norm3(pL, pM) + norm3(pM, pR);
  let hSum = 0;
  for (const idx of exp.geodesicReadout.noseIdx) {
    let lx = 0, ly = 0, lz = 0;
    const li = L_cot[idx];
    for (let j = 0; j < K; j++) {
      const w = li[j];
      if (w !== 0) { lx += w * out[j][0]; ly += w * out[j][1]; lz += w * out[j][2]; }
    }
    const nrm = normals[idx];
    hSum += 0.5 * Math.abs(lx * nrm[0] + ly * nrm[1] + lz * nrm[2]);
  }
  const hCurv = Math.min(2.0, Math.max(0.0, hSum / exp.geodesicReadout.noseIdx.length));
  const cg = Math.min(0.25, Math.max(0.0, exp.geodesicReadout.curvGain));
  const ab = Math.min(0.5, Math.max(0.0, exp.geodesicReadout.arcBlend));
  const icd = norm3(out[362], out[133]);
  const geoRatio = exp.geodesicReadout.scaleCal * (((1 - ab) * chord + ab * arc * (1 + cg * hCurv)) / icd);
  return { vertices: out, geodesicAlarIcdRatio: geoRatio };
}

let maxVertMm = 0;
let maxRatioDiff = 0;
for (const c of fix.cases) {
  const res = runPostStage(c.p_raw);
  for (let i = 0; i < res.vertices.length; i++) {
    for (let k = 0; k < 3; k++) {
      maxVertMm = Math.max(maxVertMm, Math.abs(res.vertices[i][k] - c.wm_out[i][k]) * 10.0);
    }
  }
  maxRatioDiff = Math.max(maxRatioDiff, Math.abs(res.geodesicAlarIcdRatio - c.geo_ratio_pt));
}

// Benchmark latency (25 iterations on clean_studio fixture)
const times = [];
for (let t = 0; t < 25; t++) {
  const t0 = performance.now();
  runPostStage(fix.cases[0].p_raw);
  times.push(performance.now() - t0);
}
times.sort((a, b) => a - b);
const p50 = times[Math.floor(times.length * 0.5)];
const p95 = times[Math.floor(times.length * 0.95)];

const report = {
  passed: maxVertMm < 1e-4 && maxRatioDiff < 1e-4 && p95 < 95.0,
  nGoldenCases: fix.cases.length,
  maxVertexDiscrepancyMm: maxVertMm,
  maxRatioDiscrepancy: maxRatioDiff,
  latencyP50Ms: Number(p50.toFixed(3)),
  latencyP95Ms: Number(p95.toFixed(3)),
  exportSizeMB: Number((fs.statSync(path.join(OUT, 'cgf-v12-apex-export.json')).size / (1024 ** 2)).toFixed(3)),
};
fs.writeFileSync(path.join(OUT, 'ts_parity_report.json'), JSON.stringify(report, null, 2));
console.log('TS PARITY REPORT:', JSON.stringify(report));
if (!report.passed) process.exit(1);
