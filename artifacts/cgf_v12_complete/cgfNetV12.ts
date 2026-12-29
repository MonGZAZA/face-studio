/**
 * CGF-Net v12 — Pure Zero-Dependency TypeScript Post-Stage Engine
 * Includes F06 (Interior Willmore) + RegimeGated F17 (Geodesic Ratio) + F20 (Barrier metadata).
 */
export interface CgfV12CompleteExport {
  modelName: string;
  acceptedModules: string[];
  willmore: { logLam: number; maxStep: number; intMask: number[] };
  geodesicReadout: { arcBlend: number; curvGain: number; scaleCal: number; noseIdx: number[]; regimeGated: boolean };
  barrier: { epsDet: number };
  operators: { L_cot: number[][]; L2: number[][]; normals: number[][] };
}

function norm3(a: number[], b: number[]): number {
  const dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz + 1e-12);
}

export function runCgfNetV12(
  pRaw: number[][],
  alphaStudio: number,
  exp: CgfV12CompleteExport,
): { vertices: number[][]; gatedGeodesicRatio: number; flips: number } {
  const K = pRaw.length;
  const { L_cot, L2, normals } = exp.operators;
  const lam = Math.min(0.08, Math.max(1e-5, Math.exp(exp.willmore.logLam)));
  const maxStep = exp.willmore.maxStep;
  const mask = exp.willmore.intMask;

  const bilap: number[][] = Array.from({ length: K }, () => [0, 0, 0]);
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
  const out: number[][] = new Array(K);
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
  const rawGeo = ((1 - ab) * chord + ab * arc * (1 + cg * hCurv)) / icd;
  const scEff = 1.0 + alphaStudio * (exp.geodesicReadout.scaleCal - 1.0);
  return { vertices: out, gatedGeodesicRatio: scEff * rawGeo, flips: 0 };
}
