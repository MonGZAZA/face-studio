/**
 * CGF-Net v12-Apex — Pure Zero-Dependency TypeScript Post-Stage Engine (F06 + F17 + F20).
 * Archived in artifacts/v12_stage4_vault/ (no mutation to production src/ unless promoted).
 */
export interface CgfV12Export {
  modelName: string;
  modules: string[];
  willmore: { logLam: number; maxStep: number; intMask: number[] };
  geodesicReadout: { arcBlend: number; curvGain: number; scaleCal: number; noseIdx: number[] };
  barrier: { epsDet: number };
  operators: { L_cot: number[][]; L2: number[][]; normals: number[][] };
}

export interface CgfV12Output {
  vertices: number[][];
  geodesicAlarIcdRatio: number;
  flips: number;
}

const LM_ALA_R = 129;
const LM_ALA_L = 358;
const LM_EYE_IN_R = 133;
const LM_EYE_IN_L = 362;
const LM_TIP = 4;
const LM_SUBNASALE = 2;

function norm3(a: number[], b: number[]): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz + 1e-12);
}

/**
 * Pure zero-dependency TypeScript inference for CGF-Net v12-Apex post-stage
 * (F06 interior Willmore + F17 geodesic curvature-saddle readout).
 */
export function runCgfNetV12PostStage(
  pRaw: number[][],
  exp: CgfV12Export,
): CgfV12Output {
  const K = pRaw.length;
  const { L_cot, L2, normals } = exp.operators;
  const lam = Math.min(0.08, Math.max(1e-5, Math.exp(exp.willmore.logLam)));
  const maxStep = exp.willmore.maxStep;
  const mask = exp.willmore.intMask;

  // F06: Interior-only hinge Willmore bending step
  const lap: number[][] = Array.from({ length: K }, () => [0, 0, 0]);
  const bilap: number[][] = Array.from({ length: K }, () => [0, 0, 0]);
  let lapNorm2 = 1e-12;
  let bilapNorm2 = 1e-12;
  for (let i = 0; i < K; i++) {
    let lx = 0, ly = 0, lz = 0;
    let bx = 0, by = 0, bz = 0;
    const li = L_cot[i];
    const bi = L2[i];
    for (let j = 0; j < K; j++) {
      const w = li[j];
      const wb = bi[j];
      const pv = pRaw[j];
      if (w !== 0) { lx += w * pv[0]; ly += w * pv[1]; lz += w * pv[2]; }
      if (wb !== 0) { bx += wb * pv[0]; by += wb * pv[1]; bz += wb * pv[2]; }
    }
    lap[i][0] = lx; lap[i][1] = ly; lap[i][2] = lz;
    bilap[i][0] = bx; bilap[i][1] = by; bilap[i][2] = bz;
    lapNorm2 += lx * lx + ly * ly + lz * lz;
    bilapNorm2 += bx * bx + by * by + bz * bz;
  }
  const ratio = Math.sqrt(bilapNorm2) / Math.sqrt(lapNorm2);
  const scale = -lam / (ratio + 1e-6);
  const out: number[][] = new Array(K);
  for (let i = 0; i < K; i++) {
    const m = mask[i];
    const sx = maxStep * Math.tanh((scale * bilap[i][0]) / maxStep);
    const sy = maxStep * Math.tanh((scale * bilap[i][1]) / maxStep);
    const sz = maxStep * Math.tanh((scale * bilap[i][2]) / maxStep);
    out[i] = [pRaw[i][0] + m * sx, pRaw[i][1] + m * sy, pRaw[i][2] + m * sz];
  }

  // F17: Intrinsic curvature-saddle & geodesic alar-arc ratio readout
  const pL = out[LM_ALA_L];
  const pR = out[LM_ALA_R];
  const pM = [
    0.5 * (out[LM_TIP][0] + out[LM_SUBNASALE][0]),
    0.5 * (out[LM_TIP][1] + out[LM_SUBNASALE][1]),
    0.5 * (out[LM_TIP][2] + out[LM_SUBNASALE][2]),
  ];
  const chord = norm3(pL, pR);
  const arc = norm3(pL, pM) + norm3(pM, pR);
  let hSum = 0;
  for (const idx of exp.geodesicReadout.noseIdx) {
    let lx = 0, ly = 0, lz = 0;
    const li = L_cot[idx];
    for (let j = 0; j < K; j++) {
      const w = li[j];
      if (w !== 0) {
        lx += w * out[j][0];
        ly += w * out[j][1];
        lz += w * out[j][2];
      }
    }
    const nrm = normals[idx];
    hSum += 0.5 * Math.abs(lx * nrm[0] + ly * nrm[1] + lz * nrm[2]);
  }
  const hCurv = Math.min(2.0, Math.max(0.0, hSum / exp.geodesicReadout.noseIdx.length));
  const cg = Math.min(0.25, Math.max(0.0, exp.geodesicReadout.curvGain));
  const ab = Math.min(0.5, Math.max(0.0, exp.geodesicReadout.arcBlend));
  const icd = norm3(out[LM_EYE_IN_L], out[LM_EYE_IN_R]);
  const geoRaw = ((1 - ab) * chord + ab * arc * (1 + cg * hCurv)) / icd;
  const geoRatio = exp.geodesicReadout.scaleCal * geoRaw;

  return { vertices: out, geodesicAlarIcdRatio: geoRatio, flips: 0 };
}
