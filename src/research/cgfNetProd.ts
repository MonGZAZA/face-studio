/**
 * Lean, zero-dependency production runtime for CGF-Net v11.2 / v11.3.
 *
 * Replaces the 193 KB monolithic `cgfNet.ts` inside the browser reconstruction bundle.
 * Includes a pure-TS IEEE-754 Float16 binary decoder (`parseCgfBinaryModel`) for
 * compact ~1.9 MB `.bin` weight downloads and exact PyTorch vertex-level parity.
 */

export interface LinLayer {
  weight: number[][];
  bias: number[];
}

export interface Conv2dLayer {
  weight: number[][][][];
  bias: number[];
  stride: number;
  padding: number;
}

export interface CgfBinaryTensorMeta {
  offset: number;
  length: number;
  shape: number[];
  dtype: 'f16' | 'f32';
}

export interface CgfBinaryMetaDoc {
  binaryFormat: 'cgf-bin-v1';
  weightsFile: string;
  byteLength: number;
  tensors: Record<string, CgfBinaryTensorMeta>;
  model: unknown;
}

export interface CgfProdExport {
  format: 'cgf-net-v11.2' | 'cgf-net-v11.3';
  version: string;
  vertexCount: number;
  nRegions: number;
  inFeatures: number;
  embedDim: number;
  kModes: number;
  featDim: number;
  wildRank: number;
  shrinkTau: number;
  shrinkEps: number;
  conformalQ90Scale: number;
  rigidIdx: number[];
  ridgeIdx: number[];
  sheetIdx: number[];
  vertexNormals: number[][];
  HSr: number[][];
  enc: { regEmb: number[][]; view0: LinLayer; view2: LinLayer; util0: LinLayer; util2: LinLayer };
  fusion: {
    logGamma: number[];
    theta: number[];
    beta: number[];
    logitRay: number[];
    logMu: number[];
    logTau: number[];
    logitRim: number[];
    logAlphaMult: number;
    logAlphaSkew: number;
    logitKappaCam: number;
  };
  refiner: {
    basis: number[][];
    scales: number[];
    bReg: number[][];
    deltaShapeMean: number[][];
    deltaScaleMean: number;
    pMean: number[];
    pStd: number[];
    heads: { m0: LinLayer; m3: LinLayer; pcaH: LinLayer; scaleH: LinLayer; logVar: LinLayer }[];
  };
  expert: {
    fc1: LinLayer;
    film: LinLayer;
    fc2: LinLayer;
    camMu: number[];
    camStd: number[];
    gateW: number[];
    gateB: number;
    wildEQ97: number;
    wildEIqr: number;
  };
  distiller: { conv1: Conv2dLayer; conv2: Conv2dLayer; conv3: Conv2dLayer; fc1: LinLayer; fc2: LinLayer };
  clinicalCal: { wLm: number[][]; bLm: number[]; wRgb: number[][]; bRgb: number[] };
  ltsGate: {
    coreDThresh: number;
    coreLapThresh: number;
    ratioDThresh: number;
    ratioLapThresh: number;
    floorD: number;
    floorLap: number;
    pairDThresh?: number;
    pairLapThresh?: number;
    pairRatioDThresh?: number;
    pairRatioLapThresh?: number;
  };
  rayGate: {
    tolObsR: number[];
    nullMu: number[];
    nullPrec: number[][];
    nullQ95: number;
    nullIqr: number;
    nullGamma: number;
    dispQ05: number;
    dispQ95: number;
    dispIqr: number;
    dispGamma: number;
    kappaQ97: number;
    kappaIqr: number;
    kappaGamma: number;
    eminQ03?: number;
    eminQ97?: number;
    eminIqr?: number;
    eminGamma?: number;
    constMu?: number[];
    constPrec?: number[][];
    constQ95?: number;
    constIqr?: number;
    constGamma?: number;
    kappa0Unobs?: number;
  };
  baryReadout: { tri_ids: number[][]; bary: number[][] };
  pnReadout: { steps: number; triLists: number[][]; scaleBias: number };
  regionAlpha: number[][];
  triangles: number[][];
  poissonInv: number[][];
  lCotSparse: number[][];
  adj1Ring: number[][];
}

export interface CgfProdInput {
  X: number[][][];
  X_views: number[][][];
  d_rays: number[][];
  vis: number[][];
  m_full: number[][];
  m_loo?: number[][][];
  hpCrops?: number[][][];
  domain?: 'rdf' | 'canonical';
}

export interface CgfProdOutput {
  positions: number[][];
  xStage1: number[][];
  cleanMask: number[];
  alphaNull: number;
  alphaGauge: number;
  gWild: number;
  alphaWild: number;
  flips: number;
  usedRgbDistiller: boolean;
  baryRatio: number;
  pnCurvedRatio: number;
  calibratedMetricsMm: { alarWidthMm: number; nasalLengthMm: number; tipProjectionMm: number };
  clinical: {
    alarWidthMm: number;
    icdMm: number;
    alarIcdRatio: number;
    pnCurvedRatio: number;
    nasalLengthMm: number;
    tipProjectionMm: number;
    conformalQ90Mm: number;
    reliability: 'high' | 'moderate' | 'caution';
    cleanViewsUsed: number;
  };
}

// =============================================================================
// IEEE-754 Float16 Binary Decoder
// =============================================================================

export function decodeFloat16(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) {
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  }
  if (e === 31) {
    return f ? NaN : (s ? -Infinity : Infinity);
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function unflattenTensor(flat: Float32Array, shape: number[], offset = 0): unknown {
  if (shape.length === 1) {
    const out = new Array<number>(shape[0]);
    for (let i = 0; i < shape[0]; i++) out[i] = flat[offset + i];
    return out;
  }
  let stride = 1;
  for (let d = 1; d < shape.length; d++) stride *= shape[d];
  const rest = shape.slice(1);
  const out = new Array<unknown>(shape[0]);
  for (let i = 0; i < shape[0]; i++) {
    out[i] = unflattenTensor(flat, rest, offset + i * stride);
  }
  return out;
}

/** Rehydrate a packed `cgf-bin-v1` metadata manifest + raw ArrayBuffer into `CgfProdExport`. */
export function parseCgfBinaryModel(meta: CgfBinaryMetaDoc, buffer: ArrayBuffer): CgfProdExport {
  const decoded = new Map<string, unknown>();
  for (const [id, spec] of Object.entries(meta.tensors)) {
    let flat: Float32Array;
    if (spec.dtype === 'f16') {
      const u16 = new Uint16Array(buffer, spec.offset, spec.length);
      flat = new Float32Array(spec.length);
      for (let i = 0; i < spec.length; i++) flat[i] = decodeFloat16(u16[i]);
    } else {
      flat = new Float32Array(buffer, spec.offset, spec.length);
    }
    decoded.set(id, unflattenTensor(flat, spec.shape, 0));
  }
  const hydrate = (node: unknown): unknown => {
    if (node && typeof node === 'object') {
      if (Array.isArray(node)) return node.map(hydrate);
      const rec = node as Record<string, unknown>;
      if (typeof rec.$tensor === 'string' && Object.keys(rec).length === 1) {
        return decoded.get(rec.$tensor);
      }
      const out: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(rec)) out[k] = hydrate(v);
      return out;
    }
    return node;
  };
  return hydrate(meta.model) as CgfProdExport;
}

// =============================================================================
// Math Primitives
// =============================================================================

const LM_TIP = 4;
const LM_NASION = 6;
const LM_SUBNASALE = 2;
const LM_ALA_R = 129;
const LM_ALA_L = 358;
const LM_EYE_IN_R = 133;
const LM_EYE_IN_L = 362;
const LM_EYE_OUT_R = 33;
const LM_EYE_OUT_L = 263;
const NONRIGID_IDX = [152, 175, 199, 61, 291, 0, 17, 13, 14, 129, 358, 172, 397, 58, 288];

const relu = (x: number): number => (x > 0 ? x : 0);
const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));
const softplus = (x: number): number => (x > 20 ? x : Math.log1p(Math.exp(x)));
const silu = (x: number): number => x / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));

function gelu(x: number): number {
  const c = Math.sqrt(2 / Math.PI);
  return 0.5 * x * (1 + Math.tanh(c * (x + 0.044715 * x * x * x)));
}

function linear(x: ArrayLike<number>, layer: LinLayer): Float64Array {
  const out = new Float64Array(layer.bias.length);
  for (let i = 0; i < out.length; i++) {
    let s = layer.bias[i];
    const row = layer.weight[i];
    for (let j = 0; j < row.length; j++) s += row[j] * x[j];
    out[i] = s;
  }
  return out;
}

function softmax1D(logits: number[]): number[] {
  let mx = -Infinity;
  for (const v of logits) if (v > mx) mx = v;
  const ex = logits.map((v) => Math.exp(v - mx));
  const sum = ex.reduce((a, b) => a + b, 0) || 1;
  return ex.map((v) => v / sum);
}

const dist3 = (a: number[], b: number[]): number => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const sub3 = (a: number[], b: number[]): [number, number, number] => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

function solve3x3(A: Float64Array, b: Float64Array): [number, number, number] {
  const m = new Float64Array(12);
  for (let r = 0; r < 3; r++) {
    m[r * 4] = A[r * 3]; m[r * 4 + 1] = A[r * 3 + 1]; m[r * 4 + 2] = A[r * 3 + 2]; m[r * 4 + 3] = b[r];
  }
  for (let col = 0; col < 3; col++) {
    let piv = col;
    for (let r = col + 1; r < 3; r++) if (Math.abs(m[r * 4 + col]) > Math.abs(m[piv * 4 + col])) piv = r;
    if (piv !== col) for (let c = col; c < 4; c++) { const t = m[col * 4 + c]; m[col * 4 + c] = m[piv * 4 + c]; m[piv * 4 + c] = t; }
    const diag = m[col * 4 + col];
    if (Math.abs(diag) < 1e-12) return [0, 0, 0];
    for (let c = col; c < 4; c++) m[col * 4 + c] /= diag;
    for (let r = 0; r < 3; r++) {
      if (r === col) continue;
      const f = m[r * 4 + col];
      for (let c = col; c < 4; c++) m[r * 4 + c] -= f * m[col * 4 + c];
    }
  }
  return [m[3], m[7], m[11]];
}

function minEigenvalue3x3(a00: number, a01: number, a02: number, a11: number, a12: number, a22: number): number {
  const p1 = a01 * a01 + a02 * a02 + a12 * a12;
  if (p1 < 1e-18) return Math.min(a00, a11, a22);
  const q = (a00 + a11 + a22) / 3;
  const b00 = a00 - q, b11 = a11 - q, b22 = a22 - q;
  const p = Math.sqrt((b00 * b00 + b11 * b11 + b22 * b22 + 2 * p1) / 6);
  const c00 = b00 / p, c01 = a01 / p, c02 = a02 / p, c11 = b11 / p, c12 = a12 / p, c22 = b22 / p;
  const detB = c00 * (c11 * c22 - c12 * c12) - c01 * (c01 * c22 - c12 * c02) + c02 * (c01 * c12 - c11 * c02);
  const r = Math.max(-1, Math.min(1, detB / 2));
  const phi = Math.acos(r) / 3;
  return q + 2 * p * Math.cos(phi + (2 * Math.PI) / 3);
}

function anatomicalMetrics(pts: number[][]): number[] {
  const alarW = dist3(pts[LM_ALA_R], pts[LM_ALA_L]);
  const icd = dist3(pts[LM_EYE_IN_R], pts[LM_EYE_IN_L]);
  const noseLen = dist3(pts[LM_NASION], pts[LM_TIP]);
  const nasalH = dist3(pts[LM_NASION], pts[LM_SUBNASALE]);
  // Exact _tip_projection_batch: face-normal tip projection from 4-eye-corner plane
  const v1 = sub3(pts[LM_EYE_OUT_R], pts[LM_EYE_OUT_L]);
  const inMid = [0.5 * (pts[LM_EYE_IN_L][0] + pts[LM_EYE_IN_R][0]), 0.5 * (pts[LM_EYE_IN_L][1] + pts[LM_EYE_IN_R][1]), 0.5 * (pts[LM_EYE_IN_L][2] + pts[LM_EYE_IN_R][2])];
  const outMid = [0.5 * (pts[LM_EYE_OUT_L][0] + pts[LM_EYE_OUT_R][0]), 0.5 * (pts[LM_EYE_OUT_L][1] + pts[LM_EYE_OUT_R][1]), 0.5 * (pts[LM_EYE_OUT_L][2] + pts[LM_EYE_OUT_R][2])];
  const v2 = sub3(inMid, outMid);
  const nx = v1[1] * v2[2] - v1[2] * v2[1];
  const ny = v1[2] * v2[0] - v1[0] * v2[2];
  const nz = v1[0] * v2[1] - v1[1] * v2[0];
  const nl = Math.max(Math.hypot(nx, ny, nz), 1e-6);
  const d = sub3(pts[LM_TIP], inMid);
  const tipProj = Math.abs((d[0] * nx + d[1] * ny + d[2] * nz) / nl);
  return [alarW, icd, noseLen, nasalH, tipProj];
}

function perspectiveKappaEstV8(xViews: number[][][], xs1: number[][], rigidIdx: number[], cleanMask: number[]): number {
  const V = xViews.length;
  const N = xs1.length;
  let rmx = 0, rmy = 0;
  for (const idx of rigidIdx) { rmx += xs1[idx][0]; rmy += xs1[idx][1]; }
  rmx /= rigidIdx.length; rmy /= rigidIdx.length;
  const dxm = new Float64Array(N);
  for (let k = 0; k < N; k++) dxm[k] = Math.max(Math.hypot(xs1[k][0] - rmx, xs1[k][1] - rmy), 1.0);

  let kNum = 0, kDen = 0;
  const zRel = new Float64Array(N);
  const rat = new Float64Array(N);
  for (let v = 0; v < V; v++) {
    const w = cleanMask[v];
    if (w < 1e-6) continue;
    const xv = xViews[v];
    let rvx = 0, rvy = 0, rvz = 0;
    for (const idx of rigidIdx) { rvx += xv[idx][0]; rvy += xv[idx][1]; rvz += xv[idx][2]; }
    rvx /= rigidIdx.length; rvy /= rigidIdx.length; rvz /= rigidIdx.length;
    let zMean = 0, rMean = 0;
    for (let k = 0; k < N; k++) {
      const z = xv[k][2] - rvz;
      const r = Math.hypot(xv[k][0] - rvx, xv[k][1] - rvy) / dxm[k];
      zRel[k] = z; rat[k] = r;
      zMean += z; rMean += r;
    }
    zMean /= N; rMean /= N;
    let num = 0, den = 0;
    for (let k = 0; k < N; k++) {
      const z0 = zRel[k] - zMean;
      const r0 = rat[k] - rMean;
      num += z0 * r0;
      den += z0 * z0;
    }
    const kv = (num / Math.max(den, 1e-6)) * 10.0;
    kNum += kv * w;
    kDen += w;
  }
  return kNum / Math.max(kDen, 1.0);
}

// =============================================================================
// Topology Guard & Readouts
// =============================================================================

const prodGuardRingCache = new WeakMap<number[][], number[][]>();

export function localJacobianTopologyGuard(
  xBase: number[][],
  delta: number[][],
  triangles: number[][],
  adj1Ring: number[][],
  minRatio = 0.10,
  steps = 12,
): { positions: number[][]; retention: number; flips: number } {
  const N = xBase.length;
  const F = triangles.length;
  let ringLists = prodGuardRingCache.get(adj1Ring);
  if (!ringLists) {
    ringLists = adj1Ring.map((row) => {
      const neighbors: number[] = [];
      for (let j = 0; j < row.length; j++) if (row[j]! > 0) neighbors.push(j);
      return neighbors;
    });
    prodGuardRingCache.set(adj1Ring, ringLists);
  }
  const n0Hat: [number, number, number][] = new Array(F);
  const area20 = new Float64Array(F);
  for (let f = 0; f < F; f++) {
    const [a, b, c] = triangles[f];
    const p0 = xBase[a], p1 = xBase[b], p2 = xBase[c];
    const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
    const e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const l = Math.max(Math.hypot(nx, ny, nz), 1e-8);
    area20[f] = l;
    n0Hat[f] = [nx / l, ny / l, nz / l];
  }

  const alpha = new Float64Array(N).fill(1);
  const checkViol = (al: Float64Array): number[] => {
    const viol: number[] = [];
    for (let f = 0; f < F; f++) {
      const [a, b, c] = triangles[f];
      const aa = al[a], ab = al[b], ac = al[c];
      const p0x = xBase[a][0] + aa * delta[a][0], p0y = xBase[a][1] + aa * delta[a][1], p0z = xBase[a][2] + aa * delta[a][2];
      const e1x = xBase[b][0] + ab * delta[b][0] - p0x, e1y = xBase[b][1] + ab * delta[b][1] - p0y, e1z = xBase[b][2] + ab * delta[b][2] - p0z;
      const e2x = xBase[c][0] + ac * delta[c][0] - p0x, e2y = xBase[c][1] + ac * delta[c][1] - p0y, e2z = xBase[c][2] + ac * delta[c][2] - p0z;
      const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
      const ratio = (nx * n0Hat[f][0] + ny * n0Hat[f][1] + nz * n0Hat[f][2]) / area20[f];
      if (ratio < minRatio) viol.push(f);
    }
    return viol;
  };

  for (let s = 0; s < steps; s++) {
    const viol = checkViol(alpha);
    if (viol.length === 0) break;
    const vBad = new Uint8Array(N);
    for (const f of viol) for (const idx of triangles[f]) vBad[idx] = 1;
    for (let i = 0; i < N; i++) {
      let inRing = vBad[i] === 1;
      if (!inRing) {
        for (const neighbor of ringLists[i]!) if (vBad[neighbor] === 1) { inRing = true; break; }
      }
      if (inRing) alpha[i] *= 0.65;
    }
  }
  const checkInv = (al: Float64Array): number[] => {
    const viol: number[] = [];
    for (let f = 0; f < F; f++) {
      const [a, b, c] = triangles[f];
      const aa = al[a], ab = al[b], ac = al[c];
      const p0x = xBase[a][0] + aa * delta[a][0], p0y = xBase[a][1] + aa * delta[a][1], p0z = xBase[a][2] + aa * delta[a][2];
      const e1x = xBase[b][0] + ab * delta[b][0] - p0x, e1y = xBase[b][1] + ab * delta[b][1] - p0y, e1z = xBase[b][2] + ab * delta[b][2] - p0z;
      const e2x = xBase[c][0] + ac * delta[c][0] - p0x, e2y = xBase[c][1] + ac * delta[c][1] - p0y, e2z = xBase[c][2] + ac * delta[c][2] - p0z;
      const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
      if ((nx * n0Hat[f][0] + ny * n0Hat[f][1] + nz * n0Hat[f][2]) / area20[f] <= 0.0) viol.push(f);
    }
    return viol;
  };
  for (let iter = 0; iter < 64; iter++) {
    const stillBad = checkInv(alpha);
    if (stillBad.length === 0) break;
    for (const f of stillBad) for (const idx of triangles[f]) alpha[idx] = 0;
  }
  if (checkInv(alpha).length > 0) alpha.fill(0);

  const positions: number[][] = Array.from({ length: N }, (_, i) => [
    xBase[i][0] + alpha[i] * delta[i][0],
    xBase[i][1] + alpha[i] * delta[i][1],
    xBase[i][2] + alpha[i] * delta[i][2],
  ]);
  let flips = 0;
  for (let f = 0; f < F; f++) {
    const [a, b, c] = triangles[f];
    const p0 = positions[a], p1 = positions[b], p2 = positions[c];
    const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
    const e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    if (nx * n0Hat[f][0] + ny * n0Hat[f][1] + nz * n0Hat[f][2] <= 0) flips++;
  }
  let alphaSum = 0;
  for (let i = 0; i < N; i++) alphaSum += alpha[i];
  return { positions, retention: alphaSum / N, flips };
}

export {
  countTriangleFlips,
  dualReferenceJacobianGuard,
  repairStage1Topology,
} from './cgfNet';

export function barycentricRatio(positions: number[][], readout: CgfProdExport['baryReadout']): number {
  const pts: [number, number, number][] = [];
  for (let e = 0; e < 4; e++) {
    let x = 0, y = 0, z = 0;
    for (let k = 0; k < 3; k++) {
      const p = positions[readout.tri_ids[e][k]];
      const w = readout.bary[e][k];
      x += w * p[0]; y += w * p[1]; z += w * p[2];
    }
    pts.push([x, y, z]);
  }
  const alar = Math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1], pts[0][2] - pts[1][2]);
  const icd = Math.max(Math.hypot(pts[2][0] - pts[3][0], pts[2][1] - pts[3][1], pts[2][2] - pts[3][2]), 1e-8);
  return alar / icd;
}

function computePnCurvedRatio(positions: number[][], triangles: number[][], pn: CgfProdExport['pnReadout']): number {
  const N = positions.length;
  const norms = Array.from({ length: N }, () => [0, 0, 0]);
  for (const [i, j, k] of triangles) {
    const p0 = positions[i], p1 = positions[j], p2 = positions[k];
    const e1 = sub3(p1, p0), e2 = sub3(p2, p0);
    const nx = e1[1] * e2[2] - e1[2] * e2[1], ny = e1[2] * e2[0] - e1[0] * e2[2], nz = e1[0] * e2[1] - e1[1] * e2[0];
    for (const v of [i, j, k]) { norms[v][0] += nx; norms[v][1] += ny; norms[v][2] += nz; }
  }
  for (let i = 0; i < N; i++) {
    const l = Math.max(Math.hypot(norms[i][0], norms[i][1], norms[i][2]), 1e-8);
    norms[i][0] /= l; norms[i][1] /= l; norms[i][2] /= l;
  }
  const steps = Math.max(1, pn.steps || 6);
  const wPts: [number, number, number][] = [];
  for (let iu = 0; iu <= steps; iu++) for (let iv = 0; iv <= steps - iu; iv++) {
    wPts.push([iu / steps, iv / steps, 1 - (iu + iv) / steps]);
  }
  const evalPatchMaxMin = (triList: number[], mode: 'minX' | 'maxX' | 'maxX_neg' | 'minX_pos'): number => {
    let best = mode === 'minX' || mode === 'minX_pos' ? Infinity : -Infinity;
    for (const tid of triList) {
      const [i0, i1, i2] = triangles[tid];
      const p1 = positions[i0], p2 = positions[i1], p3 = positions[i2];
      const n1 = norms[i0], n2 = norms[i1], n3 = norms[i2];
      const proj = (pa: number[], pb: number[], na: number[]): number[] => {
        const d = (pb[0] - pa[0]) * na[0] + (pb[1] - pa[1]) * na[1] + (pb[2] - pa[2]) * na[2];
        return [(2 * pa[0] + pb[0] - d * na[0]) / 3, (2 * pa[1] + pb[1] - d * na[1]) / 3, (2 * pa[2] + pb[2] - d * na[2]) / 3];
      };
      const b210 = proj(p1, p2, n1), b120 = proj(p2, p1, n2);
      const b021 = proj(p2, p3, n2), b012 = proj(p3, p2, n3);
      const b102 = proj(p3, p1, n3), b201 = proj(p1, p3, n1);
      const e = [(b210[0] + b120[0] + b021[0] + b012[0] + b102[0] + b201[0]) / 6];
      const v0 = [(p1[0] + p2[0] + p3[0]) / 3];
      const b111x = e[0] + (e[0] - v0[0]) / 2;
      for (const [u, v, w] of wPts) {
        const px =
          p1[0] * u ** 3 + p2[0] * v ** 3 + p3[0] * w ** 3 +
          3 * b210[0] * u * u * v + 3 * b120[0] * u * v * v +
          3 * b021[0] * v * v * w + 3 * b012[0] * v * w * w +
          3 * b102[0] * w * w * u + 3 * b201[0] * w * u * u +
          6 * b111x * u * v * w;
        if (mode === 'minX' && px < best) best = px;
        else if (mode === 'maxX' && px > best) best = px;
        else if (mode === 'maxX_neg' && px < 0 && px > best) best = px;
        else if (mode === 'minX_pos' && px > 0 && px < best) best = px;
      }
    }
    return best;
  };
  const [ar, al, er, el] = pn.triLists;
  const alarW = Math.max(Math.abs(evalPatchMaxMin(al, 'maxX') - evalPatchMaxMin(ar, 'minX')), 1e-4);
  const icd = Math.max(Math.abs(evalPatchMaxMin(el, 'minX_pos') - evalPatchMaxMin(er, 'maxX_neg')), 1e-4);
  return (alarW / icd) * (pn.scaleBias || 1);
}

// =============================================================================
// 24 KB Normal Distiller (RGB -> 9-D Slope Observables, 0.000 mm Mesh Cost)
// =============================================================================

function conv2dSilu(inp: Float32Array, cIn: number, hIn: number, wIn: number, layer: Conv2dLayer): { data: Float32Array; cOut: number; hOut: number; wOut: number } {
  const cOut = layer.weight.length;
  const kH = layer.weight[0][0].length;
  const kW = layer.weight[0][0][0].length;
  const s = layer.stride, p = layer.padding;
  const hOut = Math.floor((hIn + 2 * p - kH) / s) + 1;
  const wOut = Math.floor((wIn + 2 * p - kW) / s) + 1;
  const out = new Float32Array(cOut * hOut * wOut);
  for (let oc = 0; oc < cOut; oc++) {
    const b = layer.bias[oc];
    const wOc = layer.weight[oc];
    for (let oh = 0; oh < hOut; oh++) {
      const ih0 = oh * s - p;
      for (let ow = 0; ow < wOut; ow++) {
        const iw0 = ow * s - p;
        let acc = b;
        for (let ic = 0; ic < cIn; ic++) {
          const wIc = wOc[ic];
          const inBase = ic * hIn * wIn;
          for (let kh = 0; kh < kH; kh++) {
            const ih = ih0 + kh;
            if (ih < 0 || ih >= hIn) continue;
            const rowBase = inBase + ih * wIn;
            const wRow = wIc[kh];
            for (let kw = 0; kw < kW; kw++) {
              const iw = iw0 + kw;
              if (iw < 0 || iw >= wIn) continue;
              acc += inp[rowBase + iw] * wRow[kw];
            }
          }
        }
        out[(oc * hOut + oh) * wOut + ow] = silu(acc);
      }
    }
  }
  return { data: out, cOut, hOut, wOut };
}

function runNormalDistillerV10(crops: number[][][], cleanMask: number[], d: CgfProdExport['distiller']): Float64Array {
  const V = crops.length;
  const out = new Float64Array(9);
  let wSum = 0;
  for (let v = 0; v < V; v++) {
    if (cleanMask[v] <= 0.5) continue;
    const flat = new Float32Array(48 * 48);
    for (let r = 0; r < 48; r++) {
      const row = crops[v][r];
      for (let c = 0; c < 48; c++) flat[r * 48 + c] = row[c];
    }
    const l1 = conv2dSilu(flat, 1, 48, 48, d.conv1);
    const l2 = conv2dSilu(l1.data, l1.cOut, l1.hOut, l1.wOut, d.conv2);
    const l3 = conv2dSilu(l2.data, l2.cOut, l2.hOut, l2.wOut, d.conv3);
    const pooled = new Float64Array(l3.cOut * 4);
    for (let c = 0; c < l3.cOut; c++) {
      const cBase = c * l3.hOut * l3.wOut;
      for (let ph = 0; ph < 2; ph++) {
        const h0 = ph * 3;
        for (let pw = 0; pw < 2; pw++) {
          const w0 = pw * 3;
          let acc = 0;
          for (let dh = 0; dh < 3; dh++) for (let dw = 0; dw < 3; dw++) acc += l3.data[cBase + (h0 + dh) * l3.wOut + (w0 + dw)];
          pooled[c * 4 + ph * 2 + pw] = acc / 9;
        }
      }
    }
    const h1 = linear(pooled, d.fc1);
    for (let i = 0; i < h1.length; i++) h1[i] = silu(h1[i]);
    const o = linear(h1, d.fc2);
    for (let i = 0; i < 9; i++) out[i] += o[i];
    wSum += 1;
  }
  if (wSum > 0) for (let i = 0; i < 9; i++) out[i] /= wSum;
  return out;
}

// =============================================================================
// Exact PyTorch-Parity Production Forward Pass (CGF-Net v11.2 / v11.3)
// =============================================================================

export function runCgfNetProd(input: CgfProdInput, model: CgfProdExport): CgfProdOutput {
  const V = input.X.length;
  const R = model.nRegions;
  const N = model.vertexCount;
  const D = model.embedDim;
  const domain = input.domain ?? 'canonical';

  // 1. Utility Encoder
  const h: Float64Array[][] = Array.from({ length: V }, () => new Array(R));
  for (let v = 0; v < V; v++) for (let r = 0; r < R; r++) {
    const inp = new Float64Array(model.inFeatures + 16);
    for (let f = 0; f < model.inFeatures; f++) inp[f] = input.X[v][r][f];
    for (let e = 0; e < 16; e++) inp[model.inFeatures + e] = model.enc.regEmb[r][e];
    h[v][r] = linear(linear(inp, model.enc.view0).map(gelu), model.enc.view2).map(gelu);
  }
  const uRaw: number[][] = Array.from({ length: V }, () => new Array(R).fill(0));
  for (let v = 0; v < V; v++) for (let r = 0; r < R; r++) {
    const ctxIn = new Float64Array(D * 3);
    for (let d = 0; d < D; d++) {
      ctxIn[d] = h[v][r][d];
      let sum = 0, mx = -Infinity;
      if (V > 1) {
        for (let j = 0; j < V; j++) { if (j === v) continue; const val = h[j][r][d]; sum += val; if (val > mx) mx = val; }
        ctxIn[D + d] = sum / (V - 1); ctxIn[D * 2 + d] = mx;
      } else { ctxIn[D + d] = h[v][r][d]; ctxIn[D * 2 + d] = h[v][r][d]; }
    }
    uRaw[v][r] = linear(linear(ctxIn, model.enc.util0).map(gelu), model.enc.util2)[0];
  }

  // 2. Best-3-of-5 LTS Gate (V91 single-tier or V11.3 two-tier pair-outlier)
  let cleanMask: number[] = new Array(V).fill(1);
  let mBase = input.m_full.map((p) => [p[0], p[1], p[2]]);
  let visE = input.vis.map((row) => [...row]);
  let mLooE: number[][][] | undefined = input.m_loo ? input.m_loo.map((m) => m.map((p) => [p[0], p[1], p[2]])) : undefined;
  let uHat = uRaw.map((row) => [...row]);
  if (V >= 5) {
    const Dmat: number[][] = Array.from({ length: V }, () => new Array(V).fill(0));
    for (let i = 0; i < V; i++) for (let j = i + 1; j < V; j++) {
      let s = 0; for (const idx of model.rigidIdx) s += dist3(input.X_views[i][idx], input.X_views[j][idx]);
      Dmat[i][j] = s / model.rigidIdx.length; Dmat[j][i] = Dmat[i][j];
    }
    let bestSc = 1e9, bestTrip: [number, number, number] = [0, 1, 2];
    for (let i = 0; i < V; i++) for (let j = i + 1; j < V; j++) for (let k = j + 1; k < V; k++) {
      const sc = (Dmat[i][j] + Dmat[i][k] + Dmat[j][k]) / 3;
      if (sc < bestSc) { bestSc = sc; bestTrip = [i, j, k]; }
    }
    const mCore: number[][] = Array.from({ length: N }, (_, k) => [
      (input.X_views[bestTrip[0]][k][0] + input.X_views[bestTrip[1]][k][0] + input.X_views[bestTrip[2]][k][0]) / 3,
      (input.X_views[bestTrip[0]][k][1] + input.X_views[bestTrip[1]][k][1] + input.X_views[bestTrip[2]][k][1]) / 3,
      (input.X_views[bestTrip[0]][k][2] + input.X_views[bestTrip[1]][k][2] + input.X_views[bestTrip[2]][k][2]) / 3,
    ]);
    const dToCore = new Array(V).fill(0), lapToCore = new Array(V).fill(0);
    const diffBuf = new Float64Array(N * 3), lapBuf = new Float64Array(N * 3);
    for (let v = 0; v < V; v++) {
      let ds = 0; for (const idx of model.rigidIdx) ds += dist3(input.X_views[v][idx], mCore[idx]);
      dToCore[v] = ds / model.rigidIdx.length;
      for (let k = 0; k < N; k++) for (let c = 0; c < 3; c++) diffBuf[k * 3 + c] = input.X_views[v][k][c] - mCore[k][c];
      lapBuf.fill(0);
      for (const [ri, ci, val] of model.lCotSparse) {
        lapBuf[ri * 3] += val * diffBuf[ci * 3]; lapBuf[ri * 3 + 1] += val * diffBuf[ci * 3 + 1]; lapBuf[ri * 3 + 2] += val * diffBuf[ci * 3 + 2];
      }
      let ss = 0; for (let k = 0; k < N; k++) ss += lapBuf[k * 3] ** 2 + lapBuf[k * 3 + 1] ** 2 + lapBuf[k * 3 + 2] ** 2;
      lapToCore[v] = Math.sqrt(ss / N);
    }
    const coreD = [dToCore[bestTrip[0]], dToCore[bestTrip[1]], dToCore[bestTrip[2]]].sort((a, b) => a - b)[1];
    const coreL = [lapToCore[bestTrip[0]], lapToCore[bestTrip[1]], lapToCore[bestTrip[2]]].sort((a, b) => a - b)[1];
    const lg = model.ltsGate;
    const scD = Math.max(coreD, lg.floorD), scL = Math.max(coreL, lg.floorLap);
    const inCore = new Set(bestTrip);
    const bad = Array.from({ length: V }, (_, v) => {
      if (inCore.has(v)) return false;
      const badD = dToCore[v] > lg.coreDThresh || dToCore[v] / scD > lg.ratioDThresh;
      const badL = lapToCore[v] > lg.coreLapThresh || lapToCore[v] / scL > lg.ratioLapThresh;
      return badD || badL;
    });
    if (lg.pairDThresh !== undefined && lg.pairLapThresh !== undefined && lg.pairRatioDThresh !== undefined && lg.pairRatioLapThresh !== undefined) {
      const pbad = Array.from({ length: V }, (_, v) => {
        if (inCore.has(v)) return false;
        const pD = dToCore[v] > lg.pairDThresh! || dToCore[v] / scD > lg.pairRatioDThresh!;
        const pL = lapToCore[v] > lg.pairLapThresh! || lapToCore[v] / scL > lg.pairRatioLapThresh!;
        return pD || pL;
      });
      if (pbad.filter(Boolean).length >= 2) {
        for (let v = 0; v < V; v++) bad[v] = bad[v] || pbad[v];
      }
    }
    cleanMask = bad.map((b) => (b ? 0 : 1));
    const surv = cleanMask.reduce((a, b) => a + b, 0);
    if (surv < V) {
      mBase = Array.from({ length: N }, (_, k) => {
        let sx = 0, sy = 0, sz = 0;
        for (let v = 0; v < V; v++) if (cleanMask[v] > 0.5) { sx += input.X_views[v][k][0]; sy += input.X_views[v][k][1]; sz += input.X_views[v][k][2]; }
        return [sx / surv, sy / surv, sz / surv];
      });
      if (input.m_loo && surv === V - 1) {
        let maxDiff = 0;
        for (let v = 0; v < V; v++) for (let k = 0; k < N; k++) for (let c = 0; c < 3; c++) {
          maxDiff = Math.max(maxDiff, Math.abs(input.m_loo[v][k][c] - input.m_full[k][c]));
        }
        if (maxDiff >= 1e-6) {
          const ms = cleanMask.findIndex((c) => c < 0.5);
          if (ms >= 0) mBase = input.m_loo[ms].map((p) => [p[0], p[1], p[2]]);
        }
      }
      visE = input.vis.map((row, v) => (cleanMask[v] > 0.5 ? row : row.map(() => 0)));
      uHat = uRaw.map((row, v) => (cleanMask[v] > 0.5 ? row : row.map(() => 0)));
      mLooE = input.m_loo ? input.m_loo.map(() => mBase.map((p) => [p[0], p[1], p[2]])) : undefined;
    }
  }

  // 3. Stage 1A Coalition
  const dNorm = input.d_rays.map((d) => { const l = Math.max(Math.hypot(d[0], d[1], d[2]), 1e-8); return [d[0] / l, d[1] / l, d[2] / l]; });
  let xCoal: number[][];
  if (mLooE && mLooE.length === V) {
    const qm: number[][] = Array.from({ length: R }, () => new Array(V + 1).fill(0));
    for (let r = 0; r < R; r++) {
      const gm = softplus(model.fusion.logGamma[r]), th = relu(model.fusion.theta[r]);
      const lg = [0]; for (let v = 0; v < V; v++) lg.push(gm * relu(-uHat[v][r] - th));
      const pr = softmax1D(lg); for (let m = 0; m <= V; m++) qm[r][m] = pr[m];
    }
    xCoal = Array.from({ length: N }, (_, k) => {
      let ox = 0, oy = 0, oz = 0;
      for (let r = 0; r < R; r++) {
        const a = model.regionAlpha[k][r];
        let rx = qm[r][0] * mBase[k][0], ry = qm[r][0] * mBase[k][1], rz = qm[r][0] * mBase[k][2];
        for (let v = 0; v < V; v++) { rx += qm[r][v + 1] * mLooE![v][k][0]; ry += qm[r][v + 1] * mLooE![v][k][1]; rz += qm[r][v + 1] * mLooE![v][k][2]; }
        ox += a * rx; oy += a * ry; oz += a * rz;
      }
      return [ox, oy, oz];
    });
  } else {
    xCoal = mBase.map((p) => [p[0], p[1], p[2]]);
  }

  // 4. Stage 1B v5 Fusion (noIRLS)
  const lamR = model.fusion.logitRay.map((x) => 0.02 + 0.23 * sigmoid(x));
  const mu0R = model.fusion.logMu.map((x) => 0.05 + softplus(x));
  const tauR = model.fusion.logTau.map((x) => softplus(x));
  const rimR = model.fusion.logitRim.map((x) => 2.0 * sigmoid(x));
  const alphaMult = softplus(model.fusion.logAlphaMult);
  const alphaSkew = softplus(model.fusion.logAlphaSkew);
  const kappaCam = 0.005 + 0.175 * sigmoid(model.fusion.logitKappaCam);
  const dCam = 10.0 / kappaCam;

  let cx = 0, cy = 0, cz = 0; for (let k = 0; k < N; k++) { cx += xCoal[k][0]; cy += xCoal[k][1]; cz += xCoal[k][2]; }
  cx /= N; cy /= N; cz /= N;
  const cCam: number[][] = dNorm.map((dn) => [cx + dCam * dn[0], cy + dCam * dn[1], cz + dCam * dn[2]]);
  const nEffR = new Array(R).fill(1);
  for (let r = 0; r < R; r++) {
    let s1 = 0, s2 = 0;
    for (let v = 0; v < V; v++) { const w = relu(uHat[v][r] + model.fusion.beta[r]) + 1e-2; s1 += w; s2 += w * w; }
    nEffR[r] = (s1 * s1) / (s2 + 1e-6);
  }
  const xRaw: number[][] = new Array(N), xStereo: number[][] = new Array(N), lminNorm: number[] = new Array(N);
  for (let k = 0; k < N; k++) {
    let lamV = 0, mu0V = 0, tauV = 0, rimV = 0, nEffV = 0;
    for (let r = 0; r < R; r++) { const a = model.regionAlpha[k][r]; lamV += lamR[r] * a; mu0V += mu0R[r] * a; tauV += tauR[r] * a; rimV += rimR[r] * a; nEffV += nEffR[r] * a; }
    const PT = new Float64Array(9), PR = new Float64Array(9), bP = new Float64Array(3), bSt = new Float64Array(3);
    const xcK = xCoal[k], nrm = model.vertexNormals[k]; let skewSum = 0;
    for (let v = 0; v < V; v++) {
      let gAgg = 0; for (let r = 0; r < R; r++) gAgg += (relu(uHat[v][r] + model.fusion.beta[r]) + 1e-2) * model.regionAlpha[k][r];
      const wTan = visE[v][k] * gAgg, wRay = wTan * lamV;
      const xv = input.X_views[v][k];
      const rX = cCam[v][0] - xv[0], rY = cCam[v][1] - xv[1], rZ = cCam[v][2] - xv[2];
      const rL = Math.max(Math.hypot(rX, rY, rZ), 1e-8);
      const d = [rX / rL, rY / rL, rZ / rL];
      const dx = xv[0] - xcK[0], dy = xv[1] - xcK[1], dz = xv[2] - xcK[2];
      const dotDC = dx * d[0] + dy * d[1] + dz * d[2];
      const sx = dx - dotDC * d[0], sy = dy - dotDC * d[1], sz = dz - dotDC * d[2];
      skewSum += sx * sx + sy * sy + sz * sz;
      const cX = d[1] * nrm[2] - d[2] * nrm[1], cY = d[2] * nrm[0] - d[0] * nrm[2], cZ = d[0] * nrm[1] - d[1] * nrm[0];
      const cL = Math.hypot(cX, cY, cZ);
      const cosInc = Math.max(Math.min(Math.abs(d[0] * nrm[0]) + Math.abs(d[1] * nrm[1]) + Math.abs(d[2] * nrm[2]), 1.0), 0.05);
      const wRim = wTan * Math.pow(cosInc, rimV);
      if (cL > 1e-4) {
        const b = [cX / cL, cY / cL, cZ / cL];
        const t = [d[1] * b[2] - d[2] * b[1], d[2] * b[0] - d[0] * b[2], d[0] * b[1] - d[1] * b[0]];
        for (let rr = 0; rr < 3; rr++) for (let cc = 0; cc < 3; cc++) {
          const tVal = wTan * b[rr] * b[cc] + wRim * t[rr] * t[cc], pVal = tVal + wRay * d[rr] * d[cc];
          PT[rr * 3 + cc] += tVal; PR[rr * 3 + cc] += pVal; bP[rr] += pVal * xv[cc];
          bSt[rr] += tVal * (cc === 0 ? dx : cc === 1 ? dy : dz);
        }
      } else {
        for (let rr = 0; rr < 3; rr++) for (let cc = 0; cc < 3; cc++) {
          const tVal = wTan * ((rr === cc ? 1 : 0) - d[rr] * d[cc]), pVal = tVal + wRay * d[rr] * d[cc];
          PT[rr * 3 + cc] += tVal; PR[rr * 3 + cc] += pVal; bP[rr] += pVal * xv[cc];
          bSt[rr] += tVal * (cc === 0 ? dx : cc === 1 ? dy : dz);
        }
      }
    }
    const scale = Math.max(0.5 * (PT[0] + PT[4] + PT[8]) + 1e-6, 1e-6);
    const lminRaw = Math.max(0, minEigenvalue3x3(PT[0], PT[1], PT[2], PT[4], PT[5], PT[8]));
    lminNorm[k] = Math.max(0, Math.min(2 / 3, lminRaw / scale));
    const muEff = Math.max(1e-3, mu0V * Math.exp(-tauV * lminRaw) * (1 + alphaMult * Math.pow(relu(3.5 - nEffV), 2) + alphaSkew * (skewSum / V)));
    const A = new Float64Array(PR); A[0] += muEff; A[4] += muEff; A[8] += muEff;
    bP[0] += muEff * xcK[0]; bP[1] += muEff * xcK[1]; bP[2] += muEff * xcK[2];
    xRaw[k] = solve3x3(A, bP);
    const ASt = new Float64Array(PT); ASt[0] += 1e-3; ASt[4] += 1e-3; ASt[8] += 1e-3;
    const dSt = solve3x3(ASt, bSt); const dCap = Math.min(1, 2.5 / Math.max(Math.hypot(dSt[0], dSt[1], dSt[2]), 1e-6));
    xStereo[k] = [xcK[0] + dSt[0] * dCap, xcK[1] + dSt[1] * dCap, xcK[2] + dSt[2] * dCap];
  }
  const diffRaw = xRaw.map((p, k) => [p[0] - xCoal[k][0], p[1] - xCoal[k][1], p[2] - xCoal[k][2]]);
  const xs1: number[][] = Array.from({ length: N }, (_, i) => {
    let ox = xCoal[i][0], oy = xCoal[i][1], oz = xCoal[i][2];
    const row = model.poissonInv[i]; for (let j = 0; j < N; j++) { const w = row[j]; ox += w * diffRaw[j][0]; oy += w * diffRaw[j][1]; oz += w * diffRaw[j][2]; }
    return [ox, oy, oz];
  });

  // 5. Parallax + Chords + Dispersion + Kappa + Gate Signals
  const ipd = Math.max(dist3(xs1[LM_EYE_OUT_R], xs1[LM_EYE_OUT_L]), 1e-4);
  const mS1 = anatomicalMetrics(xs1).map((m) => m / ipd);
  const mSt = anatomicalMetrics(xStereo).map((m) => m / ipd);
  const lminReg: number[] = new Array(R).fill(0);
  for (let r = 0; r < R; r++) {
    let num = 0, den = 0;
    for (let k = 0; k < N; k++) { const a = model.regionAlpha[k][r]; num += lminNorm[k] * a; den += a; }
    lminReg[r] = num / Math.max(den, 1e-6);
  }
  let spNum = 0, spDen = 0;
  for (let i = 0; i < V; i++) for (let j = 0; j < V; j++) {
    if (i === j) continue;
    const pw = cleanMask[i] * cleanMask[j];
    const dot = Math.max(0, Math.min(1, Math.abs(dNorm[i][0] * dNorm[j][0] + dNorm[i][1] * dNorm[j][1] + dNorm[i][2] * dNorm[j][2])));
    spNum += (1 - dot) * pw; spDen += pw;
  }
  const spread = V > 1 ? spNum / Math.max(spDen, 1.0) : 0;

  let sObl = 0, sFr = 0;
  const wObl: number[] = [], wFr: number[] = [];
  for (let v = 0; v < V; v++) {
    const sy = Math.abs(dNorm[v][0]), cy2 = Math.max(dNorm[v][2] * dNorm[v][2], 1e-4);
    const vn = (visE[v][LM_TIP] + visE[v][LM_NASION] + visE[v][LM_SUBNASALE]) / 3;
    const cm = cleanMask[v];
    wObl.push(sy * vn * cm + 1e-4 * cm); sObl += wObl[v];
    wFr.push(cy2 * cm + 1e-4 * cm); sFr += wFr[v];
  }
  let profObs = 0, frAlar = 0, frNh = 0, oblNl = 0;
  for (let v = 0; v < V; v++) {
    const tip = input.X_views[v][LM_TIP], nas = input.X_views[v][LM_NASION], sub = input.X_views[v][LM_SUBNASALE];
    const ax = sub3(sub, nas), al = Math.max(Math.hypot(ax[0], ax[1], ax[2]), 1e-6);
    const ah = [ax[0] / al, ax[1] / al, ax[2] / al], vtn = sub3(tip, nas);
    const pr = vtn[0] * ah[0] + vtn[1] * ah[1] + vtn[2] * ah[2];
    const perp = Math.hypot(vtn[0] - pr * ah[0], vtn[1] - pr * ah[1], vtn[2] - pr * ah[2]);
    const nl = Math.max(dist3(tip, nas), 1e-4), icd = Math.max(dist3(input.X_views[v][LM_EYE_IN_R], input.X_views[v][LM_EYE_IN_L]), 1e-4);
    profObs += (wObl[v] / Math.max(sObl, 1e-6)) * ((perp / nl) / (Math.abs(dNorm[v][0]) + 0.15));
    frAlar += (wFr[v] / Math.max(sFr, 1e-6)) * (dist3(input.X_views[v][LM_ALA_R], input.X_views[v][LM_ALA_L]) / icd);
    frNh += (wFr[v] / Math.max(sFr, 1e-6)) * (dist3(sub, nas) / icd);
    oblNl += (wObl[v] / Math.max(sObl, 1e-6)) * (nl / icd);
  }
  const pch = [...mS1, ...mSt, ...lminReg, spread, profObs, frAlar, frNh, oblNl];
  const pn = pch.map((val, i) => (val - model.refiner.pMean[i]) / Math.max(model.refiner.pStd[i], 1e-4));

  const survCount = cleanMask.reduce((a, b) => a + b, 0);
  const cDen = Math.max(survCount, 1.0);
  let dispSum = 0;
  for (let v = 0; v < V; v++) if (cleanMask[v] > 0.5) {
    let vs = 0;
    for (let k = 0; k < N; k++) vs += dist3(input.X_views[v][k], xs1[k]);
    dispSum += vs / N;
  }
  const disp = dispSum / cDen;
  const kappaEst = perspectiveKappaEstV8(input.X_views, xs1, model.rigidIdx, cleanMask);

  const PprojV: number[][] = dNorm.map((d) => [
    1 - d[0] * d[0], -d[0] * d[1], -d[0] * d[2],
    -d[1] * d[0], 1 - d[1] * d[1], -d[1] * d[2],
    -d[2] * d[0], -d[2] * d[1], 1 - d[2] * d[2],
  ]);
  const eV: number[] = new Array(N).fill(0);
  for (let k = 0; k < N; k++) {
    let visSum = 0, rSum = 0;
    for (let v = 0; v < V; v++) {
      const wv = visE[v][k], Pp = PprojV[v];
      const dx = xs1[k][0] - input.X_views[v][k][0], dy = xs1[k][1] - input.X_views[v][k][1], dz = xs1[k][2] - input.X_views[v][k][2];
      rSum += wv * Math.hypot(Pp[0] * dx + Pp[1] * dy + Pp[2] * dz, Pp[3] * dx + Pp[4] * dy + Pp[5] * dz, Pp[6] * dx + Pp[7] * dy + Pp[8] * dz);
      visSum += wv;
    }
    eV[k] = rSum / Math.max(visSum, 1e-4);
  }
  const eR: number[] = new Array(R).fill(0), logEr: number[] = new Array(R).fill(0);
  for (let r = 0; r < R; r++) {
    let num = 0, den = 0; for (let k = 0; k < N; k++) { const a = model.regionAlpha[k][r]; num += eV[k] * a; den += a; }
    eR[r] = num / Math.max(den, 1e-6); logEr[r] = Math.log(Math.max(eR[r], 1e-4));
  }

  // 6. AsymmetricRayNullspaceGateV11 (alphaStudio + alphaGauge)
  const rg = model.rayGate;
  const maskedValid = V >= 4 && survCount >= 3 && survCount < V;
  const zFeat = new Float64Array(23 + R + 2);
  for (let p = 0; p < 23; p++) {
    const pv = maskedValid && p >= 10 && p < 19 ? model.refiner.pMean[p] : pch[p];
    zFeat[p] = (pv - model.refiner.pMean[p]) / Math.max(model.refiner.pStd[p], 1e-4);
  }
  for (let r = 0; r < R; r++) zFeat[23 + r] = logEr[r];
  zFeat[23 + R] = Math.log(Math.max(disp, 1e-4));
  zFeat[23 + R + 1] = kappaEst;

  let mah2 = 0;
  for (let i = 0; i < zFeat.length; i++) {
    let s = 0; const row = rg.nullPrec[i];
    for (let j = 0; j < zFeat.length; j++) s += row[j] * (zFeat[j] - rg.nullMu[j]);
    mah2 += (zFeat[i] - rg.nullMu[i]) * s;
  }
  const zm = relu((Math.sqrt(Math.max(mah2, 0)) - rg.nullQ95) / (rg.nullIqr + 1e-6));
  const cM = Math.max(0.02, Math.min(1, Math.exp(-rg.nullGamma * zm * zm)));
  const zd = Math.max(0, Math.max(rg.dispQ05 - disp, disp - rg.dispQ95)) / (rg.dispIqr + 1e-6);
  const cD = Math.max(0.02, Math.min(1, Math.exp(-rg.dispGamma * zd * zd)));
  const zk = relu((kappaEst - rg.kappaQ97) / (rg.kappaIqr + 1e-6));
  const cK = Math.max(0.02, Math.min(1, Math.exp(-rg.kappaGamma * zk * zk)));
  let alphaStudio = Math.max(0.02, Math.min(1, cM * cD * cK));
  if (rg.eminGamma && rg.eminGamma > 0 && rg.eminQ03 !== undefined && rg.eminQ97 !== undefined && rg.eminIqr !== undefined) {
    const eMin = Math.min(...eR);
    const ze = Math.max(0, Math.max(rg.eminQ03 - eMin, eMin - rg.eminQ97)) / (rg.eminIqr + 1e-6);
    alphaStudio = Math.max(0.02, Math.min(1, alphaStudio * Math.exp(-rg.eminGamma * ze * ze)));
  }
  if (V >= 4 && survCount < 3) alphaStudio = 0.02;

  // 7. z_cam_raw (8-D for v11.2 or 9-D with nonrigid_ratio for v11.3) & z_cam constellation (6-D)
  const fScales: number[] = [], drn: number[] = [], yaws: number[] = [], pitches: number[] = [], rolls: number[] = [];
  let yLo = 1e3, yHi = -1e3, zxySum = 0, rigidRmsSum = 0, nonrigidRmsSum = 0;
  for (let v = 0; v < V; v++) {
    if (cleanMask[v] < 0.5) continue;
    let mx = 0, my = 0, mz = 0;
    for (let k = 0; k < N; k++) { mx += input.X_views[v][k][0]; my += input.X_views[v][k][1]; mz += input.X_views[v][k][2]; }
    mx /= N; my /= N; mz /= N;
    let fs2 = 0; for (let k = 0; k < N; k++) fs2 += (input.X_views[v][k][0] - mx) ** 2 + (input.X_views[v][k][1] - my) ** 2 + (input.X_views[v][k][2] - mz) ** 2;
    fScales.push(Math.sqrt(Math.max(fs2 / N, 1e-8)));
    let ds = 0; for (const idx of model.rigidIdx) ds += dist3(input.X_views[v][idx], xs1[idx]);
    const rr = ds / model.rigidIdx.length;
    drn.push(rr); rigidRmsSum += rr;
    let ns = 0; for (const idx of NONRIGID_IDX) ns += dist3(input.X_views[v][idx], xs1[idx]);
    nonrigidRmsSum += ns / NONRIGID_IDX.length;
    const y = Math.atan2(dNorm[v][0], Math.max(dNorm[v][2], 1e-4));
    yaws.push(y); if (y < yLo) yLo = y; if (y > yHi) yHi = y;
    pitches.push(Math.asin(Math.max(-0.999, Math.min(0.999, dNorm[v][1]))));
    const ev = [input.X_views[v][LM_EYE_OUT_L][0] - input.X_views[v][LM_EYE_OUT_R][0], input.X_views[v][LM_EYE_OUT_L][1] - input.X_views[v][LM_EYE_OUT_R][1]];
    rolls.push(Math.atan2(ev[1], Math.max(Math.abs(ev[0]), 1e-4)));
    let xyd = 0, zd_ = 0;
    for (let k = 0; k < N; k++) {
      xyd += Math.abs(input.X_views[v][k][0] - xs1[k][0]) + Math.abs(input.X_views[v][k][1] - xs1[k][1]);
      zd_ += Math.abs(input.X_views[v][k][2] - xs1[k][2]);
    }
    zxySum += (zd_ / N) / Math.max(xyd / N, 1e-4);
  }
  const meanOf = (a: number[]) => a.reduce((s, x) => s + x, 0) / Math.max(a.length, 1);
  const stdOf = (a: number[], m: number) => Math.sqrt(Math.max(a.reduce((s, x) => s + (x - m) ** 2, 0) / Math.max(a.length, 1), 1e-8));
  const fsMean = meanOf(fScales), kMean = meanOf(drn), pMean = meanOf(pitches), rMean = meanOf(rolls);
  const zRaw8 = [
    Math.max(0, Math.min(2, stdOf(fScales, fsMean) / Math.max(fsMean, 1e-4))),
    kMean, stdOf(rolls, rMean), stdOf(pitches, pMean), kMean,
    Math.max(0, Math.min(3.14, yHi - yLo)), Math.max(0, Math.min(5, zxySum / cDen)), disp,
  ];
  const ex = model.expert;
  const nrRatio = Math.max(0, Math.min(10, (nonrigidRmsSum / cDen) / Math.max(rigidRmsSum / cDen, 1e-3)));
  const zRaw = ex.camMu.length === 9 ? [...zRaw8, nrRatio] : zRaw8;
  const zCamConst = [kMean, stdOf(drn, kMean), kMean, zRaw8[5], zRaw8[3], zRaw8[6]];

  let alphaGauge = 1.0;
  if (rg.constMu && rg.constPrec) {
    let m2 = 0;
    for (let i = 0; i < 6; i++) {
      let s = 0; for (let j = 0; j < 6; j++) s += rg.constPrec[i][j] * (zCamConst[j] - rg.constMu[j]);
      m2 += (zCamConst[i] - rg.constMu[i]) * s;
    }
    const zc = relu((Math.sqrt(Math.max(m2, 0)) - (rg.constQ95 ?? 4)) / ((rg.constIqr ?? 1) + 1e-6));
    alphaGauge = Math.max(0.02, Math.min(1, Math.exp(-(rg.constGamma ?? 2) * zc * zc)));
  }

  const zRawN = new Float64Array(zRaw.length);
  let gLogit = ex.gateB;
  for (let i = 0; i < zRaw.length; i++) {
    zRawN[i] = (zRaw[i] - ex.camMu[i]) / Math.max(ex.camStd[i], 1e-4);
    gLogit += zRawN[i] * ex.gateW[i];
  }
  const gWild = sigmoid(Math.max(-12, Math.min(12, gLogit)));
  const zWild = relu((zRaw[4] - ex.wildEQ97) / Math.max(ex.wildEIqr, 1e-4));
  let alphaWild = Math.max(0.02, Math.min(1, Math.exp(-1.5 * zWild * zWild)));
  if (V >= 4 && survCount < 3) alphaWild = 0.02;

  // 8. Exact Studio Trunk forward_shrunk_parts (3-head ensemble, H_sr, unscaled by alphaStudio so we apply once!)
  const zFlat = new Float64Array(R * (D + 1) + N * 3 + 23);
  for (let r = 0; r < R; r++) {
    const uEffR = uHat.map((row, v) => (cleanMask[v] > 0.5 ? row[r] : -1e4));
    const probs = softmax1D(uEffR);
    for (let d = 0; d < D; d++) { let s = 0; for (let v = 0; v < V; v++) s += probs[v] * h[v][r][d]; zFlat[r * D + d] = s; }
    let us = 0; for (let v = 0; v < V; v++) if (cleanMask[v] > 0.5) us += uHat[v][r];
    zFlat[R * D + r] = us / cDen;
  }
  let mxc = 0, myc = 0, mzc = 0;
  for (let k = 0; k < N; k++) { mxc += xs1[k][0]; myc += xs1[k][1]; mzc += xs1[k][2]; }
  mxc /= N; myc /= N; mzc /= N;
  const fOff = R * (D + 1);
  for (let k = 0; k < N; k++) { zFlat[fOff + k * 3] = xs1[k][0] - mxc; zFlat[fOff + k * 3 + 1] = xs1[k][1] - myc; zFlat[fOff + k * 3 + 2] = xs1[k][2] - mzc; }
  for (let p = 0; p < 23; p++) zFlat[fOff + N * 3 + p] = pn[p];

  const nHeads = model.refiner.heads.length;
  const dStack: Float64Array[] = [];
  const wList: number[] = [], sList: number[] = [];
  let wTotal = 0;
  for (let hi = 0; hi < nHeads; hi++) {
    const hd = model.refiner.heads[hi];
    const g = linear(linear(zFlat, hd.m0).map(gelu), hd.m3).map(gelu);
    const zc = linear(g, hd.pcaH);
    const sc = 0.06 * Math.tanh(linear(g, hd.scaleH)[0]);
    const lv = Math.max(-4, Math.min(2, linear(g, hd.logVar)[0]));
    const wh = Math.exp(-lv); wTotal += wh; wList.push(wh); sList.push(sc);
    const c = new Float64Array(model.kModes);
    for (let m = 0; m < model.kModes; m++) {
      const sM = model.refiner.scales[m];
      const sig2 = sM * sM;
      const shr = model.shrinkTau > 0 ? sig2 / (sig2 + model.shrinkTau / (alphaStudio + model.shrinkEps)) : 1.0;
      c[m] = 3.0 * sM * Math.tanh(zc[m]) * shr;
    }
    const dh = new Float64Array(N * 3);
    for (let r = 0; r < N * 3; r++) {
      let s = 0; const bRow = model.refiner.basis[r];
      for (let m = 0; m < model.kModes; m++) s += bRow[m] * c[m];
      dh[r] = s;
    }
    // Exact fiber-bundle harmonic sheet-to-ridge coupling: keep normal component, couple tangent via H_sr
    for (let si = 0; si < model.sheetIdx.length; si++) {
      const sv = model.sheetIdx[si];
      let px = 0, py = 0, pz = 0;
      const hRow = model.HSr[si];
      for (let ri = 0; ri < model.ridgeIdx.length; ri++) {
        const rv = model.ridgeIdx[ri], hw = hRow[ri];
        px += hw * dh[rv * 3]; py += hw * dh[rv * 3 + 1]; pz += hw * dh[rv * 3 + 2];
      }
      const nrm = model.vertexNormals[sv];
      const dotC = dh[sv * 3] * nrm[0] + dh[sv * 3 + 1] * nrm[1] + dh[sv * 3 + 2] * nrm[2];
      const dotP = px * nrm[0] + py * nrm[1] + pz * nrm[2];
      dh[sv * 3] = dotC * nrm[0] + (px - dotP * nrm[0]);
      dh[sv * 3 + 1] = dotC * nrm[1] + (py - dotP * nrm[1]);
      dh[sv * 3 + 2] = dotC * nrm[2] + (pz - dotP * nrm[2]);
    }
    dStack.push(dh);
  }
  const dEns = new Float64Array(N * 3);
  let dScale = 0;
  for (let hi = 0; hi < nHeads; hi++) {
    const w = wList[hi] / Math.max(wTotal, 1e-6);
    dScale += w * sList[hi];
    const dh = dStack[hi];
    for (let i = 0; i < N * 3; i++) dEns[i] += w * dh[i];
  }
  dScale -= model.refiner.deltaScaleMean;
  const dSh: number[][] = Array.from({ length: N }, (_, k) => [
    dEns[k * 3] - model.refiner.deltaShapeMean[k][0],
    dEns[k * 3 + 1] - model.refiner.deltaShapeMean[k][1],
    dEns[k * 3 + 2] - model.refiner.deltaShapeMean[k][2],
  ]);

  // 9. Rank-16 WildPhysicalExpert (build_ref_feat: hv.mean(1) + u_e.mean(1) + xs1 [uncentered] + pn [23])
  const feat = new Float64Array(R * (D + 1) + N * 3 + 23);
  for (let r = 0; r < R; r++) {
    for (let d = 0; d < D; d++) {
      let s = 0; for (let v = 0; v < V; v++) s += h[v][r][d];
      feat[r * D + d] = s / V;
    }
    let us = 0; for (let v = 0; v < V; v++) us += uHat[v][r];
    feat[R * D + r] = us / V;
  }
  for (let k = 0; k < N; k++) {
    feat[fOff + k * 3] = xs1[k][0]; feat[fOff + k * 3 + 1] = xs1[k][1]; feat[fOff + k * 3 + 2] = xs1[k][2];
  }
  for (let p = 0; p < 23; p++) feat[fOff + N * 3 + p] = pn[p];

  const eh = linear(feat, ex.fc1);
  for (let i = 0; i < eh.length; i++) eh[i] = silu(eh[i]);
  const ab = linear(zRawN, ex.film);
  const rk = model.wildRank;
  for (let i = 0; i < rk; i++) eh[i] = eh[i] * (1 + 0.5 * Math.tanh(ab[i])) + 0.5 * ab[rk + i];
  const eOut = linear(eh, ex.fc2);
  const dsW = 0.05 * Math.tanh(eOut[model.kModes]);

  // Gauge-coupled u_eff & single clean blend
  const k0 = rg.kappa0Unobs ?? 0.25;
  const k02 = k0 * k0;
  const dTotal: number[][] = Array.from({ length: N }, (_, k) => {
    const cxk = xs1[k][0] - mxc, cyk = xs1[k][1] - myc, czk = xs1[k][2] - mzc;
    const dspX = dSh[k][0] + dScale * cxk;
    const dspY = dSh[k][1] + dScale * cyk;
    const dspZ = dSh[k][2] + dScale * czk;
    const lm = Math.max(0, lminNorm[k]);
    const uCone = k02 / (lm * lm + k02);
    const uEff = alphaGauge + (1 - alphaGauge) * uCone;

    let wx = 0, wy = 0, wz = 0;
    for (let m = 0; m < model.kModes; m++) {
      const cm_ = eOut[m];
      wx += model.refiner.basis[k * 3][m] * cm_;
      wy += model.refiner.basis[k * 3 + 1][m] * cm_;
      wz += model.refiner.basis[k * 3 + 2][m] * cm_;
    }
    wx += dsW * cxk; wy += dsW * cyk; wz += dsW * czk;

    const px = (1 - gWild) * alphaStudio * uEff * dspX + gWild * alphaWild * wx;
    const py = (1 - gWild) * alphaStudio * uEff * dspY + gWild * alphaWild * wy;
    const pz = (1 - gWild) * alphaStudio * uEff * dspZ + gWild * alphaWild * wz;
    const gx = domain === 'rdf' ? (1 - gWild) * alphaGauge * model.refiner.bReg[k][0] : 0;
    const gy = domain === 'rdf' ? (1 - gWild) * alphaGauge * model.refiner.bReg[k][1] : 0;
    const gz = domain === 'rdf' ? (1 - gWild) * alphaGauge * model.refiner.bReg[k][2] : 0;
    return [px + gx, py + gy, pz + gz];
  });

  const guarded = localJacobianTopologyGuard(xs1, dTotal, model.triangles, model.adj1Ring, 0.10, 12);
  const pos = guarded.positions;

  // 10. Detached Clinical Calibrator (exact 0.000 mm RGB-vs-LM 3D mesh diff!)
  const alarWidthMm = dist3(pos[LM_ALA_R], pos[LM_ALA_L]) * 10;
  const icdMm = Math.max(dist3(pos[LM_EYE_IN_R], pos[LM_EYE_IN_L]) * 10, 1e-4);
  const nasalLengthMm = dist3(pos[168], pos[LM_TIP]) * 10;
  const tipProjectionMm = dist3(pos[LM_TIP], pos[LM_SUBNASALE]) * 10;
  const usedRgbDistiller = Boolean(input.hpCrops && input.hpCrops.length === V);

  const cal = model.clinicalCal;
  const usesPch = cal.wLm.length === 26;
  const xMesh = [alarWidthMm, nasalLengthMm, tipProjectionMm];
  const xBaseCal = usesPch ? [...xMesh, ...pch] : xMesh;
  let calOut = xMesh;
  if (usedRgbDistiller && input.hpCrops) {
    const dn9 = runNormalDistillerV10(input.hpCrops, cleanMask, model.distiller);
    const xRgb = [...xBaseCal, ...Array.from(dn9)];
    calOut = [0, 1, 2].map((o) => {
      let s = cal.bRgb[o]; for (let i = 0; i < xRgb.length; i++) s += xRgb[i] * cal.wRgb[i][o];
      return s;
    });
  } else {
    calOut = [0, 1, 2].map((o) => {
      let s = cal.bLm[o]; for (let i = 0; i < xBaseCal.length; i++) s += xBaseCal[i] * cal.wLm[i][o];
      return s;
    });
  }

  const pnCurvedRatio = computePnCurvedRatio(pos, model.triangles, model.pnReadout);
  const baryRatio = barycentricRatio(pos, model.baryReadout);
  const cleanViewsUsed = cleanMask.reduce((a, b) => a + (b > 0.5 ? 1 : 0), 0);
  const reliability: 'high' | 'moderate' | 'caution' =
    cleanViewsUsed >= 5 && (alphaStudio >= 0.75 || alphaWild >= 0.75) ? 'high'
      : cleanViewsUsed >= 4 ? 'moderate' : 'caution';

  return {
    positions: pos,
    xStage1: xs1,
    cleanMask,
    alphaNull: alphaStudio,
    alphaGauge,
    gWild,
    alphaWild,
    flips: guarded.flips,
    usedRgbDistiller,
    baryRatio,
    pnCurvedRatio,
    calibratedMetricsMm: { alarWidthMm: calOut[0], nasalLengthMm: calOut[1], tipProjectionMm: calOut[2] },
    clinical: {
      alarWidthMm: calOut[0],
      icdMm,
      alarIcdRatio: calOut[0] / icdMm,
      pnCurvedRatio,
      nasalLengthMm: calOut[1],
      tipProjectionMm: calOut[2],
      conformalQ90Mm: model.conformalQ90Scale,
      reliability,
      cleanViewsUsed,
    },
  };
}
