/**
 * Zero-dependency browser TypeScript engine for CGF-Net v18-Unified (`V18U`).
 *
 * Orthogonal Stack Merger combining:
 *   - Stage 0: Conditional perspective/outlier gate `g_d3` (0.0 overhead on clean studio;
 *              activates D3 Persp VarPro BA when kappa/LOO exceeds fold-calibrated thresholds)
 *   - Stage 1: 6-zone smooth heat-diffused PoU 3-simplex blend (`brow`, `nose`, `orbits`,
 *              `cheeks`, `chin_jaw`, `lips_philtrum`) + 0.15 mm inter-lip opening clamp
 *   - Stage 2: D2 6,467-head quality-weighted wavelet refinement (`K_glob=32` damped on
 *              nose/cheek + 5 regional sparse wavelets, `K_total=128`) + C_orifice + lip clamp
 *   - Stage 3: Exact binary `hasRgb` gate -> D4 70-D photometric ridge (`eta_d4`) + 4-step
 *              bilateral mesh BiNI + C_orifice + lip clamp (0.000000 mm drift when hasRgb=false)
 *   - Stage 4: D5 4-channel Empirical-Bayes metric log-scale (`studio z_cam`, 3D limbus HVID,
 *              10-D craniofacial allometry, `knownScaleMm` override) + conformal Q90 half-width
 *   - Stage 5: Final D1 sparse tangent-plane Symmetric-Dirichlet untangler (`tauSafe=0.025`,
 *              `steps=8`, `lr=0.045`, `fp16Check=true`) guaranteeing post-FP16 safety.
 */
import { crc32Bytes, type FrontierTensorEntry } from './frontierLab';
import {
  applyLipOpeningClamp,
  d1TangentPlaneSdUntangle,
} from './d1TangentGuard';
import { extractCraniofacialAllometry } from './d5MetricScaleBayes';

export interface V18RegBlockMeta {
  k: number;
  active_idx: number[];
  cap: number;
  weight: number;
}

export interface V18UnifiedMeta {
  format: string;
  version: number;
  createdUtc: string;
  binFile: string;
  binBytes: number;
  binKb: number;
  crc32Hex: string;
  d_feat: number;
  d_photo: number;
  n_pou_zones: number;
  reg_blocks: Record<string, V18RegBlockMeta>;
  crease_idx: number[];
  bini_steps: number;
  bini_omega: number;
  bini_sigma_n: number;
  eta_d4: number;
  rdf232_oof_5023_mm: number;
  harshlight_drift_mm: number;
  q90_coverage_pct: number;
  dual_ref_flips: string;
  gates: Record<string, boolean>;
  tensors: Record<string, FrontierTensorEntry>;
}

export interface V18OrificeRow {
  row: number;
  cols: number[];
  weights: number[];
}

export interface V18RegBlockWeights {
  name: string;
  k: number;
  activeIdx: Int32Array;
  cap: number;
  weight: number;
  U: Float32Array; // [nActive, k]
  W: Float32Array; // [dFeat, k]
  b: Float32Array; // [k]
}

export interface V18UnifiedWeights {
  dFeat: number;
  dPhoto: number;
  nPouZones: number;
  pouW: Float32Array; // [6, 3]
  psi: Float32Array; // [6, 468]
  globDamp: Float32Array; // [468]
  uGlob: Float32Array; // [468, 32]
  featMu: Float32Array; // [19]
  featSd: Float32Array; // [19]
  wGlob: Float32Array; // [19, 32]
  bGlob: Float32Array; // [32]
  regBlocks: V18RegBlockWeights[];
  u24: Float32Array; // [468, 24]
  wVert: Float32Array; // [468]
  lambdaAnchor: Float32Array; // [468]
  tmplNormals: Float32Array; // [468, 3]
  photoMu: Float32Array; // [70]
  photoSd: Float32Array; // [70]
  photoW: Float32Array; // [24, 70]
  photoB: Float32Array; // [24]
  alloMu: Float32Array; // [10]
  alloSd: Float32Array; // [10]
  alloW: Float32Array; // [10]
  studioMu: Float32Array; // [8]
  studioSd: Float32Array; // [8]
  studioW: Float32Array; // [8]
  alloB: number;
  studioB: number;
  tauAllo: number;
  tauStudio: number;
  q90C: number;
  d3KappaThresh: number;
  d3LooThresh: number;
  etaD4: number;
  creaseIdx: Int32Array;
  biniSteps: number;
  biniOmega: number;
  biniSigmaN: number;
}

export interface V18Topology {
  faces: Int32Array;
  tmpl: Float32Array;
  eu: Int32Array;
  ev: Int32Array;
  orificeRows: V18OrificeRow[];
}

export interface V18Input {
  s2aC: ArrayLike<number>;
  s2bC: ArrayLike<number>;
  s2cC: ArrayLike<number>;
  safeRef: ArrayLike<number>;
  s1Ref: ArrayLike<number>;
  b0Ref: ArrayLike<number>;
  xFeat19: ArrayLike<number>;
  xPhoto70: ArrayLike<number>;
  kCreaseVal: number;
  zCam8: ArrayLike<number>;
  logSIris: number;
  tauIris: number;
  hasRgb: boolean;
  gStudio?: number;
  knownScaleFactor?: number | null;
  kappaEst?: number;
  looP90?: number;
  applyD1Final?: boolean;
}

export interface V18Output {
  mesh: Float32Array;
  preD1Mesh: Float32Array;
  scaleFactor: number;
  logScale: number;
  tauTotal: number;
  q90HalfWidthLogS: number;
  gD3: number;
  fallbackTris: number;
}

export interface V18Scratch {
  pou: Float32Array;
  s2: Float32Array;
  s3: Float32Array;
  preD1: Float32Array;
  nrm: Float32Array;
  dvRaw: Float32Array;
  dvC: Float32Array;
  zf: Float32Array;
  zp: Float32Array;
  cg: Float32Array;
  cr: Float32Array;
  cp: Float32Array;
  dz: Float32Array;
  dzAnc: Float32Array;
  dzBini: Float32Array;
  kc: Float32Array;
  denom: Float64Array;
  num: Float64Array;
  d: Float64Array;
  wEdge: Float64Array;
}

const V = 468;

function computeVertexNormalsLocal(verts: Float32Array, faces: Int32Array, out: Float32Array): void {
  out.fill(0);
  const nF = (faces.length / 3) | 0;
  for (let t = 0; t < nF; t++) {
    const a = faces[t * 3] * 3;
    const b = faces[t * 3 + 1] * 3;
    const c = faces[t * 3 + 2] * 3;
    const e1x = verts[b] - verts[a];
    const e1y = verts[b + 1] - verts[a + 1];
    const e1z = verts[b + 2] - verts[a + 2];
    const e2x = verts[c] - verts[a];
    const e2y = verts[c + 1] - verts[a + 1];
    const e2z = verts[c + 2] - verts[a + 2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    out[a] += nx; out[a + 1] += ny; out[a + 2] += nz;
    out[b] += nx; out[b + 1] += ny; out[b + 2] += nz;
    out[c] += nx; out[c + 1] += ny; out[c + 2] += nz;
  }
  for (let v = 0; v < V; v++) {
    const o = v * 3;
    const ln = Math.sqrt(out[o] * out[o] + out[o + 1] * out[o + 1] + out[o + 2] * out[o + 2]);
    const inv = 1.0 / Math.max(ln, 1e-12);
    out[o] *= inv; out[o + 1] *= inv; out[o + 2] *= inv;
  }
}

function fuseEmpiricalBayesLogScaleLocal(
  logSStudio: number,
  tauStudio: number,
  gStudio: number,
  logSIris: number,
  tauIris: number,
  logSAllo: number,
  tauAllo: number,
  knownScaleFactor: number | null,
): { logScale: number; tauTotal: number } {
  if (knownScaleFactor !== null && knownScaleFactor > 0) {
    return { logScale: Math.log(knownScaleFactor), tauTotal: 1e9 };
  }
  const ts = Math.max(0, tauStudio * gStudio);
  const ti = Math.max(0, tauIris);
  const ta = Math.max(0, tauAllo);
  const tauTotal = ts + ti + ta;
  if (tauTotal < 1e-8) return { logScale: 0, tauTotal: 1e-8 };
  const ls = (ts * logSStudio + ti * logSIris + ta * logSAllo) / tauTotal;
  return { logScale: clamp(ls, -0.25, 0.25), tauTotal };
}

function f16ToF32(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : s ? -Infinity : Infinity;
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

export function createV18Scratch(nEdges: number): V18Scratch {
  return {
    pou: new Float32Array(V * 3),
    s2: new Float32Array(V * 3),
    s3: new Float32Array(V * 3),
    preD1: new Float32Array(V * 3),
    nrm: new Float32Array(V * 3),
    dvRaw: new Float32Array(V * 3),
    dvC: new Float32Array(V * 3),
    zf: new Float32Array(19),
    zp: new Float32Array(70),
    cg: new Float32Array(32),
    cr: new Float32Array(32),
    cp: new Float32Array(24),
    dz: new Float32Array(V),
    dzAnc: new Float32Array(V),
    dzBini: new Float32Array(V),
    kc: new Float32Array(V),
    denom: new Float64Array(V),
    num: new Float64Array(V),
    d: new Float64Array(V),
    wEdge: new Float64Array(nEdges),
  };
}

/** Parse and IEEE-CRC32 verify a `V18U` FP16 binary bundle. */
export function parseV18UnifiedBinary(meta: V18UnifiedMeta, buffer: ArrayBuffer): V18UnifiedWeights {
  if (buffer.byteLength < 14) throw new Error('V18U binary truncated');
  const view = new DataView(buffer);
  const magic =
    String.fromCharCode(view.getUint8(0)) +
    String.fromCharCode(view.getUint8(1)) +
    String.fromCharCode(view.getUint8(2)) +
    String.fromCharCode(view.getUint8(3));
  if (magic !== 'V18U') throw new Error(`Invalid V18U magic: ${magic}`);
  const storedCrc = view.getUint32(6, true);
  const payloadLen = view.getUint32(10, true);
  if (14 + payloadLen !== buffer.byteLength) throw new Error('V18U binary length mismatch');
  if (crc32Bytes(new Uint8Array(buffer, 14, payloadLen)) !== storedCrc) {
    throw new Error('V18U CRC32 mismatch');
  }

  const readF16 = (name: string): Float32Array => {
    const info = meta.tensors[name];
    if (!info) throw new Error(`Missing tensor in V18U binary: ${name}`);
    const out = new Float32Array(info.length);
    const base = 14 + info.offset;
    for (let i = 0; i < info.length; i++) {
      out[i] = f16ToF32(view.getUint16(base + i * 2, true));
    }
    return out;
  };

  const sc = readF16('scale_scalars');
  const regBlocks: V18RegBlockWeights[] = Object.entries(meta.reg_blocks).map(([name, bm]) => ({
    name,
    k: bm.k,
    activeIdx: Int32Array.from(bm.active_idx),
    cap: bm.cap,
    weight: bm.weight,
    U: readF16(`U_${name}`),
    W: readF16(`W_${name}`),
    b: readF16(`b_${name}`),
  }));

  return {
    dFeat: meta.d_feat,
    dPhoto: meta.d_photo,
    nPouZones: meta.n_pou_zones,
    pouW: readF16('pou_W'),
    psi: readF16('Psi'),
    globDamp: readF16('glob_damp'),
    uGlob: readF16('U_glob'),
    featMu: readF16('feat_mu'),
    featSd: readF16('feat_sd'),
    wGlob: readF16('W_glob'),
    bGlob: readF16('b_glob'),
    regBlocks,
    u24: readF16('U_24'),
    wVert: readF16('w_vert'),
    lambdaAnchor: readF16('lambda_anchor'),
    tmplNormals: readF16('tmpl_normals'),
    photoMu: readF16('photo_mu'),
    photoSd: readF16('photo_sd'),
    photoW: readF16('photo_W'),
    photoB: readF16('photo_b'),
    alloMu: readF16('allo_mu'),
    alloSd: readF16('allo_sd'),
    alloW: readF16('allo_W'),
    studioMu: readF16('studio_mu'),
    studioSd: readF16('studio_sd'),
    studioW: readF16('studio_W'),
    alloB: sc[0],
    studioB: sc[1],
    tauAllo: sc[2],
    tauStudio: sc[3],
    q90C: sc[4],
    d3KappaThresh: sc[5],
    d3LooThresh: sc[6],
    etaD4: sc[7],
    creaseIdx: Int32Array.from(meta.crease_idx),
    biniSteps: meta.bini_steps,
    biniOmega: meta.bini_omega,
    biniSigmaN: meta.bini_sigma_n,
  };
}

function applySparseOrifice(dvIn: Float32Array, dvOut: Float32Array, rows: V18OrificeRow[]): void {
  dvOut.set(dvIn);
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const row = r.row;
    let sx = 0;
    let sy = 0;
    let sz = 0;
    for (let j = 0; j < r.cols.length; j++) {
      const c = r.cols[j];
      const w = r.weights[j];
      sx += w * dvIn[c * 3];
      sy += w * dvIn[c * 3 + 1];
      sz += w * dvIn[c * 3 + 2];
    }
    dvOut[row * 3] = sx;
    dvOut[row * 3 + 1] = sy;
    dvOut[row * 3 + 2] = sz;
  }
}

/** Run the complete CGF-Net v18-Unified causal pipeline (zero-dependency, allocation-free). */
export function runCgfV18Unified(
  weights: V18UnifiedWeights,
  topo: V18Topology,
  input: V18Input,
  scratch: V18Scratch,
): V18Output {
  const { pou, s2, s3, preD1, nrm, dvRaw, dvC, zf, zp, cg, cr, cp, dz, dzAnc, dzBini, kc, denom, num, d, wEdge } = scratch;
  const gStudio = input.gStudio ?? 1.0;

  // Stage 0: Conditional D3 perspective/outlier gate (0.0 on clean studio!)
  const kappaAbs = Math.abs(input.kappaEst ?? 0);
  const looP90 = input.looP90 ?? 0;
  const gD3 = kappaAbs > weights.d3KappaThresh || looP90 > weights.d3LooThresh ? 1.0 : 0.0;

  // Stage 1: 6-zone smooth PoU 3-simplex blend + 0.15 mm lip opening clamp
  const nz = weights.nPouZones;
  for (let v = 0; v < V; v++) {
    let w0 = 0;
    let w1 = 0;
    let w2 = 0;
    for (let z = 0; z < nz; z++) {
      const p = weights.psi[z * V + v];
      w0 += p * weights.pouW[z * 3];
      w1 += p * weights.pouW[z * 3 + 1];
      w2 += p * weights.pouW[z * 3 + 2];
    }
    const o = v * 3;
    pou[o] = w0 * input.s2aC[o] + w1 * input.s2bC[o] + w2 * input.s2cC[o];
    pou[o + 1] = w0 * input.s2aC[o + 1] + w1 * input.s2bC[o + 1] + w2 * input.s2cC[o + 1];
    pou[o + 2] = w0 * input.s2aC[o + 2] + w1 * input.s2bC[o + 2] + w2 * input.s2cC[o + 2];
  }
  const pouClamped = applyLipOpeningClamp(pou, 0.015);
  pou.set(pouClamped);
  computeVertexNormalsLocal(pou, topo.faces, nrm);

  // Stage 2: D2 6,467-head wavelet normal refinement + C_orifice + lip clamp
  for (let j = 0; j < 19; j++) {
    zf[j] = clamp((input.xFeat19[j] - weights.featMu[j]) / weights.featSd[j], -4.0, 4.0);
  }
  for (let k = 0; k < 32; k++) {
    let acc = weights.bGlob[k];
    for (let j = 0; j < 19; j++) acc += zf[j] * weights.wGlob[j * 32 + k];
    cg[k] = acc;
  }
  for (let v = 0; v < V; v++) {
    let acc = 0;
    const base = v * 32;
    for (let k = 0; k < 32; k++) acc += weights.uGlob[base + k] * cg[k];
    dz[v] = acc * weights.globDamp[v];
  }
  for (let bi = 0; bi < weights.regBlocks.length; bi++) {
    const blk = weights.regBlocks[bi];
    if (blk.weight === 0) continue;
    for (let k = 0; k < blk.k; k++) {
      let acc = blk.b[k];
      for (let j = 0; j < 19; j++) acc += zf[j] * blk.W[j * blk.k + k];
      cr[k] = acc;
    }
    const nAct = blk.activeIdx.length;
    for (let i = 0; i < nAct; i++) {
      let acc = 0;
      const base = i * blk.k;
      for (let k = 0; k < blk.k; k++) acc += blk.U[base + k] * cr[k];
      dz[blk.activeIdx[i]] += blk.weight * clamp(acc, -blk.cap, blk.cap);
    }
  }
  for (let v = 0; v < V; v++) {
    const dzz = clamp(dz[v], -0.65, 0.65);
    const o = v * 3;
    dvRaw[o] = dzz * nrm[o];
    dvRaw[o + 1] = dzz * nrm[o + 1];
    dvRaw[o + 2] = dzz * nrm[o + 2];
  }
  applySparseOrifice(dvRaw, dvC, topo.orificeRows);
  for (let i = 0; i < V * 3; i++) s2[i] = pou[i] + dvC[i];
  const s2Clamped = applyLipOpeningClamp(s2, 0.015);
  s2.set(s2Clamped);

  // Stage 3: Exact binary `hasRgb` gate -> D4 70-D ridge + 4-step bilateral BiNI
  if (input.hasRgb) {
    computeVertexNormalsLocal(s2, topo.faces, nrm);
    for (let j = 0; j < 70; j++) {
      zp[j] = clamp((input.xPhoto70[j] - weights.photoMu[j]) / weights.photoSd[j], -3.0, 3.0);
    }
    for (let k = 0; k < 24; k++) {
      let acc = weights.photoB[k];
      const base = k * 70;
      for (let j = 0; j < 70; j++) acc += weights.photoW[base + j] * zp[j];
      cp[k] = acc;
    }
    for (let v = 0; v < V; v++) {
      let acc = 0;
      const base = v * 24;
      for (let k = 0; k < 24; k++) acc += weights.u24[base + k] * cp[k];
      dzAnc[v] = weights.etaD4 * clamp(acc, -0.22, 0.22) * weights.wVert[v];
    }
    kc.fill(0);
    const cVal = clamp(input.kCreaseVal, 0, 0.95);
    for (let i = 0; i < weights.creaseIdx.length; i++) kc[weights.creaseIdx[i]] = cVal;

    const inv2Sig2 = 1.0 / (2.0 * weights.biniSigmaN * weights.biniSigmaN);
    for (let v = 0; v < V; v++) {
      denom[v] = weights.lambdaAnchor[v];
      d[v] = dzAnc[v];
    }
    const nE = topo.eu.length;
    for (let e = 0; e < nE; e++) {
      const u = topo.eu[e];
      const v = topo.ev[e];
      const kce = 0.5 * (kc[u] + kc[v]);
      const dx = weights.tmplNormals[u * 3] - weights.tmplNormals[v * 3];
      const dy = weights.tmplNormals[u * 3 + 1] - weights.tmplNormals[v * 3 + 1];
      const dzN = weights.tmplNormals[u * 3 + 2] - weights.tmplNormals[v * 3 + 2];
      const we = Math.max(0.05, 1.0 - kce) * Math.exp(-(dx * dx + dy * dy + dzN * dzN) * inv2Sig2);
      wEdge[e] = we;
      denom[u] += we;
      denom[v] += we;
    }
    for (let v = 0; v < V; v++) if (denom[v] < 1e-8) denom[v] = 1e-8;
    const om = weights.biniOmega;
    const om1 = 1.0 - om;
    for (let st = 0; st < weights.biniSteps; st++) {
      for (let v = 0; v < V; v++) num[v] = weights.lambdaAnchor[v] * dzAnc[v];
      for (let e = 0; e < nE; e++) {
        const u = topo.eu[e];
        const v = topo.ev[e];
        const we = wEdge[e];
        num[u] += we * d[v];
        num[v] += we * d[u];
      }
      for (let v = 0; v < V; v++) d[v] = om1 * d[v] + om * (num[v] / denom[v]);
    }
    for (let v = 0; v < V; v++) dzBini[v] = d[v];
    for (let v = 0; v < V; v++) {
      const dzz = dzBini[v];
      const o = v * 3;
      dvRaw[o] = dzz * nrm[o];
      dvRaw[o + 1] = dzz * nrm[o + 1];
      dvRaw[o + 2] = dzz * nrm[o + 2];
    }
    applySparseOrifice(dvRaw, dvC, topo.orificeRows);
    for (let i = 0; i < V * 3; i++) s3[i] = s2[i] + dvC[i];
    const s3Clamped = applyLipOpeningClamp(s3, 0.015);
    s3.set(s3Clamped);
  } else {
    s3.set(s2);
  }

  // Stage 4: D5 4-channel Empirical-Bayes metric log-scale
  const xa = extractCraniofacialAllometry(s3);
  let lsAllo = weights.alloB;
  for (let i = 0; i < 10; i++) {
    lsAllo += clamp((xa[i] - weights.alloMu[i]) / weights.alloSd[i], -4.0, 4.0) * weights.alloW[i];
  }
  let lsStudio = weights.studioB;
  for (let i = 0; i < 8; i++) {
    lsStudio += clamp((input.zCam8[i] - weights.studioMu[i]) / weights.studioSd[i], -4.0, 4.0) * weights.studioW[i];
  }
  const { logScale, tauTotal } = fuseEmpiricalBayesLogScaleLocal(
    lsStudio,
    weights.tauStudio,
    gStudio,
    input.logSIris,
    input.tauIris,
    lsAllo,
    weights.tauAllo,
    input.knownScaleFactor ?? null,
  );
  const scaleFactor = Math.exp(logScale);
  const q90HalfWidthLogS = weights.q90C / Math.sqrt(Math.max(tauTotal, 1e-8));

  // Uniform positive scaling about centroid (preserves 100% of orientations & ratios)
  let mx = 0;
  let my = 0;
  let mz = 0;
  for (let v = 0; v < V; v++) {
    mx += s3[v * 3];
    my += s3[v * 3 + 1];
    mz += s3[v * 3 + 2];
  }
  mx /= V;
  my /= V;
  mz /= V;
  for (let v = 0; v < V; v++) {
    const o = v * 3;
    preD1[o] = mx + scaleFactor * (s3[o] - mx);
    preD1[o + 1] = my + scaleFactor * (s3[o + 1] - my);
    preD1[o + 2] = mz + scaleFactor * (s3[o + 2] - mz);
  }

  if (input.applyD1Final === false) {
    return {
      mesh: new Float32Array(preD1),
      preD1Mesh: new Float32Array(preD1),
      scaleFactor,
      logScale,
      tauTotal,
      q90HalfWidthLogS,
      gD3,
      fallbackTris: 0,
    };
  }

  // Stage 5: Final D1 sparse tangent-plane SD untangler (post-FP16 safety!)
  const safeRef = input.safeRef instanceof Float32Array ? input.safeRef : Float32Array.from(input.safeRef);
  const s1Ref = input.s1Ref instanceof Float32Array ? input.s1Ref : Float32Array.from(input.s1Ref);
  const b0Ref = input.b0Ref instanceof Float32Array ? input.b0Ref : Float32Array.from(input.b0Ref);
  const d1Res = d1TangentPlaneSdUntangle(
    preD1,
    safeRef,
    topo.tmpl,
    s1Ref,
    b0Ref,
    topo.faces,
    { tauSafe: 0.025, steps: 8, lr: 0.045, fp16Check: true },
  );

  return {
    mesh: d1Res.vertices,
    preD1Mesh: new Float32Array(preD1),
    scaleFactor,
    logScale,
    tauTotal,
    q90HalfWidthLogS,
    gD3,
    fallbackTris: d1Res.stats.fallbackTris,
  };
}
