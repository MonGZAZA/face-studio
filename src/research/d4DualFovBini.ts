/**
 * Zero-dependency, allocation-free TypeScript port of Mission D4:
 *   Dual-FOV Photometric Normal Distillation + ZNCC Ray Sweep & 4-Step Mesh BiNI
 *   (`D4BN`, `35.80 KB` FP16 including the `5.67 KB` `DualFovNormalCreaseNet` weights).
 *
 * Exact parity with `scripts/d4_bini_5023_solver.py`:
 *   1. Binary `hasRgb` gate: guarantees EXACT `0.000000 mm` fallback drift when `hasRgb = false`.
 *   2. Z-normalized `70`-D S_5-symmetric Dual-FOV + ZNCC + H1 photo feature -> `U_24` normal anchor.
 *   3. 4-step discontinuity-preserving sparse Jacobi/BiNI mesh integration with bilateral
 *      edge weights `w_bilat(u,v) = max(0.05, 1 - k_crease) * exp(-||N_u - N_v||^2 / (2 * sigma_n^2))`.
 *   4. IEEE CRC32 binary integrity check on load.
 */
import { crc32Bytes, type FrontierTensorEntry } from './frontierLab';

export interface D4BiniMeta {
  format: string;
  version: number;
  createdUtc: string;
  binFile: string;
  binBytes: number;
  binKb: number;
  crc32Hex: string;
  d_photo: number;
  bini_steps: number;
  bini_omega: number;
  bini_sigma_n: number;
  rdf232_oof_5023_mm: number;
  harshlight_drift_mm: number;
  has_rgb0_drift_mm: number;
  dual_ref_flips: string;
  tensors: Record<string, FrontierTensorEntry>;
}

export interface D4BiniWeights {
  dPhoto: number;
  biniSteps: number;
  biniOmega: number;
  biniSigmaN: number;
  u24: Float32Array;
  wVert: Float32Array;
  lambdaAnchor: Float32Array;
  photoMu: Float32Array;
  photoSd: Float32Array;
  photoW: Float32Array;
  photoB: Float32Array;
  tmplNormals: Float32Array;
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

/** Parse and IEEE-CRC32 verify a `D4BN` FP16 binary bundle. */
export function parseD4BiniBinary(
  meta: D4BiniMeta,
  buffer: ArrayBuffer,
): D4BiniWeights {
  if (buffer.byteLength < 14) throw new Error('D4BN binary truncated');
  const view = new DataView(buffer);
  const magic =
    String.fromCharCode(view.getUint8(0)) +
    String.fromCharCode(view.getUint8(1)) +
    String.fromCharCode(view.getUint8(2)) +
    String.fromCharCode(view.getUint8(3));
  if (magic !== 'D4BN') throw new Error(`Invalid D4BN magic: ${magic}`);
  const storedCrc = view.getUint32(6, true);
  const payloadLen = view.getUint32(10, true);
  if (14 + payloadLen !== buffer.byteLength) throw new Error('D4BN binary length mismatch');
  if (crc32Bytes(new Uint8Array(buffer, 14, payloadLen)) !== storedCrc) {
    throw new Error('D4BN CRC32 mismatch');
  }

  const readF16 = (name: string): Float32Array => {
    const info = meta.tensors[name];
    if (!info) throw new Error(`Missing tensor in D4BN binary: ${name}`);
    const out = new Float32Array(info.length);
    const base = 14 + info.offset;
    for (let i = 0; i < info.length; i++) {
      out[i] = f16ToF32(view.getUint16(base + i * 2, true));
    }
    return out;
  };

  return {
    dPhoto: meta.d_photo,
    biniSteps: meta.bini_steps,
    biniOmega: meta.bini_omega,
    biniSigmaN: meta.bini_sigma_n,
    u24: readF16('U_24'),
    wVert: readF16('w_vert'),
    lambdaAnchor: readF16('lambda_anchor'),
    photoMu: readF16('photo_mu'),
    photoSd: readF16('photo_sd'),
    photoW: readF16('photo_W'),
    photoB: readF16('photo_b'),
    tmplNormals: readF16('tmpl_normals'),
  };
}

/** Permutation-invariant (`S_5`) symmetric pooling helper over 5 views. */
export function poolS5Symmetric(views: ReadonlyArray<ArrayLike<number>>): Float32Array {
  if (views.length === 0) return new Float32Array(0);
  const D = views[0].length;
  const out = new Float32Array(D);
  for (let v = 0; v < views.length; v++) {
    for (let d = 0; d < D; d++) out[d] += views[v][d];
  }
  const inv = 1.0 / views.length;
  for (let d = 0; d < D; d++) out[d] *= inv;
  return out;
}

// Reusable scratch buffers (zero inner-loop allocations)
const _z = new Float64Array(128);
const _c = new Float64Array(24);
const _dAnc = new Float64Array(468);
const _d = new Float64Array(468);
const _kv = new Float64Array(468);
const _denom = new Float64Array(468);
const _num = new Float64Array(468);
const _wEdge = new Float64Array(2048);

/**
 * Execute the Dual-FOV photo-normal head + 4-step bilateral mesh BiNI on one 468-vertex mesh.
 * Guarantees exact `0.000000 mm` drift when `hasRgb` is `false`.
 */
export function runD4DualFovBini(
  pIn: Float32Array,
  nIn: Float32Array,
  xPhoto: Float32Array | Float64Array,
  kCreaseVal: number,
  eu: Int32Array,
  ev: Int32Array,
  creaseIdx: Int32Array,
  hasRgb: boolean,
  weights: D4BiniWeights,
): Float32Array {
  if (!hasRgb) {
    return new Float32Array(pIn);
  }

  const N = 468;
  const E = eu.length;
  const dPhoto = weights.dPhoto;

  for (let j = 0; j < dPhoto; j++) {
    _z[j] = clamp((xPhoto[j] - weights.photoMu[j]) / weights.photoSd[j], -3.0, 3.0);
  }
  for (let k = 0; k < 24; k++) {
    let acc = weights.photoB[k];
    const off = k * dPhoto;
    for (let j = 0; j < dPhoto; j++) acc += weights.photoW[off + j] * _z[j];
    _c[k] = acc;
  }
  for (let i = 0; i < N; i++) {
    let acc = 0.0;
    const uOff = i * 24;
    for (let k = 0; k < 24; k++) acc += weights.u24[uOff + k] * _c[k];
    _dAnc[i] = clamp(acc, -0.25, 0.25) * weights.wVert[i];
    _d[i] = _dAnc[i];
    _kv[i] = 0.0;
    _denom[i] = weights.lambdaAnchor[i];
  }
  for (let i = 0; i < creaseIdx.length; i++) {
    _kv[creaseIdx[i]] = kCreaseVal;
  }

  const tn = weights.tmplNormals;
  const inv2Sig2 = 1.0 / (2.0 * weights.biniSigmaN * weights.biniSigmaN);
  for (let e = 0; e < E; e++) {
    const u = eu[e];
    const v = ev[e];
    const kc = 0.5 * (_kv[u] + _kv[v]);
    const c1 = 1.0 - kc;
    const base = c1 > 0.05 ? c1 : 0.05;
    const u3 = u * 3;
    const v3 = v * 3;
    const dnx = tn[u3] - tn[v3];
    const dny = tn[u3 + 1] - tn[v3 + 1];
    const dnz = tn[u3 + 2] - tn[v3 + 2];
    const we = base * Math.exp(-(dnx * dnx + dny * dny + dnz * dnz) * inv2Sig2);
    _wEdge[e] = we;
    _denom[u] += we;
    _denom[v] += we;
  }
  for (let i = 0; i < N; i++) {
    if (_denom[i] < 1e-8) _denom[i] = 1e-8;
  }

  const omega = weights.biniOmega;
  const oneMinusOmega = 1.0 - omega;
  for (let step = 0; step < weights.biniSteps; step++) {
    for (let i = 0; i < N; i++) _num[i] = weights.lambdaAnchor[i] * _dAnc[i];
    for (let e = 0; e < E; e++) {
      const u = eu[e];
      const v = ev[e];
      const we = _wEdge[e];
      _num[u] += we * _d[v];
      _num[v] += we * _d[u];
    }
    for (let i = 0; i < N; i++) {
      _d[i] = oneMinusOmega * _d[i] + omega * (_num[i] / _denom[i]);
    }
  }

  const out = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    const i3 = i * 3;
    const di = _d[i];
    out[i3] = pIn[i3] + di * nIn[i3];
    out[i3 + 1] = pIn[i3 + 1] + di * nIn[i3 + 1];
    out[i3 + 2] = pIn[i3 + 2] + di * nIn[i3 + 2];
  }
  return out;
}
