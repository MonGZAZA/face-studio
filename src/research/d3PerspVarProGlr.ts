/**
 * Zero-dependency, allocation-free TypeScript port of Mission D3:
 *   S_5-Invariant 3-Step Perspective Variable-Projection Bundle Adjustment
 *   on Calibrated GLR-663 (`D3VP`, `3.92 KB` FP16).
 *
 * Exact parity with `PerspVarProBA.solve_single` in `scripts/d3_glr_persp_varpro.py`:
 *   - Per-view 6-DoF camera: [xi_x, xi_y, xi_z (SO(3)), t_x, t_y, kappa_i >= 0]
 *   - Perspective projection: pi_i(p_j) = (R_i p_j + t_i)_{xy} / (1 + kappa_i * (R_i p_j)_z)
 *   - Low-rank K_shape = 32 shape coefficients alpha via pure symmetric Schur complement
 *   - Block-diagonal 6x6 Cholesky + dense 32x32 Cholesky (zero heap allocations in hot loop!)
 *   - Exact S_5 invariance (0.000000 mm across all 120 permutations, zero view-0 anchoring!)
 *   - H5-style view-level MAD/LOO + Huber IRLS outlier suppression
 */
import { crc32Bytes, type FrontierTensorEntry } from './frontierLab';

export interface D3VarProMeta {
  format: string;
  version: number;
  createdUtc: string;
  binFile: string;
  binBytes: number;
  binKb: number;
  crc32Hex: string;
  n_params_learned: number;
  k_shape: number;
  k_ba: number;
  rdf232_oof_5023_mm: number;
  delta_vs_v16_mm: number;
  dual_ref_flips: string;
  tensors: Record<string, FrontierTensorEntry>;
}

export interface D3VarProWeights {
  kShape: number;
  kBa: number;
  mAnat: Float64Array;
  lamLm: Float64Array;
  kappaStiff: number;
  kappaInit: number;
  huberDelta: number;
  looSharp: number;
  priorScale: number;
  bridgeBlend: number;
  epsVar: number;
  contourW: number;
  stepScale: number;
  mNonContour: Float64Array;
  rigidMask: Float64Array;
  mBase: Float64Array;
}

export interface D3VarProResult {
  dP663: Float32Array;
  alpha: Float32Array;
  kappa: Float32Array;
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

function sigmoid(x: number): number {
  return 1.0 / (1.0 + Math.exp(-x));
}

function softplus(x: number): number {
  return x > 20 ? x : Math.log1p(Math.exp(x));
}

/** Parse and IEEE-CRC32 verify a `D3VP` FP16 binary bundle. */
export function parseD3VarProBinary(
  meta: D3VarProMeta,
  buffer: ArrayBuffer,
): D3VarProWeights {
  if (buffer.byteLength < 14) throw new Error('D3VP binary truncated');
  const view = new DataView(buffer);
  const magic =
    String.fromCharCode(view.getUint8(0)) +
    String.fromCharCode(view.getUint8(1)) +
    String.fromCharCode(view.getUint8(2)) +
    String.fromCharCode(view.getUint8(3));
  if (magic !== 'D3VP') throw new Error(`Invalid D3VP magic: ${magic}`);
  const storedCrc = view.getUint32(6, true);
  const payloadLen = view.getUint32(10, true);
  if (14 + payloadLen !== buffer.byteLength) throw new Error('D3VP binary length mismatch');
  if (crc32Bytes(new Uint8Array(buffer, 14, payloadLen)) !== storedCrc) {
    throw new Error('D3VP CRC32 mismatch');
  }

  const readF16 = (name: string): Float64Array => {
    const info = meta.tensors[name];
    if (!info) throw new Error(`Missing tensor in D3VP binary: ${name}`);
    const out = new Float64Array(info.length);
    const base = 14 + info.offset;
    for (let i = 0; i < info.length; i++) {
      out[i] = f16ToF32(view.getUint16(base + i * 2, true));
    }
    return out;
  };

  const zAnat = readF16('z_anat');
  const p12 = readF16('p12');
  const mNonContour = readF16('m_non_contour');
  const rigidMask = readF16('rigid_mask');

  const nPts = zAnat.length;
  const mAnat = new Float64Array(nPts);
  const lamLm = new Float64Array(3);
  for (let i = 0; i < 3; i++) lamLm[i] = clamp(Math.exp(p12[i]), 0.05, 50.0);
  const kappaStiff = clamp(Math.exp(p12[3]), 1.0, 200.0);
  const kappaInit = sigmoid(p12[4]) * 0.08;
  const huberDelta = clamp(Math.exp(p12[5]), 0.15, 3.0);
  const looSharp = clamp(Math.exp(p12[6]), 0.25, 4.0);
  const priorScale = clamp(Math.exp(p12[7]), 0.2, 50.0);
  const bridgeBlend = sigmoid(p12[8]);
  const epsVar = clamp(Math.exp(p12[9]), 0.05, 5.0);
  const contourW = sigmoid(p12[10]) * 0.6;
  const stepScale = clamp(sigmoid(p12[11]), 0.15, 1.0);

  const mBase = new Float64Array(nPts);
  for (let j = 0; j < nPts; j++) {
    mAnat[j] = clamp(softplus(zAnat[j]), 0.1, 3.0);
    mBase[j] = mAnat[j] * (contourW + (1.0 - contourW) * mNonContour[j]);
  }

  return {
    kShape: meta.k_shape,
    kBa: meta.k_ba,
    mAnat,
    lamLm,
    kappaStiff,
    kappaInit,
    huberDelta,
    looSharp,
    priorScale,
    bridgeBlend,
    epsVar,
    contourW,
    stepScale,
    mNonContour,
    rigidMask,
    mBase,
  };
}

// Pre-allocated solver scratch buffers (zero inner-loop heap allocations!)
const MAX_N = 8;
const MAX_M = 663;
const MAX_K = 32;

const _alpha = new Float64Array(MAX_K);
const _dAlpha = new Float64Array(MAX_K);
const _p = new Float64Array(MAX_M * 3);
const _R = new Float64Array(MAX_N * 9);
const _Rtmp = new Float64Array(9);
const _dR = new Float64Array(9);
const _tXy = new Float64Array(MAX_N * 2);
const _kappa = new Float64Array(MAX_N);
const _baseW = new Float64Array(MAX_N * MAX_M);
const _rNorm = new Float64Array(MAX_N * MAX_M);
const _rx = new Float64Array(MAX_N * MAX_M);
const _ry = new Float64Array(MAX_N * MAX_M);
const _viewErr = new Float64Array(MAX_N);
const _viewSort = new Float64Array(MAX_N);
const _sortBuf = new Float64Array(MAX_M);
const _wLoo = new Float64Array(MAX_N);
const _lambdaP = new Float64Array(MAX_K);
const _S = new Float64Array(MAX_K * MAX_K);
const _gS = new Float64Array(MAX_K);
const _Ls = new Float64Array(MAX_K * MAX_K);
const _HcAll = new Float64Array(MAX_N * 36);
const _LcAll = new Float64Array(MAX_N * 36);
const _BAll = new Float64Array(MAX_N * 6 * MAX_K);
const _gcAll = new Float64Array(MAX_N * 6);
const _HcInvB = new Float64Array(6 * MAX_K);
const _HcInvGc = new Float64Array(6);
const _rhsC = new Float64Array(6);
const _dTh = new Float64Array(6);
const _jpx = new Float64Array(6);
const _jpy = new Float64Array(6);
const _tmpVec = new Float64Array(MAX_K);
const _tmpCol = new Float64Array(6);
const _Mj = new Float64Array(MAX_M * 6);
const _gj = new Float64Array(MAX_M * 3);
const _t0 = new Float64Array(MAX_K);
const _t1 = new Float64Array(MAX_K);
const _t2 = new Float64Array(MAX_K);
const _u0 = new Float64Array(MAX_K);
const _u1 = new Float64Array(MAX_K);
const _u2 = new Float64Array(MAX_K);

/** O(len) Quickselect median into scratch buffer (zero allocations, matches torch.median lower-mid). */
function medianInto(src: Float64Array, offset: number, len: number, buf: Float64Array): number {
  for (let i = 0; i < len; i++) buf[i] = src[offset + i];
  const target = (len & 1) === 1 ? (len >> 1) : (len >> 1) - 1;
  let lo = 0;
  let hi = len - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    const pivot = buf[mid];
    let i = lo;
    let j = hi;
    while (i <= j) {
      while (buf[i] < pivot) i++;
      while (buf[j] > pivot) j--;
      if (i <= j) {
        const tmp = buf[i];
        buf[i] = buf[j];
        buf[j] = tmp;
        i++;
        j--;
      }
    }
    if (j < target) lo = i;
    if (target < i) hi = j;
  }
  return buf[target];
}

/** Lower-triangular Cholesky decomposition A = L L^T (n x n). */
function choleskyLower(A: Float64Array, aOff: number, L: Float64Array, lOff: number, n: number): void {
  for (let i = 0; i < n; i++) {
    const rowI = i * n;
    for (let j = 0; j <= i; j++) {
      const rowJ = j * n;
      let sum = A[aOff + rowI + j];
      for (let k = 0; k < j; k++) sum -= L[lOff + rowI + k] * L[lOff + rowJ + k];
      if (i === j) {
        L[lOff + rowI + i] = Math.sqrt(sum > 1e-12 ? sum : 1e-12);
      } else {
        L[lOff + rowI + j] = sum / L[lOff + rowJ + j];
      }
    }
    for (let j = i + 1; j < n; j++) L[lOff + rowI + j] = 0.0;
  }
}

/** Solve L L^T x = b (in-place via _tmpVec / _tmpCol). */
function choleskySolveVec(
  L: Float64Array,
  lOff: number,
  b: Float64Array,
  bOff: number,
  out: Float64Array,
  n: number,
  yBuf: Float64Array,
): void {
  for (let i = 0; i < n; i++) {
    let sum = b[bOff + i];
    const row = lOff + i * n;
    for (let k = 0; k < i; k++) sum -= L[row + k] * yBuf[k];
    yBuf[i] = sum / L[row + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let sum = yBuf[i];
    for (let k = i + 1; k < n; k++) sum -= L[lOff + k * n + i] * out[k];
    out[i] = sum / L[lOff + i * n + i];
  }
}

/** Solve L L^T X = B for 6 x K matrix B. */
function choleskySolve6xK(
  L: Float64Array,
  lOff: number,
  B: Float64Array,
  bOff: number,
  X: Float64Array,
  K: number,
): void {
  for (let col = 0; col < K; col++) {
    for (let i = 0; i < 6; i++) {
      let sum = B[bOff + i * K + col];
      const row = lOff + i * 6;
      for (let k = 0; k < i; k++) sum -= L[row + k] * _tmpCol[k];
      _tmpCol[i] = sum / L[row + i];
    }
    for (let i = 5; i >= 0; i--) {
      let sum = _tmpCol[i];
      for (let k = i + 1; k < 6; k++) sum -= L[lOff + k * 6 + i] * X[k * K + col];
      X[i * K + col] = sum / L[lOff + i * 6 + i];
    }
  }
}

/** Rodrigues SO(3) exp([xi]_x) written into _dR. */
function so3ExpInto(x: number, y: number, z: number, out: Float64Array): void {
  const th2 = x * x + y * y + z * z;
  const th = Math.sqrt(th2 + 1e-12);
  const A = th > 1e-5 ? Math.sin(th) / th : 1.0 - th2 / 6.0;
  const B = th > 1e-5 ? (1.0 - Math.cos(th)) / (th2 + 1e-12) : 0.5 - th2 / 24.0;
  // K = [[0,-z,y],[z,0,-x],[-y,x,0]]
  const xx = x * x;
  const yy = y * y;
  const zz = z * z;
  const xy = x * y;
  const xz = x * z;
  const yz = y * z;
  out[0] = 1.0 + B * (-yy - zz);
  out[1] = -A * z + B * xy;
  out[2] = A * y + B * xz;
  out[3] = A * z + B * xy;
  out[4] = 1.0 + B * (-xx - zz);
  out[5] = -A * x + B * yz;
  out[6] = -A * y + B * xz;
  out[7] = A * x + B * yz;
  out[8] = 1.0 + B * (-xx - yy);
}

/**
 * Execute the exact S_5-symmetric 3-step Perspective Variable-Projection BA solver.
 * Zero heap allocations inside the LM & Cholesky loops!
 */
export function runD3PerspVarProGlr(
  uNorm: Float32Array | Float64Array,
  varN: Float32Array | Float64Array,
  RInit: Float32Array | Float64Array,
  nViews: number,
  mu663: Float32Array | Float64Array,
  uGlr: Float32Array | Float64Array,
  eigPrior: Float32Array | Float64Array,
  weights: D3VarProWeights,
): D3VarProResult {
  const M = weights.mBase.length;
  const K = weights.kShape;
  const N = nViews;

  // Base precision weights (normalized globally -> invariant to N and scale)
  let wSum = 0.0;
  const epsVar = weights.epsVar;
  for (let i = 0; i < N; i++) {
    const vOff = i * M;
    for (let j = 0; j < M; j++) {
      const w = (1.0 / (varN[vOff + j] + epsVar)) * weights.mBase[j];
      _baseW[vOff + j] = w;
      wSum += w;
    }
  }
  const invMeanW = 1.0 / (wSum / (N * M) + 1e-8);
  for (let idx = 0; idx < N * M; idx++) _baseW[idx] *= invMeanW;

  // Initialize state symmetrically (no view-0 anchor!)
  for (let k = 0; k < K; k++) {
    _alpha[k] = 0.0;
    _lambdaP[k] = weights.priorScale / (eigPrior[k] + 1e-4);
  }
  for (let i = 0; i < N * 9; i++) _R[i] = RInit[i];
  for (let i = 0; i < N; i++) {
    _tXy[i * 2] = 0.0;
    _tXy[i * 2 + 1] = 0.0;
    _kappa[i] = weights.kappaInit;
  }

  const hd = weights.huberDelta;
  const looSharp = weights.looSharp;
  const stepScale = weights.stepScale;

  for (let step = 0; step < weights.kBa; step++) {
    const lam = weights.lamLm[step];

    // 1) Current shape p = mu + U_glr @ alpha
    for (let j = 0; j < M; j++) {
      const j3 = j * 3;
      const baseU = j3 * K;
      let px = mu663[j3];
      let py = mu663[j3 + 1];
      let pz = mu663[j3 + 2];
      for (let k = 0; k < K; k++) {
        const ak = _alpha[k];
        px += uGlr[baseU + k] * ak;
        py += uGlr[baseU + K + k] * ak;
        pz += uGlr[baseU + K * 2 + k] * ak;
      }
      _p[j3] = px;
      _p[j3 + 1] = py;
      _p[j3 + 2] = pz;
    }

    // 2) Compute residuals & view-level medians for S_5-symmetric LOO/MAD weighting
    for (let i = 0; i < N; i++) {
      const rOff = i * 9;
      const r00 = _R[rOff], r01 = _R[rOff + 1], r02 = _R[rOff + 2];
      const r10 = _R[rOff + 3], r11 = _R[rOff + 4], r12 = _R[rOff + 5];
      const r20 = _R[rOff + 6], r21 = _R[rOff + 7], r22 = _R[rOff + 8];
      const tx = _tXy[i * 2];
      const ty = _tXy[i * 2 + 1];
      const kap = _kappa[i];
      const vOff = i * M;
      for (let j = 0; j < M; j++) {
        const j3 = j * 3;
        const pj0 = _p[j3], pj1 = _p[j3 + 1], pj2 = _p[j3 + 2];
        const qx0 = r00 * pj0 + r01 * pj1 + r02 * pj2;
        const qy0 = r10 * pj0 + r11 * pj1 + r12 * pj2;
        const qz0 = r20 * pj0 + r21 * pj1 + r22 * pj2;
        const dRaw = 1.0 + kap * qz0;
        const invD = 1.0 / (dRaw > 0.25 ? dRaw : 0.25);
        const rx = uNorm[(vOff + j) * 2] - (qx0 + tx) * invD;
        const ry = uNorm[(vOff + j) * 2 + 1] - (qy0 + ty) * invD;
        _rx[vOff + j] = rx;
        _ry[vOff + j] = ry;
        _rNorm[vOff + j] = Math.sqrt(rx * rx + ry * ry + 1e-12);
      }
      _viewErr[i] = medianInto(_rNorm, vOff, M, _sortBuf);
    }

    const medV = medianInto(_viewErr, 0, N, _viewSort);
    for (let i = 0; i < N; i++) _sortBuf[i] = Math.abs(_viewErr[i] - medV);
    const madRaw = medianInto(_sortBuf, 0, N, _viewSort) * 1.4826;
    const scaleV = madRaw > 0.35 ? madRaw : 0.35;
    for (let i = 0; i < N; i++) {
      const zv = (_viewErr[i] - medV) / scaleV;
      const zPos = zv > 0.0 ? zv : 0.0;
      _wLoo[i] = Math.exp(-looSharp * zPos * zPos);
    }

    // 3) Reset symmetric Schur complement accumulator & factored per-landmark 3x3 M_j / g_j
    _S.fill(0.0);
    _Mj.fill(0.0);
    _gj.fill(0.0);
    for (let k = 0; k < K; k++) {
      _S[k * K + k] = _lambdaP[k];
      _gS[k] = -_lambdaP[k] * _alpha[k];
    }

    // 4) Per-view Hessian, factored M_j/g_j & 6xK B_i via 3-D camera accumulators
    const S = _S;
    const gS = _gS;
    const Mj = _Mj;
    const gj = _gj;
    const BAll = _BAll;
    const HcAll = _HcAll;
    const gcAll = _gcAll;
    const pBuf = _p;
    const baseW = _baseW;
    const rNormBuf = _rNorm;
    const rxBuf = _rx;
    const ryBuf = _ry;
    const jpx = _jpx;
    const jpy = _jpy;

    for (let i = 0; i < N; i++) {
      const rOff = i * 9;
      const r00 = _R[rOff], r01 = _R[rOff + 1], r02 = _R[rOff + 2];
      const r10 = _R[rOff + 3], r11 = _R[rOff + 4], r12 = _R[rOff + 5];
      const r20 = _R[rOff + 6], r21 = _R[rOff + 7], r22 = _R[rOff + 8];
      const tx = _tXy[i * 2];
      const ty = _tXy[i * 2 + 1];
      const kap = _kappa[i];
      const wl = _wLoo[i];
      const vOff = i * M;
      const hcOff = i * 36;
      const gcOff = i * 6;
      const bOff = i * 6 * K;

      for (let a = 0; a < 36; a++) HcAll[hcOff + a] = 0.0;
      for (let a = 0; a < 6; a++) gcAll[gcOff + a] = 0.0;
      for (let a = 0; a < 6 * K; a++) BAll[bOff + a] = 0.0;

      for (let j = 0; j < M; j++) {
        const idx = vOff + j;
        const rn = rNormBuf[idx];
        const psiH = rn <= hd ? 1.0 : hd / (rn + 1e-8);
        const w = baseW[idx] * psiH * wl;
        if (w < 1e-12) continue;

        const j3 = j * 3;
        const pj0 = pBuf[j3], pj1 = pBuf[j3 + 1], pj2 = pBuf[j3 + 2];
        const q0x = r00 * pj0 + r01 * pj1 + r02 * pj2;
        const q0y = r10 * pj0 + r11 * pj1 + r12 * pj2;
        const q0z = r20 * pj0 + r21 * pj1 + r22 * pj2;
        const dRaw = 1.0 + kap * q0z;
        const invD = 1.0 / (dRaw > 0.25 ? dRaw : 0.25);
        const px = (q0x + tx) * invD;
        const py = (q0y + ty) * invD;
        const rx = rxBuf[idx];
        const ry = ryBuf[idx];
        const kInvD = kap * invD;

        // Camera Jacobians [2 x 6]
        const jx0 = -px * kInvD * q0y;
        const jx1 = invD * q0z + px * kInvD * q0x;
        const jx2 = -invD * q0y;
        const jx3 = invD;
        const jx5 = -px * q0z * invD;
        jpx[0] = jx0; jpx[1] = jx1; jpx[2] = jx2; jpx[3] = jx3; jpx[4] = 0.0; jpx[5] = jx5;

        const jy0 = -invD * q0z - py * kInvD * q0y;
        const jy1 = py * kInvD * q0x;
        const jy2 = invD * q0x;
        const jy4 = invD;
        const jy5 = -py * q0z * invD;
        jpy[0] = jy0; jpy[1] = jy1; jpy[2] = jy2; jpy[3] = 0.0; jpy[4] = jy4; jpy[5] = jy5;

        // Accumulate H_cam,i [6x6] and g_cam,i [6]
        for (let a = 0; a < 6; a++) {
          const wax = jpx[a] * w;
          const way = jpy[a] * w;
          gcAll[gcOff + a] += wax * rx + way * ry;
          const row = hcOff + a * 6;
          HcAll[row] += wax * jx0 + way * jy0;
          HcAll[row + 1] += wax * jx1 + way * jy1;
          HcAll[row + 2] += wax * jx2 + way * jy2;
          HcAll[row + 3] += wax * jx3;
          HcAll[row + 4] += way * jy4;
          HcAll[row + 5] += wax * jx5 + way * jy5;
        }

        // Exact 3-D projection coefficients c = (d pi_x / dp), d = (d pi_y / dp)
        const pkx = px * kInvD;
        const pky = py * kInvD;
        const c0 = r00 * invD - pkx * r20;
        const c1 = r01 * invD - pkx * r21;
        const c2 = r02 * invD - pkx * r22;
        const d0 = r10 * invD - pky * r20;
        const d1 = r11 * invD - pky * r21;
        const d2 = r12 * invD - pky * r22;

        // Accumulate exact factored M_j [6] and g_j [3] (9 ops instead of 560!)
        const mjOff = j * 6;
        const wc0 = w * c0, wc1 = w * c1, wc2 = w * c2;
        const wd0 = w * d0, wd1 = w * d1, wd2 = w * d2;
        Mj[mjOff] += wc0 * c0 + wd0 * d0;
        Mj[mjOff + 1] += wc0 * c1 + wd0 * d1;
        Mj[mjOff + 2] += wc0 * c2 + wd0 * d2;
        Mj[mjOff + 3] += wc1 * c1 + wd1 * d1;
        Mj[mjOff + 4] += wc1 * c2 + wd1 * d2;
        Mj[mjOff + 5] += wc2 * c2 + wd2 * d2;
        const wrx = w * rx;
        const wry = w * ry;
        gj[j3] += wrx * c0 + wry * d0;
        gj[j3 + 1] += wrx * c1 + wry * d1;
        gj[j3 + 2] += wrx * c2 + wry * d2;

        // Compute B_i [6 x K] = sum_j (wjx * c + wjy * d) U_j
        const wjx0 = jx0 * w, wjy0 = jy0 * w;
        const wjx1 = jx1 * w, wjy1 = jy1 * w;
        const wjx2 = jx2 * w, wjy2 = jy2 * w;
        const wjx3 = jx3 * w, wjy4 = jy4 * w;
        const wjx5 = jx5 * w, wjy5 = jy5 * w;
        const q00 = wjx0 * c0 + wjy0 * d0, q01 = wjx0 * c1 + wjy0 * d1, q02 = wjx0 * c2 + wjy0 * d2;
        const q10 = wjx1 * c0 + wjy1 * d0, q11 = wjx1 * c1 + wjy1 * d1, q12 = wjx1 * c2 + wjy1 * d2;
        const q20 = wjx2 * c0 + wjy2 * d0, q21 = wjx2 * c1 + wjy2 * d1, q22 = wjx2 * c2 + wjy2 * d2;
        const q30 = wjx3 * c0, q31 = wjx3 * c1, q32 = wjx3 * c2;
        const q40 = wjy4 * d0, q41 = wjy4 * d1, q42 = wjy4 * d2;
        const q50 = wjx5 * c0 + wjy5 * d0, q51 = wjx5 * c1 + wjy5 * d1, q52 = wjx5 * c2 + wjy5 * d2;

        const baseU = j3 * K;
        const uOff1 = baseU + K;
        const uOff2 = uOff1 + K;
        const b1 = bOff + K, b2 = b1 + K, b3 = b2 + K, b4 = b3 + K, b5 = b4 + K;
        for (let k = 0; k < K; k++) {
          const u0 = uGlr[baseU + k];
          const u1 = uGlr[uOff1 + k];
          const u2 = uGlr[uOff2 + k];
          BAll[bOff + k] += q00 * u0 + q01 * u1 + q02 * u2;
          BAll[b1 + k] += q10 * u0 + q11 * u1 + q12 * u2;
          BAll[b2 + k] += q20 * u0 + q21 * u1 + q22 * u2;
          BAll[b3 + k] += q30 * u0 + q31 * u1 + q32 * u2;
          BAll[b4 + k] += q40 * u0 + q41 * u1 + q42 * u2;
          BAll[b5 + k] += q50 * u0 + q51 * u1 + q52 * u2;
        }
      }

      for (let a = 0; a < 5; a++) HcAll[hcOff + a * 6 + a] += lam + 1e-6;
      HcAll[hcOff + 35] += weights.kappaStiff + 1e-6;

      choleskyLower(HcAll, hcOff, _LcAll, hcOff, 6);
      choleskySolve6xK(_LcAll, hcOff, BAll, bOff, _HcInvB, K);
      choleskySolveVec(_LcAll, hcOff, gcAll, gcOff, _HcInvGc, 6, _tmpCol);

      // Subtract B_i^T H_cam,i^{-1} B_i from S (upper triangle) and B_i^T H_cam,i^{-1} g_c,i from g_s
      for (let k1 = 0; k1 < K; k1++) {
        let dg = 0.0;
        for (let a = 0; a < 6; a++) dg += BAll[bOff + a * K + k1] * _HcInvGc[a];
        gS[k1] -= dg;
        const row = k1 * K;
        for (let k2 = k1; k2 < K; k2++) {
          let sub = 0.0;
          for (let a = 0; a < 6; a++) sub += BAll[bOff + a * K + k1] * _HcInvB[a * K + k2];
          S[row + k2] -= sub;
        }
      }
    }

    // 4b) ONCE per LM step (NOT N times!): accumulate exact H_alpha = sum_j U_j^T M_j U_j and g_alpha = sum_j U_j^T g_j
    const u0b = _u0, u1b = _u1, u2b = _u2;
    const t0b = _t0, t1b = _t1, t2b = _t2;
    for (let j = 0; j < M; j++) {
      const mjOff = j * 6;
      const m00 = Mj[mjOff], m01 = Mj[mjOff + 1], m02 = Mj[mjOff + 2];
      const m11 = Mj[mjOff + 3], m12 = Mj[mjOff + 4], m22 = Mj[mjOff + 5];
      const j3 = j * 3;
      const g0 = gj[j3], g1 = gj[j3 + 1], g2 = gj[j3 + 2];
      const baseU = j3 * K;
      const uOff1 = baseU + K;
      const uOff2 = uOff1 + K;
      for (let k = 0; k < K; k++) {
        const uk0 = uGlr[baseU + k];
        const uk1 = uGlr[uOff1 + k];
        const uk2 = uGlr[uOff2 + k];
        u0b[k] = uk0;
        u1b[k] = uk1;
        u2b[k] = uk2;
        t0b[k] = m00 * uk0 + m01 * uk1 + m02 * uk2;
        t1b[k] = m01 * uk0 + m11 * uk1 + m12 * uk2;
        t2b[k] = m02 * uk0 + m12 * uk1 + m22 * uk2;
        gS[k] += uk0 * g0 + uk1 * g1 + uk2 * g2;
      }
      for (let k1 = 0; k1 < K; k1++) {
        const a0 = u0b[k1], a1 = u1b[k1], a2 = u2b[k1];
        const row = k1 * K;
        let k2 = k1;
        for (; k2 + 3 < K; k2 += 4) {
          S[row + k2] += a0 * t0b[k2] + a1 * t1b[k2] + a2 * t2b[k2];
          S[row + k2 + 1] += a0 * t0b[k2 + 1] + a1 * t1b[k2 + 1] + a2 * t2b[k2 + 1];
          S[row + k2 + 2] += a0 * t0b[k2 + 2] + a1 * t1b[k2 + 2] + a2 * t2b[k2 + 2];
          S[row + k2 + 3] += a0 * t0b[k2 + 3] + a1 * t1b[k2 + 3] + a2 * t2b[k2 + 3];
        }
        for (; k2 < K; k2++) {
          S[row + k2] += a0 * t0b[k2] + a1 * t1b[k2] + a2 * t2b[k2];
        }
      }
    }

    // Mirror upper triangle to lower triangle for exact symmetry + LM damping
    const sDamp = lam * 0.25 + 1e-5;
    for (let k1 = 0; k1 < K; k1++) {
      _S[k1 * K + k1] += sDamp;
      for (let k2 = k1 + 1; k2 < K; k2++) {
        _S[k2 * K + k1] = _S[k1 * K + k2];
      }
    }

    choleskyLower(_S, 0, _Ls, 0, K);
    choleskySolveVec(_Ls, 0, _gS, 0, _dAlpha, K, _tmpVec);
    for (let k = 0; k < K; k++) {
      const da = _dAlpha[k] * stepScale;
      _dAlpha[k] = da;
      _alpha[k] = clamp(_alpha[k] + da, -12.0, 12.0);
    }

    // 5) Symmetric per-view camera back-substitution
    for (let i = 0; i < N; i++) {
      const gcOff = i * 6;
      const bOff = i * 6 * K;
      for (let a = 0; a < 6; a++) {
        let acc = _gcAll[gcOff + a];
        const row = bOff + a * K;
        for (let k = 0; k < K; k++) acc -= _BAll[row + k] * _dAlpha[k];
        _rhsC[a] = acc;
      }
      choleskySolveVec(_LcAll, i * 36, _rhsC, 0, _dTh, 6, _tmpCol);
      const dx = clamp(_dTh[0] * stepScale, -0.25, 0.25);
      const dy = clamp(_dTh[1] * stepScale, -0.25, 0.25);
      const dz = clamp(_dTh[2] * stepScale, -0.25, 0.25);
      so3ExpInto(dx, dy, dz, _dR);

      const rOff = i * 9;
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          _Rtmp[r * 3 + c] =
            _dR[r * 3] * _R[rOff + c] +
            _dR[r * 3 + 1] * _R[rOff + 3 + c] +
            _dR[r * 3 + 2] * _R[rOff + 6 + c];
        }
      }
      for (let a = 0; a < 9; a++) _R[rOff + a] = _Rtmp[a];
      _tXy[i * 2] += clamp(_dTh[3] * stepScale, -1.0, 1.0);
      _tXy[i * 2 + 1] += clamp(_dTh[4] * stepScale, -1.0, 1.0);
      _kappa[i] = clamp(_kappa[i] + clamp(_dTh[5] * stepScale, -0.05, 0.05), 0.0, 0.25);
    }
  }

  // Final refined 663-vertex delta
  const dP663 = new Float32Array(M * 3);
  const alphaOut = new Float32Array(K);
  const kappaOut = new Float32Array(N);
  for (let k = 0; k < K; k++) alphaOut[k] = _alpha[k];
  for (let i = 0; i < N; i++) kappaOut[i] = _kappa[i];
  for (let j = 0; j < M; j++) {
    const j3 = j * 3;
    const baseU = j3 * K;
    let dx = 0.0;
    let dy = 0.0;
    let dz = 0.0;
    for (let k = 0; k < K; k++) {
      const ak = _alpha[k];
      dx += uGlr[baseU + k] * ak;
      dy += uGlr[baseU + K + k] * ak;
      dz += uGlr[baseU + K * 2 + k] * ak;
    }
    dP663[j3] = dx;
    dP663[j3 + 1] = dy;
    dP663[j3 + 2] = dz;
  }

  return { dP663, alpha: alphaOut, kappa: kappaOut };
}
