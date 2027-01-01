/**
 * Zero-dependency browser TypeScript inference for `FTR2` (`1.12 KB` FP16):
 *   - H0: Train-fold mean normal debias (468 scalars)
 *   - 4DMaja commercial-safe proportion prior deviations (alar/ICD, nlen/ICD)
 *   - H4: Closed-form `z_cam` + Iris similarity (scale + translation) unwarp
 *
 * Strict invariants:
 *   - `< 1e-4 mm` parity with PyTorch FP16 reference
 *   - `< 1 ms` CPU/Worker execution
 *   - Exact IEEE CRC32 integrity verification on load
 */
import { crc32Bytes, type FrontierTensorEntry } from './frontierLab';

export interface Ftr2Meta {
  format: string;
  createdUtc: string;
  binFile: string;
  binBytes: number;
  binKb: number;
  crc32Hex: string;
  sha256: string;
  tensors: Record<string, FrontierTensorEntry>;
}

export interface Ftr2Weights {
  h0BMean: Float32Array;
  taMu: Float32Array;
  taSd: Float32Array;
  taW: Float32Array; // [4 * 14]
  taB: Float32Array; // [4]
  m4Priors: Float32Array; // [2]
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

function dist3(p: Float32Array, a: number, b: number): number {
  return Math.hypot(
    p[a * 3] - p[b * 3],
    p[a * 3 + 1] - p[b * 3 + 1],
    p[a * 3 + 2] - p[b * 3 + 2],
  );
}

export function parseFtr2Binary(meta: Ftr2Meta, buffer: ArrayBuffer): Ftr2Weights {
  if (buffer.byteLength < 14) throw new Error('FTR2 binary truncated');
  const view = new DataView(buffer);
  const magic =
    String.fromCharCode(view.getUint8(0)) +
    String.fromCharCode(view.getUint8(1)) +
    String.fromCharCode(view.getUint8(2)) +
    String.fromCharCode(view.getUint8(3));
  if (magic !== 'FTR2') throw new Error(`Invalid FTR2 magic: ${magic}`);
  const storedCrc = view.getUint32(6, true);
  const payloadLen = view.getUint32(10, true);
  if (14 + payloadLen !== buffer.byteLength) throw new Error('FTR2 binary length mismatch');
  if (crc32Bytes(new Uint8Array(buffer, 14, payloadLen)) !== storedCrc) {
    throw new Error('FTR2 CRC32 mismatch');
  }
  const readF16 = (name: string): Float32Array => {
    const info = meta.tensors[name];
    if (!info) throw new Error(`Missing tensor in FTR2 binary: ${name}`);
    const out = new Float32Array(info.length);
    const base = 14 + info.offset;
    for (let i = 0; i < info.length; i++) out[i] = f16ToF32(view.getUint16(base + i * 2, true));
    return out;
  };
  return {
    h0BMean: readF16('h0_b_mean'),
    taMu: readF16('ta_mu'),
    taSd: readF16('ta_sd'),
    taW: readF16('ta_W'),
    taB: readF16('ta_b'),
    m4Priors: readF16('m4_priors'),
  };
}

export function runFtr2(
  pIn: ArrayLike<number>,
  nIn: ArrayLike<number>,
  x12: ArrayLike<number>,
  weights: Ftr2Weights,
): Float32Array {
  const N = 468;
  const p0 = new Float32Array(N * 3);
  let mx = 0;
  let my = 0;
  let mz = 0;
  for (let i = 0; i < N; i++) {
    const bm = weights.h0BMean[i];
    const x = pIn[i * 3] + bm * nIn[i * 3];
    const y = pIn[i * 3 + 1] + bm * nIn[i * 3 + 1];
    const z = pIn[i * 3 + 2] + bm * nIn[i * 3 + 2];
    p0[i * 3] = x;
    p0[i * 3 + 1] = y;
    p0[i * 3 + 2] = z;
    mx += x;
    my += y;
    mz += z;
  }
  mx /= N;
  my /= N;
  mz /= N;

  const alar = dist3(p0, 129, 358);
  const icd = Math.max(dist3(p0, 133, 362), 1e-4);
  const nlen = dist3(p0, 1, 168);

  const z = new Float32Array(14);
  for (let j = 0; j < 12; j++) {
    z[j] = clamp((x12[j] - weights.taMu[j]) / weights.taSd[j], -4, 4);
  }
  z[12] = clamp((alar / icd - weights.m4Priors[0] - weights.taMu[12]) / weights.taSd[12], -4, 4);
  z[13] = clamp((nlen / icd - weights.m4Priors[1] - weights.taMu[13]) / weights.taSd[13], -4, 4);

  const pv = new Float32Array(4);
  for (let r = 0; r < 4; r++) {
    let acc = weights.taB[r];
    const off = r * 14;
    for (let j = 0; j < 14; j++) acc += weights.taW[off + j] * z[j];
    pv[r] = acc;
  }
  const sp = 1 + clamp(pv[0], -0.06, 0.06);
  const tx = clamp(pv[1], -0.4, 0.4);
  const ty = clamp(pv[2], -0.4, 0.4);
  const tz = clamp(pv[3], -0.4, 0.4);

  const out = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    out[i * 3] = mx + sp * (p0[i * 3] - mx) + tx;
    out[i * 3 + 1] = my + sp * (p0[i * 3 + 1] - my) + ty;
    out[i * 3 + 2] = mz + sp * (p0[i * 3 + 2] - mz) + tz;
  }
  return out;
}
