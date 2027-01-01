/**
 * Zero-dependency, allocation-free TypeScript port of Mission D6:
 *   Analytic 3D Elastic Kelvinlet Nasal Sculptor (`D6KV`, `< 12 KB` FP16).
 *
 * Exact De Goes & James (2017) Regularized 3D Elastic Kelvinlet:
 *   - Poisson ratio `nu = 0.42`, multi-scale radii `eps in {4.5 mm, 9.0 mm}`
 *   - 9 canonical nasal anatomy anchors (`168, 6, 195, 1, 4, 19, 2, 129, 358`)
 *   - Smooth cosine window to EXACT `0.000000 mm` outside `32 mm` radius from nasal centroid
 *   - Binary `hasRgb` gate on oblique profile rim head (exact `0.000000 mm` fallback!)
 *   - IEEE CRC32 binary integrity check on load
 */
import { crc32Bytes, type FrontierTensorEntry } from './frontierLab';

export interface D6KelvinletMeta {
  format: string;
  version: number;
  createdUtc: string;
  binFile: string;
  binBytes: number;
  binKb: number;
  crc32Hex: string;
  poisson_nu: number;
  radii_cm: number[];
  win_inner_cm: number;
  win_outer_cm: number;
  n_anchors: number;
  anchor_idx: number[];
  rdf232_oof_whole_mm: number;
  rdf232_oof_nose_mm: number;
  dual_ref_flips: string;
  tensors: Record<string, FrontierTensorEntry>;
}

export interface D6KelvinletWeights {
  nu: number;
  radiiCm: number[];
  winInnerCm: number;
  winOuterCm: number;
  anchorIdx: Int32Array;
  anchorPos: Float32Array;
  geoMu: Float32Array;
  geoSd: Float32Array;
  rgbMu: Float32Array;
  rgbSd: Float32Array;
  geoFc1W: Float32Array;
  geoFc1B: Float32Array;
  geoFc2W: Float32Array;
  geoFc2B: Float32Array;
  rgbFcW: Float32Array;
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

function silu(x: number): number {
  return x / (1.0 + Math.exp(-x));
}

/** Parse and IEEE-CRC32 verify a `D6KV` FP16 binary bundle. */
export function parseD6KelvinletBinary(
  meta: D6KelvinletMeta,
  buffer: ArrayBuffer,
): D6KelvinletWeights {
  if (buffer.byteLength < 14) throw new Error('D6KV binary truncated');
  const view = new DataView(buffer);
  const magic =
    String.fromCharCode(view.getUint8(0)) +
    String.fromCharCode(view.getUint8(1)) +
    String.fromCharCode(view.getUint8(2)) +
    String.fromCharCode(view.getUint8(3));
  if (magic !== 'D6KV') throw new Error(`Invalid D6KV magic: ${magic}`);
  const storedCrc = view.getUint32(6, true);
  const payloadLen = view.getUint32(10, true);
  if (14 + payloadLen !== buffer.byteLength) throw new Error('D6KV binary length mismatch');
  if (crc32Bytes(new Uint8Array(buffer, 14, payloadLen)) !== storedCrc) {
    throw new Error('D6KV CRC32 mismatch');
  }

  const readF16 = (name: string): Float32Array => {
    const info = meta.tensors[name];
    if (!info) throw new Error(`Missing tensor in D6KV binary: ${name}`);
    const out = new Float32Array(info.length);
    const base = 14 + info.offset;
    for (let i = 0; i < info.length; i++) {
      out[i] = f16ToF32(view.getUint16(base + i * 2, true));
    }
    return out;
  };

  return {
    nu: meta.poisson_nu,
    radiiCm: meta.radii_cm,
    winInnerCm: meta.win_inner_cm,
    winOuterCm: meta.win_outer_cm,
    anchorIdx: new Int32Array(meta.anchor_idx),
    anchorPos: readF16('anchor_pos'),
    geoMu: readF16('geo_mu'),
    geoSd: readF16('geo_sd'),
    rgbMu: readF16('rgb_mu'),
    rgbSd: readF16('rgb_sd'),
    geoFc1W: readF16('geo_fc1.weight'),
    geoFc1B: readF16('geo_fc1.bias'),
    geoFc2W: readF16('geo_fc2.weight'),
    geoFc2B: readF16('geo_fc2.bias'),
    rgbFcW: readF16('rgb_fc.weight'),
  };
}

// Reusable scratch buffers (zero inner-loop allocations)
const _xg = new Float64Array(22);
const _xr = new Float64Array(4);
const _hid = new Float64Array(32);
const _forces = new Float64Array(18 * 3);

/**
 * Evaluate the closed-form regularized 3D elastic Kelvinlet nasal sculptor.
 * Guarantees exact `0.000000 mm` displacement outside `32 mm` radius from nasal centroid
 * and exact `0.000000 mm` RGB drift when `hasRgb` is `false`.
 */
export function runD6NasalKelvinlet(
  pIn: Float32Array,
  tmpl: Float32Array,
  xGeo: ArrayLike<number>,
  xRgb: ArrayLike<number>,
  hasRgb: boolean,
  weights: D6KelvinletWeights,
): Float32Array {
  const N = 468;
  const nAnc = weights.anchorIdx.length;

  // 1) Normalize inputs & run 22->32->54 geometric + binary-gated 4->54 RGB head
  for (let j = 0; j < 22; j++) {
    _xg[j] = clamp((xGeo[j] - weights.geoMu[j]) / weights.geoSd[j], -4.0, 4.0);
  }
  for (let h = 0; h < 32; h++) {
    let acc = weights.geoFc1B[h];
    const off = h * 22;
    for (let j = 0; j < 22; j++) acc += weights.geoFc1W[off + j] * _xg[j];
    _hid[h] = silu(acc);
  }
  if (hasRgb) {
    for (let j = 0; j < 4; j++) {
      _xr[j] = clamp((xRgb[j] - weights.rgbMu[j]) / weights.rgbSd[j], -4.0, 4.0);
    }
  }
  for (let o = 0; o < 54; o++) {
    let acc = weights.geoFc2B[o];
    const off = o * 32;
    for (let h = 0; h < 32; h++) acc += weights.geoFc2W[off + h] * _hid[h];
    if (hasRgb) {
      const rOff = o * 4;
      for (let j = 0; j < 4; j++) acc += weights.rgbFcW[rOff + j] * _xr[j];
    }
    _forces[o] = Math.tanh(acc) * 0.12;
  }

  // 2) Nasal anchor centroid for exact 32 mm cosine window
  let cx = 0.0;
  let cy = 0.0;
  let cz = 0.0;
  for (let a = 0; a < nAnc; a++) {
    const ai3 = weights.anchorIdx[a] * 3;
    cx += tmpl[ai3];
    cy += tmpl[ai3 + 1];
    cz += tmpl[ai3 + 2];
  }
  cx /= nAnc;
  cy /= nAnc;
  cz /= nAnc;

  const aCoef = 3.0 - 4.0 * weights.nu;
  const winIn = weights.winInnerCm;
  const winOut = weights.winOuterCm;
  const invSpan = 1.0 / (winOut - winIn);
  const eps0 = weights.radiiCm[0];
  const eps1 = weights.radiiCm[1];
  const eps0SqHalf = 0.5 * eps0 * eps0;
  const eps1SqHalf = 0.5 * eps1 * eps1;
  const invK0 = 1.0 / (aCoef / eps0 + 0.5 / eps0);
  const invK1 = 1.0 / (aCoef / eps1 + 0.5 / eps1);

  const out = new Float32Array(pIn);
  for (let v = 0; v < N; v++) {
    const v3 = v * 3;
    const vx = tmpl[v3];
    const vy = tmpl[v3 + 1];
    const vz = tmpl[v3 + 2];
    const dxC = vx - cx;
    const dyC = vy - cy;
    const dzC = vz - cz;
    const distC = Math.sqrt(dxC * dxC + dyC * dyC + dzC * dzC);
    if (distC >= winOut) continue; // EXACT 0.000000 mm outside 32 mm!

    const tW = clamp((distC - winIn) * invSpan, 0.0, 1.0);
    const win = 0.5 * (1.0 + Math.cos(Math.PI * tW));

    let ux = 0.0;
    let uy = 0.0;
    let uz = 0.0;
    for (let a = 0; a < nAnc; a++) {
      const ai3 = weights.anchorIdx[a] * 3;
      const rx = vx - tmpl[ai3];
      const ry = vy - tmpl[ai3 + 1];
      const rz = vz - tmpl[ai3 + 2];
      const r2 = rx * rx + ry * ry + rz * rz;

      // Scale 0 (4.5 mm)
      const re0 = Math.sqrt(r2 + eps0 * eps0);
      const re0_3 = re0 * re0 * re0;
      const invRe0_3 = (1.0 / re0_3) * invK0;
      const iso0 = (aCoef / re0 + eps0SqHalf / re0_3) * invK0;
      const f0 = a * 3;
      const fx0 = _forces[f0], fy0 = _forces[f0 + 1], fz0 = _forces[f0 + 2];
      const rd0 = (rx * fx0 + ry * fy0 + rz * fz0) * invRe0_3;
      ux += iso0 * fx0 + rd0 * rx;
      uy += iso0 * fy0 + rd0 * ry;
      uz += iso0 * fz0 + rd0 * rz;

      // Scale 1 (9.0 mm)
      const re1 = Math.sqrt(r2 + eps1 * eps1);
      const re1_3 = re1 * re1 * re1;
      const invRe1_3 = (1.0 / re1_3) * invK1;
      const iso1 = (aCoef / re1 + eps1SqHalf / re1_3) * invK1;
      const f1 = (9 + a) * 3;
      const fx1 = _forces[f1], fy1 = _forces[f1 + 1], fz1 = _forces[f1 + 2];
      const rd1 = (rx * fx1 + ry * fy1 + rz * fz1) * invRe1_3;
      ux += iso1 * fx1 + rd1 * rx;
      uy += iso1 * fy1 + rd1 * ry;
      uz += iso1 * fz1 + rd1 * rz;
    }

    out[v3] += ux * win;
    out[v3 + 1] += uy * win;
    out[v3 + 2] += uz * win;
  }
  return out;
}
