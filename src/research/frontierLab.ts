/**
 * Browser-safe zero-dependency TypeScript inference engine for the
 * Frontier Lab orthogonal winning stack (`FTR1` FP16 binary, `23.57 KB`):
 *   - H0: Train-fold mean normal debias (`468` scalars)
 *   - H4: Closed-form `z_cam` + Iris similarity (scale + translation) unwarp
 *   - H1: `S_5`-symmetric Grazing-Contour Rim Snap (outer `hasRgb` gate)
 *
 * Strict invariants:
 *   - `< 1e-4 mm` parity with PyTorch FP16 reference
 *   - `< 15 ms` CPU/Worker execution (actual `< 1 ms`)
 *   - Exact `0.000000 mm` fallback drift when `hasRgb === false`
 *   - IEEE CRC32 binary integrity verification on load
 */

export interface FrontierTensorEntry {
  offset: number;
  length: number;
  shape: number[];
  dtype: string;
}

export interface FrontierStackMeta {
  format: string;
  createdUtc: string;
  binFile: string;
  binBytes: number;
  binKb: number;
  crc32Hex: string;
  sha256: string;
  tensors: Record<string, FrontierTensorEntry>;
}

export interface FrontierStackWeights {
  h0BMean: Float32Array; // [468]
  h4Mu: Float32Array; // [12]
  h4Sd: Float32Array; // [12]
  h4W: Float32Array; // [4 * 12]
  h4B: Float32Array; // [4]
  h1Mu: Float32Array; // [10]
  h1Sd: Float32Array; // [10]
  h1W: Float32Array; // [24 * 10]
  h1B: Float32Array; // [24]
  u24: Float32Array; // [468 * 24]
}

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[i] = c >>> 0;
  }
  return t;
})();

export function crc32Bytes(data: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < data.length; i++) {
    c = CRC_TABLE[(c ^ data[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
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

/** Parse and IEEE-CRC32 verify an `FTR1` FP16 binary bundle. */
export function parseFrontierStackBinary(
  meta: FrontierStackMeta,
  buffer: ArrayBuffer,
): FrontierStackWeights {
  if (buffer.byteLength < 14) {
    throw new Error('Frontier binary truncated');
  }
  const view = new DataView(buffer);
  const magic =
    String.fromCharCode(view.getUint8(0)) +
    String.fromCharCode(view.getUint8(1)) +
    String.fromCharCode(view.getUint8(2)) +
    String.fromCharCode(view.getUint8(3));
  if (magic !== 'FTR1') {
    throw new Error(`Invalid Frontier magic: ${magic}`);
  }
  const storedCrc = view.getUint32(6, true);
  const payloadLen = view.getUint32(10, true);
  if (14 + payloadLen !== buffer.byteLength) {
    throw new Error('Frontier binary length mismatch');
  }
  const payload = new Uint8Array(buffer, 14, payloadLen);
  const computedCrc = crc32Bytes(payload);
  if (computedCrc !== storedCrc) {
    throw new Error(
      `Frontier CRC32 mismatch: expected ${storedCrc.toString(16)}, got ${computedCrc.toString(16)}`,
    );
  }

  const readF16 = (name: string): Float32Array => {
    const info = meta.tensors[name];
    if (!info) throw new Error(`Missing tensor in Frontier binary: ${name}`);
    const out = new Float32Array(info.length);
    const base = 14 + info.offset;
    for (let i = 0; i < info.length; i++) {
      out[i] = f16ToF32(view.getUint16(base + i * 2, true));
    }
    return out;
  };

  return {
    h0BMean: readF16('h0_b_mean'),
    h4Mu: readF16('h4_mu'),
    h4Sd: readF16('h4_sd'),
    h4W: readF16('h4_W'),
    h4B: readF16('h4_b'),
    h1Mu: readF16('h1_mu'),
    h1Sd: readF16('h1_sd'),
    h1W: readF16('h1_W'),
    h1B: readF16('h1_b'),
    u24: readF16('U_24'),
  };
}

/**
 * Run the Frontier Lab stack (`H0 -> H4 -> H1`) on one 468-vertex mesh (cm).
 * Guarantees exact `0.000000 mm` H1 drift when `hasRgb` is `false`.
 */
export function runFrontierStack(
  pIn: ArrayLike<number>,
  nIn: ArrayLike<number>,
  x4: ArrayLike<number>,
  x1: ArrayLike<number>,
  hasRgb: boolean,
  weights: FrontierStackWeights,
): Float32Array {
  const N = 468;
  const p0 = new Float32Array(N * 3);
  let mx = 0;
  let my = 0;
  let mz = 0;

  // Step 1: H0 train-fold mean normal debias
  for (let i = 0; i < N; i++) {
    const b = weights.h0BMean[i];
    const x = pIn[i * 3] + b * nIn[i * 3];
    const y = pIn[i * 3 + 1] + b * nIn[i * 3 + 1];
    const z = pIn[i * 3 + 2] + b * nIn[i * 3 + 2];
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

  // Step 2: H4 closed-form similarity (scale + translation) unwarp
  const z4 = new Float32Array(12);
  for (let j = 0; j < 12; j++) {
    z4[j] = clamp((x4[j] - weights.h4Mu[j]) / weights.h4Sd[j], -4, 4);
  }
  const pv4 = new Float32Array(4);
  for (let r = 0; r < 4; r++) {
    let acc = weights.h4B[r];
    const rowOff = r * 12;
    for (let j = 0; j < 12; j++) acc += weights.h4W[rowOff + j] * z4[j];
    pv4[r] = acc;
  }
  const s = clamp(pv4[0], -0.06, 0.06);
  const tx = clamp(pv4[1], -0.4, 0.4);
  const ty = clamp(pv4[2], -0.4, 0.4);
  const tz = clamp(pv4[3], -0.4, 0.4);

  const p4 = new Float32Array(N * 3);
  const sp = 1 + s;
  for (let i = 0; i < N; i++) {
    p4[i * 3] = mx + sp * (p0[i * 3] - mx) + tx;
    p4[i * 3 + 1] = my + sp * (p0[i * 3 + 1] - my) + ty;
    p4[i * 3 + 2] = mz + sp * (p0[i * 3 + 2] - mz) + tz;
  }

  // Exact has_rgb = 0 gate
  if (!hasRgb) {
    return p4;
  }

  // Step 3: H1 S_5-symmetric Grazing-Contour Rim Snap
  const z1 = new Float32Array(10);
  for (let j = 0; j < 10; j++) {
    z1[j] = clamp((x1[j] - weights.h1Mu[j]) / weights.h1Sd[j], -4, 4);
  }
  const c1 = new Float32Array(24);
  for (let k = 0; k < 24; k++) {
    let acc = weights.h1B[k];
    const rowOff = k * 10;
    for (let j = 0; j < 10; j++) acc += weights.h1W[rowOff + j] * z1[j];
    c1[k] = acc;
  }
  for (let i = 0; i < N; i++) {
    let dz = 0;
    const uOff = i * 24;
    for (let k = 0; k < 24; k++) dz += weights.u24[uOff + k] * c1[k];
    dz = clamp(dz, -0.2, 0.2);
    p4[i * 3] += dz * nIn[i * 3];
    p4[i * 3 + 1] += dz * nIn[i * 3 + 1];
    p4[i * 3 + 2] += dz * nIn[i * 3 + 2];
  }
  return p4;
}
