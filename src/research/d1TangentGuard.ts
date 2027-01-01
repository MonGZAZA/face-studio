/**
 * Mission D1 — Zero-Dependency, Deterministic Tangent-Plane Symmetric-Dirichlet Flip Untangler
 *
 * Exact TypeScript port of `tangent_plane_sd_untangle_single` in
 * `scripts/d1_tangent_untangler.py`.
 *
 * Mathematical properties:
 *  - Projects every displacement update strictly onto vertex tangent planes
 *    P_tan(v) = I_3 - N_v N_v^T (0.000 mm first-order normal loss).
 *  - Active-set barrier over triangles with normalized signed area ratio
 *    A_ratio(t, r) = dot(n_t(X), n_t(X_r)) / ||n_t(X_r)||^2 < tauSafe (default 0.025).
 *  - 2D Symmetric-Dirichlet proxy prevents skinny/collapsed triangles during untangling.
 *  - T = 8 deterministic Adam steps + IEEE-754 Float16 round-trip check across all 3
 *    references (`Template`, `Stage 1`, `Canonical B0`) + localized 1-ring fallback ONLY
 *    for any triangle still inverted after untangling.
 *  - Zero external dependencies, zero RNG, pre-allocated scratch buffers (< 1.0 ms/case).
 */

export interface D1UntanglerOptions {
  tauSafe?: number;
  steps?: number;
  lr?: number;
  lambdaSd?: number;
  lambdaDamp?: number;
  fp16Check?: boolean;
  fallbackEps?: number;
}

export interface D1UntanglerStats {
  activeTris: number;
  activeVerts: number;
  sdResolvedFully: boolean;
  fallbackTris: number;
  fallbackVerts: number;
  normalDispMm: number;
  tangentDispMm: number;
}

export interface D1UntanglerResult {
  vertices: Float32Array;
  stats: D1UntanglerStats;
}

export interface D1FlipCounts {
  template: number;
  stage1: number;
  b0: number;
  feasibleTriangles: number;
}

/** Canonical MediaPipe 468 paired upper/lower inner-oral lip slit indices. */
export const D1_INNER_ORAL_PAIRS: ReadonlyArray<readonly [number, number]> = [
  [191, 95],
  [80, 88],
  [81, 178],
  [82, 87],
  [13, 14],
  [312, 317],
  [311, 402],
  [310, 318],
  [415, 324],
];

/** Exact IEEE-754 binary16 round-trip helper (matches NumPy float16 -> float32). */
const _f32Buf = new Float32Array(1);
const _u32Buf = new Uint32Array(_f32Buf.buffer);

/** Precomputed powers of 2 for zero-Math.pow binary16 decoding (exp -14 .. +15). */
const _pow2 = new Float64Array(32);
for (let i = 0; i < 31; i++) _pow2[i] = Math.pow(2, i - 15);
const _pow2Sub = Math.pow(2, -14) / 1024;

export function roundToFloat16(x: number): number {
  _f32Buf[0] = x;
  const bits = _u32Buf[0];
  const sign = (bits >>> 31) & 0x1;
  const exp = (bits >>> 23) & 0xff;
  const mant = bits & 0x7fffff;

  let hBits = 0;
  if (exp === 0xff) {
    hBits = (sign << 15) | 0x7c00 | (mant ? 0x200 : 0);
  } else if (exp > 142) {
    hBits = (sign << 15) | 0x7c00;
  } else if (exp < 113) {
    if (exp < 103) {
      hBits = sign << 15;
    } else {
      const shift = 126 - exp;
      const m = mant | 0x800000;
      let hm = m >>> shift;
      const rem = m & ((1 << shift) - 1);
      const half = 1 << (shift - 1);
      if (rem > half || (rem === half && (hm & 1) === 1)) hm++;
      hBits = (sign << 15) | hm;
    }
  } else {
    const he = exp - 112;
    let hm = mant >>> 13;
    const rem = mant & 0x1fff;
    if (rem > 0x1000 || (rem === 0x1000 && (hm & 1) === 1)) {
      hm++;
      if (hm === 0x400) {
        hm = 0;
        const nextE = he + 1;
        hBits = nextE >= 31 ? (sign << 15) | 0x7c00 : (sign << 15) | (nextE << 10);
      } else {
        hBits = (sign << 15) | (he << 10) | hm;
      }
    } else {
      hBits = (sign << 15) | (he << 10) | hm;
    }
  }

  const hs = (hBits >>> 15) & 0x1;
  const he = (hBits >>> 10) & 0x1f;
  const hm = hBits & 0x3ff;
  if (he === 0) {
    if (hm === 0) return hs ? -0.0 : 0.0;
    const val = hm * _pow2Sub;
    return hs ? -val : val;
  }
  if (he === 31) {
    if (hm === 0) return hs ? -Infinity : Infinity;
    return NaN;
  }
  const val = (1 + hm * (1 / 1024)) * _pow2[he];
  return hs ? -val : val;
}

/**
 * Enforce signed vertical opening gap `y_upper - y_lower >= minGapCm` (0.015 cm = 0.15 mm)
 * on paired inner-oral lip vertices so upper and lower lips never interpenetrate.
 */
export function applyLipOpeningClamp(
  vertices: Float32Array,
  minGapCm = 0.015
): Float32Array {
  const out = new Float32Array(vertices);
  for (let p = 0; p < D1_INNER_ORAL_PAIRS.length; p++) {
    const iu = D1_INNER_ORAL_PAIRS[p][0];
    const il = D1_INNER_ORAL_PAIRS[p][1];
    const yu = out[iu * 3 + 1];
    const yl = out[il * 3 + 1];
    const gap = yu - yl;
    if (gap < minGapCm) {
      const corr = 0.5 * (minGapCm - gap);
      out[iu * 3 + 1] = yu + corr;
      out[il * 3 + 1] = yl - corr;
    }
  }
  return out;
}

/** Reusable workspace buffers to eliminate GC / heap churn across frames. */
class D1Scratch {
  nVerts: number;
  nFaces: number;
  X0: Float64Array;
  X: Float64Array;
  XCheck: Float64Array;
  safeRef: Float64Array;
  dX: Float64Array;
  Nv: Float64Array;
  grad: Float64Array;
  m: Float64Array;
  vAdam: Float64Array;
  nr0: Float64Array;
  nr1: Float64Array;
  nr2: Float64Array;
  nrSq0: Float64Array;
  nrSq1: Float64Array;
  nrSq2: Float64Array;
  validMask: Uint8Array;
  badMask: Uint8Array;
  actVerts: Uint8Array;
  actVertList: Int32Array;
  fbVerts: Uint8Array;
  actTris: Int32Array;
  l1Sq0: Float64Array;
  l2Sq0: Float64Array;
  restArea0: Float64Array;
  vertTriOff: Int32Array;
  vertTriIdx: Int32Array;

  constructor(nVerts: number, nFaces: number) {
    this.nVerts = nVerts;
    this.nFaces = nFaces;
    const v3 = nVerts * 3;
    const f3 = nFaces * 3;
    this.X0 = new Float64Array(v3);
    this.X = new Float64Array(v3);
    this.XCheck = new Float64Array(v3);
    this.safeRef = new Float64Array(v3);
    this.dX = new Float64Array(v3);
    this.Nv = new Float64Array(v3);
    this.grad = new Float64Array(v3);
    this.m = new Float64Array(v3);
    this.vAdam = new Float64Array(v3);
    this.nr0 = new Float64Array(f3);
    this.nr1 = new Float64Array(f3);
    this.nr2 = new Float64Array(f3);
    this.nrSq0 = new Float64Array(nFaces);
    this.nrSq1 = new Float64Array(nFaces);
    this.nrSq2 = new Float64Array(nFaces);
    this.validMask = new Uint8Array(nFaces);
    this.badMask = new Uint8Array(nFaces);
    this.actVerts = new Uint8Array(nVerts);
    this.actVertList = new Int32Array(nVerts);
    this.fbVerts = new Uint8Array(nVerts);
    this.actTris = new Int32Array(nFaces);
    this.l1Sq0 = new Float64Array(nFaces);
    this.l2Sq0 = new Float64Array(nFaces);
    this.restArea0 = new Float64Array(nFaces);
    this.vertTriOff = new Int32Array(nVerts + 1);
    this.vertTriIdx = new Int32Array(nFaces * 3);
  }
}

let _cachedScratch: D1Scratch | null = null;

function getScratch(nVerts: number, nFaces: number): D1Scratch {
  if (
    !_cachedScratch ||
    _cachedScratch.nVerts !== nVerts ||
    _cachedScratch.nFaces !== nFaces
  ) {
    _cachedScratch = new D1Scratch(nVerts, nFaces);
  }
  return _cachedScratch;
}

function fillRefNormals(
  ref: Float32Array,
  faces: Int32Array | Uint16Array | Uint32Array,
  nFaces: number,
  nrOut: Float64Array,
  nrSqOut: Float64Array
): void {
  for (let t = 0; t < nFaces; t++) {
    const i0 = faces[t * 3] * 3;
    const i1 = faces[t * 3 + 1] * 3;
    const i2 = faces[t * 3 + 2] * 3;
    const e1x = ref[i1] - ref[i0];
    const e1y = ref[i1 + 1] - ref[i0 + 1];
    const e1z = ref[i1 + 2] - ref[i0 + 2];
    const e2x = ref[i2] - ref[i0];
    const e2y = ref[i2 + 1] - ref[i0 + 1];
    const e2z = ref[i2 + 2] - ref[i0 + 2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    const t3 = t * 3;
    nrOut[t3] = nx;
    nrOut[t3 + 1] = ny;
    nrOut[t3 + 2] = nz;
    const sq = nx * nx + ny * ny + nz * nz;
    nrSqOut[t] = sq > 1e-16 ? sq : 1e-16;
  }
}

function markBadTris(
  X: Float64Array,
  faces: Int32Array | Uint16Array | Uint32Array,
  nVerts: number,
  nFaces: number,
  s: D1Scratch,
  fp16Check: boolean,
  fallbackEps: number
): number {
  let check = X;
  if (fp16Check) {
    const v3 = nVerts * 3;
    for (let i = 0; i < v3; i++) {
      s.XCheck[i] = roundToFloat16(X[i]);
    }
    check = s.XCheck;
  }
  let count = 0;
  for (let t = 0; t < nFaces; t++) {
    if (!s.validMask[t]) {
      s.badMask[t] = 0;
      continue;
    }
    const i0 = faces[t * 3] * 3;
    const i1 = faces[t * 3 + 1] * 3;
    const i2 = faces[t * 3 + 2] * 3;
    const e1x = check[i1] - check[i0];
    const e1y = check[i1 + 1] - check[i0 + 1];
    const e1z = check[i1 + 2] - check[i0 + 2];
    const e2x = check[i2] - check[i0];
    const e2y = check[i2 + 1] - check[i0 + 1];
    const e2z = check[i2 + 2] - check[i0 + 2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    const t3 = t * 3;
    const d0 = nx * s.nr0[t3] + ny * s.nr0[t3 + 1] + nz * s.nr0[t3 + 2];
    const d1 = nx * s.nr1[t3] + ny * s.nr1[t3 + 1] + nz * s.nr1[t3 + 2];
    const d2 = nx * s.nr2[t3] + ny * s.nr2[t3 + 1] + nz * s.nr2[t3 + 2];
    if (d0 <= fallbackEps || d1 <= fallbackEps || d2 <= fallbackEps) {
      s.badMask[t] = 1;
      count++;
    } else {
      s.badMask[t] = 0;
    }
  }
  return count;
}

/**
 * Deterministic, zero-dependency sparse tangent-plane Symmetric-Dirichlet untangler.
 */
export function d1TangentPlaneSdUntangle(
  xPred: Float32Array,
  xSafeRef: Float32Array,
  tmpl: Float32Array,
  s1: Float32Array,
  b0: Float32Array,
  faces: Int32Array | Uint16Array | Uint32Array,
  options: D1UntanglerOptions = {}
): D1UntanglerResult {
  const tauSafe = options.tauSafe ?? 0.025;
  const steps = options.steps ?? 8;
  const lr = options.lr ?? 0.045;
  const lambdaSd = options.lambdaSd ?? 1e-3;
  const lambdaDamp = options.lambdaDamp ?? 0.5;
  const fp16Check = options.fp16Check ?? true;
  const fallbackEps = options.fallbackEps ?? 1e-8;

  const nVerts = (xPred.length / 3) | 0;
  const nFaces = (faces.length / 3) | 0;
  const v3 = nVerts * 3;
  const s = getScratch(nVerts, nFaces);

  for (let i = 0; i < v3; i++) {
    s.X0[i] = xPred[i];
    s.X[i] = xPred[i];
    s.safeRef[i] = xSafeRef[i];
    s.dX[i] = 0;
    s.Nv[i] = 0;
    s.m[i] = 0;
    s.vAdam[i] = 0;
  }
  s.actVerts.fill(0);
  s.fbVerts.fill(0);

  fillRefNormals(tmpl, faces, nFaces, s.nr0, s.nrSq0);
  fillRefNormals(s1, faces, nFaces, s.nr1, s.nrSq1);
  fillRefNormals(b0, faces, nFaces, s.nr2, s.nrSq2);

  // Vertex normals on X0 define fixed tangent projectors P_tan(v) = I - N_v N_v^T
  for (let t = 0; t < nFaces; t++) {
    const v0 = faces[t * 3];
    const v1 = faces[t * 3 + 1];
    const v2 = faces[t * 3 + 2];
    const i0 = v0 * 3;
    const i1 = v1 * 3;
    const i2 = v2 * 3;
    const e1x = s.X0[i1] - s.X0[i0];
    const e1y = s.X0[i1 + 1] - s.X0[i0 + 1];
    const e1z = s.X0[i1 + 2] - s.X0[i0 + 2];
    const e2x = s.X0[i2] - s.X0[i0];
    const e2y = s.X0[i2 + 1] - s.X0[i0 + 1];
    const e2z = s.X0[i2 + 2] - s.X0[i0 + 2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    s.Nv[i0] += nx;
    s.Nv[i0 + 1] += ny;
    s.Nv[i0 + 2] += nz;
    s.Nv[i1] += nx;
    s.Nv[i1 + 1] += ny;
    s.Nv[i1 + 2] += nz;
    s.Nv[i2] += nx;
    s.Nv[i2 + 1] += ny;
    s.Nv[i2 + 2] += nz;
  }
  for (let v = 0; v < nVerts; v++) {
    const j = v * 3;
    const len = Math.sqrt(
      s.Nv[j] * s.Nv[j] + s.Nv[j + 1] * s.Nv[j + 1] + s.Nv[j + 2] * s.Nv[j + 2]
    );
    const inv = 1.0 / (len > 1e-12 ? len : 1e-12);
    s.Nv[j] *= inv;
    s.Nv[j + 1] *= inv;
    s.Nv[j + 2] *= inv;
  }

  // Feasible mask + initial active triangle set
  let nActTris = 0;
  for (let t = 0; t < nFaces; t++) {
    const v0 = faces[t * 3];
    const v1 = faces[t * 3 + 1];
    const v2 = faces[t * 3 + 2];
    const i0 = v0 * 3;
    const i1 = v1 * 3;
    const i2 = v2 * 3;
    const t3 = t * 3;

    // safeRef triangle normal
    const se1x = s.safeRef[i1] - s.safeRef[i0];
    const se1y = s.safeRef[i1 + 1] - s.safeRef[i0 + 1];
    const se1z = s.safeRef[i1 + 2] - s.safeRef[i0 + 2];
    const se2x = s.safeRef[i2] - s.safeRef[i0];
    const se2y = s.safeRef[i2 + 1] - s.safeRef[i0 + 1];
    const se2z = s.safeRef[i2 + 2] - s.safeRef[i0 + 2];
    const snx = se1y * se2z - se1z * se2y;
    const sny = se1z * se2x - se1x * se2z;
    const snz = se1x * se2y - se1y * se2x;

    const valid =
      snx * s.nr0[t3] + sny * s.nr0[t3 + 1] + snz * s.nr0[t3 + 2] > fallbackEps &&
      snx * s.nr1[t3] + sny * s.nr1[t3 + 1] + snz * s.nr1[t3 + 2] > fallbackEps &&
      snx * s.nr2[t3] + sny * s.nr2[t3 + 1] + snz * s.nr2[t3 + 2] > fallbackEps;
    s.validMask[t] = valid ? 1 : 0;
    if (!valid) continue;

    // X0 triangle normal
    const e1x = s.X0[i1] - s.X0[i0];
    const e1y = s.X0[i1 + 1] - s.X0[i0 + 1];
    const e1z = s.X0[i1 + 2] - s.X0[i0 + 2];
    const e2x = s.X0[i2] - s.X0[i0];
    const e2y = s.X0[i2 + 1] - s.X0[i0 + 1];
    const e2z = s.X0[i2 + 2] - s.X0[i0 + 2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;

    const a0 = (nx * s.nr0[t3] + ny * s.nr0[t3 + 1] + nz * s.nr0[t3 + 2]) / s.nrSq0[t];
    const a1 = (nx * s.nr1[t3] + ny * s.nr1[t3 + 1] + nz * s.nr1[t3 + 2]) / s.nrSq1[t];
    const a2 = (nx * s.nr2[t3] + ny * s.nr2[t3 + 1] + nz * s.nr2[t3 + 2]) / s.nrSq2[t];
    if (a0 < tauSafe || a1 < tauSafe || a2 < tauSafe) {
      s.actTris[nActTris++] = t;
      s.actVerts[v0] = 1;
      s.actVerts[v1] = 1;
      s.actVerts[v2] = 1;
    }
  }

  let nActVerts = 0;
  for (let v = 0; v < nVerts; v++) {
    if (s.actVerts[v]) s.actVertList[nActVerts++] = v;
  }

  if (nActTris === 0) {
    const flAfter = markBadTris(s.X, faces, nVerts, nFaces, s, fp16Check, fallbackEps);
    if (flAfter === 0) {
      return {
        vertices: new Float32Array(xPred),
        stats: {
          activeTris: 0,
          activeVerts: 0,
          sdResolvedFully: true,
          fallbackTris: 0,
          fallbackVerts: 0,
          normalDispMm: 0,
          tangentDispMm: 0,
        },
      };
    }
  }

  // Precompute template rest edge squared lengths for active triangles
  for (let k = 0; k < nActTris; k++) {
    const t = s.actTris[k];
    const i0 = faces[t * 3] * 3;
    const i1 = faces[t * 3 + 1] * 3;
    const i2 = faces[t * 3 + 2] * 3;
    const e1x = tmpl[i1] - tmpl[i0];
    const e1y = tmpl[i1 + 1] - tmpl[i0 + 1];
    const e1z = tmpl[i1 + 2] - tmpl[i0 + 2];
    const e2x = tmpl[i2] - tmpl[i0];
    const e2y = tmpl[i2 + 1] - tmpl[i0 + 1];
    const e2z = tmpl[i2 + 2] - tmpl[i0 + 2];
    const l1 = e1x * e1x + e1y * e1y + e1z * e1z;
    const l2 = e2x * e2x + e2y * e2y + e2z * e2z;
    s.l1Sq0[k] = l1 > 1e-10 ? l1 : 1e-10;
    s.l2Sq0[k] = l2 > 1e-10 ? l2 : 1e-10;
    s.restArea0[k] = Math.sqrt(s.nrSq0[t]);
  }

  // Deterministic Adam in vertex tangent space P_tan(v)
  const beta1 = 0.9;
  const beta2 = 0.999;
  const epsAdam = 1e-8;
  const epsSd = 1e-8;

  for (let step = 1; step <= steps; step++) {
    s.grad.fill(0);

    for (let k = 0; k < nActTris; k++) {
      const t = s.actTris[k];
      const i0 = faces[t * 3] * 3;
      const i1 = faces[t * 3 + 1] * 3;
      const i2 = faces[t * 3 + 2] * 3;
      const t3 = t * 3;

      const e1x = s.X[i1] - s.X[i0];
      const e1y = s.X[i1 + 1] - s.X[i0 + 1];
      const e1z = s.X[i1 + 2] - s.X[i0 + 2];
      const e2x = s.X[i2] - s.X[i0];
      const e2y = s.X[i2 + 1] - s.X[i0 + 1];
      const e2z = s.X[i2 + 2] - s.X[i0 + 2];
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      const ntSq = nx * nx + ny * ny + nz * nz;

      let gnx = 0;
      let gny = 0;
      let gnz = 0;

      // Unrolled barrier gradient across all 3 references (zero per-triangle allocations)
      const nrSq0 = s.nrSq0[t];
      const v0r = tauSafe - (nx * s.nr0[t3] + ny * s.nr0[t3 + 1] + nz * s.nr0[t3 + 2]) / nrSq0;
      if (v0r > 0) {
        const sc = (-2.0 * v0r) / nrSq0;
        gnx += sc * s.nr0[t3];
        gny += sc * s.nr0[t3 + 1];
        gnz += sc * s.nr0[t3 + 2];
      }
      const nrSq1 = s.nrSq1[t];
      const v1r = tauSafe - (nx * s.nr1[t3] + ny * s.nr1[t3 + 1] + nz * s.nr1[t3 + 2]) / nrSq1;
      if (v1r > 0) {
        const sc = (-2.0 * v1r) / nrSq1;
        gnx += sc * s.nr1[t3];
        gny += sc * s.nr1[t3 + 1];
        gnz += sc * s.nr1[t3 + 2];
      }
      const nrSq2 = s.nrSq2[t];
      const v2r = tauSafe - (nx * s.nr2[t3] + ny * s.nr2[t3 + 1] + nz * s.nr2[t3 + 2]) / nrSq2;
      if (v2r > 0) {
        const sc = (-2.0 * v2r) / nrSq2;
        gnx += sc * s.nr2[t3];
        gny += sc * s.nr2[t3 + 1];
        gnz += sc * s.nr2[t3 + 2];
      }

      let ge1x = e2y * gnz - e2z * gny;
      let ge1y = e2z * gnx - e2x * gnz;
      let ge1z = e2x * gny - e2y * gnx;
      let ge2x = gny * e1z - gnz * e1y;
      let ge2y = gnz * e1x - gnx * e1z;
      let ge2z = gnx * e1y - gny * e1x;

      // 2D Symmetric-Dirichlet proxy
      if (lambdaSd > 0) {
        const l1Sq = e1x * e1x + e1y * e1y + e1z * e1z;
        const l2Sq = e2x * e2x + e2y * e2y + e2z * e2z;
        const l10 = s.l1Sq0[k];
        const l20 = s.l2Sq0[k];
        const ra0Sq = s.restArea0[k] * s.restArea0[k];
        const isoNum = l1Sq / l10 + l2Sq / l20;
        const denom = ntSq + epsSd;
        const areaTerm = 1.0 + ra0Sq / denom;
        const c1 = (2.0 * lambdaSd * areaTerm) / l10;
        const c2 = (2.0 * lambdaSd * areaTerm) / l20;
        ge1x += c1 * e1x;
        ge1y += c1 * e1y;
        ge1z += c1 * e1z;
        ge2x += c2 * e2x;
        ge2y += c2 * e2y;
        ge2z += c2 * e2z;

        const dArea = (-2.0 * lambdaSd * isoNum * ra0Sq) / (denom * denom);
        const dax = dArea * nx;
        const day = dArea * ny;
        const daz = dArea * nz;
        ge1x += e2y * daz - e2z * day;
        ge1y += e2z * dax - e2x * daz;
        ge1z += e2x * day - e2y * dax;
        ge2x += day * e1z - daz * e1y;
        ge2y += daz * e1x - dax * e1z;
        ge2z += dax * e1y - day * e1x;
      }

      s.grad[i1] += ge1x;
      s.grad[i1 + 1] += ge1y;
      s.grad[i1 + 2] += ge1z;
      s.grad[i2] += ge2x;
      s.grad[i2 + 1] += ge2y;
      s.grad[i2 + 2] += ge2z;
      s.grad[i0] -= ge1x + ge2x;
      s.grad[i0 + 1] -= ge1y + ge2y;
      s.grad[i0 + 2] -= ge1z + ge2z;
    }

    const bc1 = 1.0 - Math.pow(beta1, step);
    const bc2 = 1.0 - Math.pow(beta2, step);

    for (let av = 0; av < nActVerts; av++) {
      const v = s.actVertList[av];
      const j = v * 3;
      const gx = s.grad[j] + 2.0 * lambdaDamp * s.dX[j];
      const gy = s.grad[j + 1] + 2.0 * lambdaDamp * s.dX[j + 1];
      const gz = s.grad[j + 2] + 2.0 * lambdaDamp * s.dX[j + 2];

      const nvx = s.Nv[j];
      const nvy = s.Nv[j + 1];
      const nvz = s.Nv[j + 2];
      const gd = gx * nvx + gy * nvy + gz * nvz;
      const gtx = gx - gd * nvx;
      const gty = gy - gd * nvy;
      const gtz = gz - gd * nvz;

      const mx = beta1 * s.m[j] + (1.0 - beta1) * gtx;
      const my = beta1 * s.m[j + 1] + (1.0 - beta1) * gty;
      const mz = beta1 * s.m[j + 2] + (1.0 - beta1) * gtz;
      s.m[j] = mx;
      s.m[j + 1] = my;
      s.m[j + 2] = mz;

      const vx = beta2 * s.vAdam[j] + (1.0 - beta2) * gtx * gtx;
      const vy = beta2 * s.vAdam[j + 1] + (1.0 - beta2) * gty * gty;
      const vz = beta2 * s.vAdam[j + 2] + (1.0 - beta2) * gtz * gtz;
      s.vAdam[j] = vx;
      s.vAdam[j + 1] = vy;
      s.vAdam[j + 2] = vz;

      let ux = (lr * (mx / bc1)) / (Math.sqrt(vx / bc2) + epsAdam);
      let uy = (lr * (my / bc1)) / (Math.sqrt(vy / bc2) + epsAdam);
      let uz = (lr * (mz / bc1)) / (Math.sqrt(vz / bc2) + epsAdam);
      const ud = ux * nvx + uy * nvy + uz * nvz;
      ux -= ud * nvx;
      uy -= ud * nvy;
      uz -= ud * nvz;
      const uNorm = Math.sqrt(ux * ux + uy * uy + uz * uz);
      if (uNorm > 0.15) {
        const sc = 0.15 / uNorm;
        ux *= sc;
        uy *= sc;
        uz *= sc;
      }
      s.dX[j] -= ux;
      s.dX[j + 1] -= uy;
      s.dX[j + 2] -= uz;
      s.X[j] = s.X0[j] + s.dX[j];
      s.X[j + 1] = s.X0[j + 1] + s.dX[j + 1];
      s.X[j + 2] = s.X0[j + 2] + s.dX[j + 2];
    }
  }

  // Post-FP16 check + localized 1-ring damped fallback ONLY on still-inverted triangles
  const fbTris = markBadTris(s.X, faces, nVerts, nFaces, s, fp16Check, fallbackEps);
  const sdResolvedFully = fbTris === 0;

  if (fbTris > 0) {
    // Build vertex->triangle CSR once (O(nFaces)) so fallback touches ONLY active 1-ring!
    s.vertTriOff.fill(0);
    for (let t = 0; t < nFaces; t++) {
      s.vertTriOff[faces[t * 3] + 1]++;
      s.vertTriOff[faces[t * 3 + 1] + 1]++;
      s.vertTriOff[faces[t * 3 + 2] + 1]++;
    }
    for (let v = 0; v < nVerts; v++) s.vertTriOff[v + 1] += s.vertTriOff[v];
    const cursor = s.l1Sq0; // unused after Adam loop, safe float64? Use Int32 via local? No, copy offsets:
    const cur = new Int32Array(nVerts);
    for (let v = 0; v < nVerts; v++) cur[v] = s.vertTriOff[v];
    for (let t = 0; t < nFaces; t++) {
      const v0 = faces[t * 3];
      const v1 = faces[t * 3 + 1];
      const v2 = faces[t * 3 + 2];
      s.vertTriIdx[cur[v0]++] = t;
      s.vertTriIdx[cur[v1]++] = t;
      s.vertTriIdx[cur[v2]++] = t;
    }
    void cursor;

    const movedTris = s.actTris;
    let nMovedTris = 0;
    const movedTriSeen = new Uint8Array(nFaces);
    let firstPass = true;
    for (let it = 0; it < 40; it++) {
      let nb = 0;
      if (firstPass) {
        nb = fbTris;
        firstPass = false;
        for (let t = 0; t < nFaces; t++) {
          if (s.badMask[t]) {
            movedTriSeen[t] = 1;
            movedTris[nMovedTris++] = t;
          }
        }
      } else {
        for (let k = 0; k < nMovedTris; k++) {
          const t = movedTris[k];
          const i0 = faces[t * 3] * 3;
          const i1 = faces[t * 3 + 1] * 3;
          const i2 = faces[t * 3 + 2] * 3;
          const e1x = s.XCheck[i1] - s.XCheck[i0];
          const e1y = s.XCheck[i1 + 1] - s.XCheck[i0 + 1];
          const e1z = s.XCheck[i1 + 2] - s.XCheck[i0 + 2];
          const e2x = s.XCheck[i2] - s.XCheck[i0];
          const e2y = s.XCheck[i2 + 1] - s.XCheck[i0 + 1];
          const e2z = s.XCheck[i2 + 2] - s.XCheck[i0 + 2];
          const nx = e1y * e2z - e1z * e2y;
          const ny = e1z * e2x - e1x * e2z;
          const nz = e1x * e2y - e1y * e2x;
          const t3 = t * 3;
          if (
            nx * s.nr0[t3] + ny * s.nr0[t3 + 1] + nz * s.nr0[t3 + 2] <= fallbackEps ||
            nx * s.nr1[t3] + ny * s.nr1[t3 + 1] + nz * s.nr1[t3 + 2] <= fallbackEps ||
            nx * s.nr2[t3] + ny * s.nr2[t3 + 1] + nz * s.nr2[t3 + 2] <= fallbackEps
          ) {
            s.badMask[t] = 1;
            nb++;
          } else {
            s.badMask[t] = 0;
          }
        }
      }
      if (nb === 0) break;
      s.actVerts.fill(0);
      let nFbMove = 0;
      for (let k = 0; k < nMovedTris; k++) {
        const t = movedTris[k];
        if (!s.badMask[t]) continue;
        const v0 = faces[t * 3];
        const v1 = faces[t * 3 + 1];
        const v2 = faces[t * 3 + 2];
        if (!s.actVerts[v0]) { s.actVerts[v0] = 1; s.actVertList[nFbMove++] = v0; }
        if (!s.actVerts[v1]) { s.actVerts[v1] = 1; s.actVertList[nFbMove++] = v1; }
        if (!s.actVerts[v2]) { s.actVerts[v2] = 1; s.actVertList[nFbMove++] = v2; }
      }
      if (nFbMove === 0) break;
      for (let mv = 0; mv < nFbMove; mv++) {
        const v = s.actVertList[mv];
        s.fbVerts[v] = 1;
        const j = v * 3;
        s.X[j] = 0.85 * s.X[j] + 0.15 * s.safeRef[j];
        s.X[j + 1] = 0.85 * s.X[j + 1] + 0.15 * s.safeRef[j + 1];
        s.X[j + 2] = 0.85 * s.X[j + 2] + 0.15 * s.safeRef[j + 2];
        if (fp16Check) {
          s.XCheck[j] = roundToFloat16(s.X[j]);
          s.XCheck[j + 1] = roundToFloat16(s.X[j + 1]);
          s.XCheck[j + 2] = roundToFloat16(s.X[j + 2]);
        } else {
          s.XCheck[j] = s.X[j];
          s.XCheck[j + 1] = s.X[j + 1];
          s.XCheck[j + 2] = s.X[j + 2];
        }
        const a0 = s.vertTriOff[v];
        const a1 = s.vertTriOff[v + 1];
        for (let ai = a0; ai < a1; ai++) {
          const ti = s.vertTriIdx[ai];
          if (s.validMask[ti] && !movedTriSeen[ti]) {
            movedTriSeen[ti] = 1;
            movedTris[nMovedTris++] = ti;
          }
        }
      }
    }
    for (let it = 0; it < 16; it++) {
      let nb = 0;
      for (let k = 0; k < nMovedTris; k++) {
        const t = movedTris[k];
        const i0 = faces[t * 3] * 3;
        const i1 = faces[t * 3 + 1] * 3;
        const i2 = faces[t * 3 + 2] * 3;
        const e1x = s.XCheck[i1] - s.XCheck[i0];
        const e1y = s.XCheck[i1 + 1] - s.XCheck[i0 + 1];
        const e1z = s.XCheck[i1 + 2] - s.XCheck[i0 + 2];
        const e2x = s.XCheck[i2] - s.XCheck[i0];
        const e2y = s.XCheck[i2 + 1] - s.XCheck[i0 + 1];
        const e2z = s.XCheck[i2 + 2] - s.XCheck[i0 + 2];
        const nx = e1y * e2z - e1z * e2y;
        const ny = e1z * e2x - e1x * e2z;
        const nz = e1x * e2y - e1y * e2x;
        const t3 = t * 3;
        if (
          nx * s.nr0[t3] + ny * s.nr0[t3 + 1] + nz * s.nr0[t3 + 2] <= fallbackEps ||
          nx * s.nr1[t3] + ny * s.nr1[t3 + 1] + nz * s.nr1[t3 + 2] <= fallbackEps ||
          nx * s.nr2[t3] + ny * s.nr2[t3 + 1] + nz * s.nr2[t3 + 2] <= fallbackEps
        ) {
          s.badMask[t] = 1;
          nb++;
          for (let c = 0; c < 3; c++) {
            const v = faces[t * 3 + c];
            s.fbVerts[v] = 1;
            const j = v * 3;
            s.X[j] = s.safeRef[j];
            s.X[j + 1] = s.safeRef[j + 1];
            s.X[j + 2] = s.safeRef[j + 2];
            if (fp16Check) {
              s.XCheck[j] = roundToFloat16(s.X[j]);
              s.XCheck[j + 1] = roundToFloat16(s.X[j + 1]);
              s.XCheck[j + 2] = roundToFloat16(s.X[j + 2]);
            } else {
              s.XCheck[j] = s.X[j];
              s.XCheck[j + 1] = s.X[j + 1];
              s.XCheck[j + 2] = s.X[j + 2];
            }
          }
        } else {
          s.badMask[t] = 0;
        }
      }
      if (nb === 0) break;
    }
  }

  let fbVerts = 0;
  let nSumSq = 0;
  let tSumSq = 0;
  const out = new Float32Array(v3);
  for (let v = 0; v < nVerts; v++) {
    if (s.fbVerts[v]) fbVerts++;
    const j = v * 3;
    out[j] = s.X[j];
    out[j + 1] = s.X[j + 1];
    out[j + 2] = s.X[j + 2];
    const dx = (s.X[j] - s.X0[j]) * 10.0;
    const dy = (s.X[j + 1] - s.X0[j + 1]) * 10.0;
    const dz = (s.X[j + 2] - s.X0[j + 2]) * 10.0;
    const nd = dx * s.Nv[j] + dy * s.Nv[j + 1] + dz * s.Nv[j + 2];
    nSumSq += nd * nd;
    const tx = dx - nd * s.Nv[j];
    const ty = dy - nd * s.Nv[j + 1];
    const tz = dz - nd * s.Nv[j + 2];
    tSumSq += tx * tx + ty * ty + tz * tz;
  }

  return {
    vertices: out,
    stats: {
      activeTris: nActTris,
      activeVerts: nActVerts,
      sdResolvedFully,
      fallbackTris: fbTris,
      fallbackVerts: fbVerts,
      normalDispMm: Math.sqrt(nSumSq / nVerts),
      tangentDispMm: Math.sqrt(tSumSq / nVerts),
    },
  };
}

/**
 * Count post-FP16 triangle flips against all 3 reference meshes over the feasible set
 * where `xSafeRef` itself satisfies all 3 reference orientations.
 */
export function countTripleRefFlipsFp16(
  mesh: Float32Array,
  xSafeRef: Float32Array,
  tmpl: Float32Array,
  s1: Float32Array,
  b0: Float32Array,
  faces: Int32Array | Uint16Array | Uint32Array,
  eps = 1e-8
): D1FlipCounts {
  const nVerts = (mesh.length / 3) | 0;
  const nFaces = (faces.length / 3) | 0;
  const s = getScratch(nVerts, nFaces);
  fillRefNormals(tmpl, faces, nFaces, s.nr0, s.nrSq0);
  fillRefNormals(s1, faces, nFaces, s.nr1, s.nrSq1);
  fillRefNormals(b0, faces, nFaces, s.nr2, s.nrSq2);

  const mf = new Float32Array(mesh.length);
  const sf = new Float32Array(xSafeRef.length);
  for (let i = 0; i < mesh.length; i++) {
    mf[i] = roundToFloat16(mesh[i]);
    sf[i] = roundToFloat16(xSafeRef[i]);
  }

  let flT = 0;
  let flS = 0;
  let flB = 0;
  let feasible = 0;
  for (let t = 0; t < nFaces; t++) {
    const i0 = faces[t * 3] * 3;
    const i1 = faces[t * 3 + 1] * 3;
    const i2 = faces[t * 3 + 2] * 3;
    const t3 = t * 3;

    const se1x = sf[i1] - sf[i0];
    const se1y = sf[i1 + 1] - sf[i0 + 1];
    const se1z = sf[i1 + 2] - sf[i0 + 2];
    const se2x = sf[i2] - sf[i0];
    const se2y = sf[i2 + 1] - sf[i0 + 1];
    const se2z = sf[i2 + 2] - sf[i0 + 2];
    const snx = se1y * se2z - se1z * se2y;
    const sny = se1z * se2x - se1x * se2z;
    const snz = se1x * se2y - se1y * se2x;
    if (
      !(
        snx * s.nr0[t3] + sny * s.nr0[t3 + 1] + snz * s.nr0[t3 + 2] > eps &&
        snx * s.nr1[t3] + sny * s.nr1[t3 + 1] + snz * s.nr1[t3 + 2] > eps &&
        snx * s.nr2[t3] + sny * s.nr2[t3 + 1] + snz * s.nr2[t3 + 2] > eps
      )
    ) {
      continue;
    }
    feasible++;

    const e1x = mf[i1] - mf[i0];
    const e1y = mf[i1 + 1] - mf[i0 + 1];
    const e1z = mf[i1 + 2] - mf[i0 + 2];
    const e2x = mf[i2] - mf[i0];
    const e2y = mf[i2 + 1] - mf[i0 + 1];
    const e2z = mf[i2 + 2] - mf[i0 + 2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    if (nx * s.nr0[t3] + ny * s.nr0[t3 + 1] + nz * s.nr0[t3 + 2] <= eps) flT++;
    if (nx * s.nr1[t3] + ny * s.nr1[t3 + 1] + nz * s.nr1[t3 + 2] <= eps) flS++;
    if (nx * s.nr2[t3] + ny * s.nr2[t3 + 1] + nz * s.nr2[t3 + 2] <= eps) flB++;
  }
  return { template: flT, stage1: flS, b0: flB, feasibleTriangles: feasible };
}
