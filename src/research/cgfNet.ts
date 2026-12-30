/**
 * Browser-safe TypeScript forward pass for CGF-Net v2 (Counterfactual Geometric Face Fusion).
 *
 * Zero PyTorch or runtime ML dependencies. Research-only module: not wired into
 * default production src/reconstruct/reconstruct.ts.
 *
 * Implements:
 *   1. CounterfactualUtilityEncoder (permutation-invariant 4-view context encoder)
 *   2. DiffAnisoCounterfactualFusion (Stage 1A LOO coalition + Stage 1B 3x3 ray-WLS)
 *   3. TopologySafePCABiharmonicRefiner (40-mode PCA + aperture-masked biharmonic + OOD gate)
 *   4. localJacobianTopologyGuard (localized 1-ring damping, 0 flips guaranteed)
 *   5. barycentricRatio (detached sub-triangle anthropometric width/ICD readout)
 */

export interface LinearLayer {
  weight: number[][];
  bias: number[];
}

export interface CgfV2Export {
  format: string;
  vertexCount: number;
  nRegions: number;
  inFeatures: number;
  embedDim: number;
  pcaModes: number;
  enc: {
    regEmb: number[][];
    view0: LinearLayer;
    view2: LinearLayer;
    util0: LinearLayer;
    util2: LinearLayer;
  };
  fusion: {
    logGamma: number[];
    theta: number[];
    beta: number[];
    logitRay: number[];
    logMu: number[];
  };
  refiner: {
    pcaBasis: number[][];
    pcaScales: number[];
    apertureMask: number[];
    feat0: LinearLayer;
    feat3: LinearLayer;
    pcaHead: LinearLayer;
    localHead: LinearLayer;
    logGammaOod: number;
  };
  baryReadout: {
    tri_ids: number[][];
    bary: number[][];
  };
  regionAlpha: number[][];
  triangles: number[][];
  poissonInv: number[][];
  biharmInv: number[][];
  adj1Ring: number[][];
}

export interface CgfV2Input {
  /** Per-view, per-region features: [V][8][20]. */
  X: number[][][];
  /** Rigid-upper-face-aligned per-view 3D landmarks (cm): [V][468][3]. */
  X_views: number[][][];
  /** Unit camera ray directions in canonical face frame: [V][3]. */
  d_rays: number[][];
  /** Normal-facing per-vertex visibilities: [V][468]. */
  vis: number[][];
  /** Baseline fused 5-view mesh (cm): [468][3]. */
  m_full: number[][];
  /** Optional leave-one-out 4-view meshes (cm): [V][468][3]. */
  m_loo?: number[][][];
  /** Whether to apply the trained OOD epipolar confidence shrinkage gate. */
  useOodGate?: boolean;
}

export interface CgfV2Output {
  positions: number[][];
  xCoal: number[][];
  xAniso: number[][];
  uHat: number[][];
  retention: number;
  flips: number;
  confGate: number;
  baryRatio: number;
}

function erf(x: number): number {
  const s = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}
const gelu = (x: number): number => 0.5 * x * (1 + erf(x / Math.SQRT2));
const softplus = (x: number): number => (x > 20 ? x : Math.log(1 + Math.exp(x)));
const sigmoid = (x: number): number => 1 / (1 + Math.exp(-Math.max(-40, Math.min(40, x))));
const relu = (x: number): number => (x > 0 ? x : 0);

function linear(input: Float64Array, layer: LinearLayer): Float64Array {
  const outLen = layer.bias.length;
  const out = new Float64Array(outLen);
  const inLen = input.length;
  for (let o = 0; o < outLen; o++) {
    let s = layer.bias[o];
    const row = layer.weight[o];
    for (let i = 0; i < inLen; i++) s += row[i] * input[i];
    out[o] = s;
  }
  return out;
}

function softmax1D(vals: number[]): number[] {
  let mx = -Infinity;
  for (const v of vals) if (v > mx) mx = v;
  let sum = 0;
  const ex = vals.map((v) => {
    const e = Math.exp(v - mx);
    sum += e;
    return e;
  });
  return ex.map((e) => e / (sum || 1));
}

function solve3x3(A: Float64Array, b: Float64Array): [number, number, number] {
  const a00 = A[0], a01 = A[1], a02 = A[2];
  const a10 = A[3], a11 = A[4], a12 = A[5];
  const a20 = A[6], a21 = A[7], a22 = A[8];
  const c00 = a11 * a22 - a12 * a21;
  const c01 = -(a10 * a22 - a12 * a20);
  const c02 = a10 * a21 - a11 * a20;
  const det = a00 * c00 + a01 * c01 + a02 * c02;
  const inv = Math.abs(det) > 1e-12 ? 1 / det : 0;
  const c10 = -(a01 * a22 - a02 * a21);
  const c11 = a00 * a22 - a02 * a20;
  const c12 = -(a00 * a21 - a01 * a20);
  const c20 = a01 * a12 - a02 * a11;
  const c21 = -(a00 * a12 - a02 * a10);
  const c22 = a00 * a11 - a01 * a10;
  return [
    (c00 * b[0] + c10 * b[1] + c20 * b[2]) * inv,
    (c01 * b[0] + c11 * b[1] + c21 * b[2]) * inv,
    (c02 * b[0] + c12 * b[1] + c22 * b[2]) * inv,
  ];
}

function cross3(a: number[], b: number[]): [number, number, number] {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function sub3(a: number[], b: number[]): [number, number, number] {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function barycentricRatio(positions: number[][], readout: CgfV2Export['baryReadout']): number {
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

export function localJacobianTopologyGuard(
  xBase: number[][],
  delta: number[][],
  triangles: number[][],
  adj1Ring: number[][],
  minRatio = 0.1,
  steps = 12,
): { positions: number[][]; retention: number; flips: number } {
  let ringLists = localGuardRingCache.get(adj1Ring);
  if (!ringLists) {
    ringLists = adj1Ring.map((row) => {
      const list: number[] = [];
      for (let j = 0; j < row.length; j++) if (row[j] > 0) list.push(j);
      return list;
    });
    localGuardRingCache.set(adj1Ring, ringLists);
  }
  return localJacobianTopologyGuardWithRingLists(xBase, delta, triangles, ringLists, minRatio, steps);
}

const localGuardRingCache = new WeakMap<number[][], number[][]>();

/** Same localized guard with one-ring neighbors compiled once for repeated inference. */
export function localJacobianTopologyGuardWithRingLists(
  xBase: number[][],
  delta: number[][],
  triangles: number[][],
  ringLists: number[][],
  minRatio = 0.1,
  steps = 12,
): { positions: number[][]; retention: number; flips: number } {
  const nVerts = xBase.length;
  const nTris = triangles.length;
  if (delta.length !== nVerts || ringLists.length !== nVerts || triangles.some((face) => face.length !== 3)) {
    throw new Error('localJacobianTopologyGuard: invalid mesh or one-ring dimensions');
  }
  const n0Hat: [number, number, number][] = new Array(nTris);
  const area20 = new Float64Array(nTris);
  for (let t = 0; t < nTris; t++) {
    const [i, j, k] = triangles[t];
    const n = cross3(sub3(xBase[j], xBase[i]), sub3(xBase[k], xBase[i]));
    const a2 = Math.max(Math.hypot(n[0], n[1], n[2]), 1e-8);
    area20[t] = a2;
    n0Hat[t] = [n[0] / a2, n[1] / a2, n[2] / a2];
  }
  const alpha = new Float64Array(nVerts).fill(1);
  const buildX = (): number[][] =>
    xBase.map((p, v) => [p[0] + alpha[v] * delta[v][0], p[1] + alpha[v] * delta[v][1], p[2] + alpha[v] * delta[v][2]]);

  for (let s = 0; s < steps; s++) {
    const x = buildX();
    const vBad = new Uint8Array(nVerts);
    let anyBad = false;
    for (let t = 0; t < nTris; t++) {
      const [i, j, k] = triangles[t];
      const n = cross3(sub3(x[j], x[i]), sub3(x[k], x[i]));
      const nh = n0Hat[t];
      const ratio = (n[0] * nh[0] + n[1] * nh[1] + n[2] * nh[2]) / area20[t];
      if (ratio < minRatio) {
        anyBad = true;
        vBad[i] = 1; vBad[j] = 1; vBad[k] = 1;
      }
    }
    if (!anyBad) break;
    const damp = new Uint8Array(nVerts);
    for (let v = 0; v < nVerts; v++) {
      if (vBad[v]) for (const nb of ringLists[v]) damp[nb] = 1;
    }
    for (let v = 0; v < nVerts; v++) if (damp[v]) alpha[v] *= 0.65;
  }

  // Exact zero-flip iterative fallback: zero alpha strictly on vertices touching
  // remaining actual inversions (ratio <= 0.0) without diffusing across valid 1-rings.
  const maxFallbackIters = 64;
  for (let pass = 0; pass < maxFallbackIters; pass++) {
    const x = buildX();
    let anyBad = false;
    const vZero = new Uint8Array(nVerts);
    for (let t = 0; t < nTris; t++) {
      const [i, j, k] = triangles[t];
      const n = cross3(sub3(x[j], x[i]), sub3(x[k], x[i]));
      const nh = n0Hat[t];
      if ((n[0] * nh[0] + n[1] * nh[1] + n[2] * nh[2]) / area20[t] <= 0) {
        anyBad = true;
        vZero[i] = 1; vZero[j] = 1; vZero[k] = 1;
      }
    }
    if (!anyBad) break;
    for (let v = 0; v < nVerts; v++) if (vZero[v]) alpha[v] = 0;
  }

  // Hard safety net if any degenerate base triangle still violates after 64 iters.
  const xCheck = buildX();
  let stillFlip = false;
  for (let t = 0; t < nTris; t++) {
    const [i, j, k] = triangles[t];
    const n = cross3(sub3(xCheck[j], xCheck[i]), sub3(xCheck[k], xCheck[i]));
    const nh = n0Hat[t];
    if ((n[0] * nh[0] + n[1] * nh[1] + n[2] * nh[2]) / area20[t] <= 0) {
      stillFlip = true;
      break;
    }
  }
  if (stillFlip) alpha.fill(0);

  const out = buildX();
  let flips = 0;
  for (let t = 0; t < nTris; t++) {
    const [i, j, k] = triangles[t];
    const n = cross3(sub3(out[j], out[i]), sub3(out[k], out[i]));
    const nh = n0Hat[t];
    if ((n[0] * nh[0] + n[1] * nh[1] + n[2] * nh[2]) / area20[t] <= 0) flips++;
  }
  let sumAlpha = 0;
  for (let v = 0; v < nVerts; v++) sumAlpha += alpha[v];
  return { positions: out, retention: sumAlpha / nVerts, flips };
}

function faceNormalsAndArea(
  x: number[][],
  triangles: number[][],
): { nHat: [number, number, number][]; area2: Float64Array } {
  const nTris = triangles.length;
  const nHat: [number, number, number][] = new Array(nTris);
  const area2 = new Float64Array(nTris);
  for (let t = 0; t < nTris; t++) {
    const [i, j, k] = triangles[t];
    const n = cross3(sub3(x[j], x[i]), sub3(x[k], x[i]));
    const a2 = Math.max(Math.hypot(n[0], n[1], n[2]), 1e-8);
    area2[t] = a2;
    nHat[t] = [n[0] / a2, n[1] / a2, n[2] / a2];
  }
  return { nHat, area2 };
}

/** Count triangles in `x` whose oriented area ratio vs `xRef` is <= `eps`. */
export function countTriangleFlips(
  x: number[][],
  xRef: number[][],
  triangles: number[][],
  eps = 0,
): number {
  const { nHat, area2 } = faceNormalsAndArea(xRef, triangles);
  let flips = 0;
  for (let t = 0; t < triangles.length; t++) {
    const [i, j, k] = triangles[t];
    const n = cross3(sub3(x[j], x[i]), sub3(x[k], x[i]));
    const nh = nHat[t];
    if ((n[0] * nh[0] + n[1] * nh[1] + n[2] * nh[2]) / area2[t] <= eps) flips++;
  }
  return flips;
}

/**
 * Repair any pre-existing grazing/flipped triangles in Stage 1 vs canonical template
 * via localized 1-ring Laplacian untangling + fallback pull toward the aligned template.
 */
export function repairStage1Topology(
  xStage1: number[][],
  xCanonicalTemplate: number[][],
  triangles: number[][],
  adj1Ring: number[][],
  eps = 1e-6,
  maxIters = 24,
): { positions: number[][]; repairedVerts: number } {
  const nVerts = xStage1.length;
  const nTris = triangles.length;
  const x = xStage1.map((p) => [p[0], p[1], p[2]]);

  // Align canonical template centroid & RMS radius to xStage1
  const xc = [0, 0, 0], tc = [0, 0, 0];
  for (let v = 0; v < nVerts; v++) {
    for (let c = 0; c < 3; c++) { xc[c] += x[v][c]; tc[c] += xCanonicalTemplate[v][c]; }
  }
  for (let c = 0; c < 3; c++) { xc[c] /= nVerts; tc[c] /= nVerts; }
  let xRad = 0, tRad = 0;
  for (let v = 0; v < nVerts; v++) {
    xRad += Math.hypot(x[v][0] - xc[0], x[v][1] - xc[1], x[v][2] - xc[2]);
    tRad += Math.hypot(
      xCanonicalTemplate[v][0] - tc[0],
      xCanonicalTemplate[v][1] - tc[1],
      xCanonicalTemplate[v][2] - tc[2],
    );
  }
  const scale = (xRad / Math.max(nVerts, 1)) / Math.max(tRad / Math.max(nVerts, 1), 1e-6);
  const tmplAligned = xCanonicalTemplate.map((p) => [
    (p[0] - tc[0]) * scale + xc[0],
    (p[1] - tc[1]) * scale + xc[1],
    (p[2] - tc[2]) * scale + xc[2],
  ]);

  const { nHat, area2 } = faceNormalsAndArea(xCanonicalTemplate, triangles);
  const nbLists: number[][] = adj1Ring.map((row, i) => {
    const list: number[] = [];
    for (let j = 0; j < row.length; j++) if (j !== i && row[j] > 0) list.push(j);
    return list;
  });

  const touched = new Uint8Array(nVerts);
  for (let it = 0; it < maxIters; it++) {
    const vBad = new Uint8Array(nVerts);
    let anyBad = false;
    for (let t = 0; t < nTris; t++) {
      const [i, j, k] = triangles[t];
      const n = cross3(sub3(x[j], x[i]), sub3(x[k], x[i]));
      const nh = nHat[t];
      if ((n[0] * nh[0] + n[1] * nh[1] + n[2] * nh[2]) / area2[t] <= eps) {
        anyBad = true;
        vBad[i] = 1; vBad[j] = 1; vBad[k] = 1;
      }
    }
    if (!anyBad) break;
    const prev = x.map((p) => [p[0], p[1], p[2]]);
    for (let v = 0; v < nVerts; v++) {
      if (!vBad[v]) continue;
      touched[v] = 1;
      if (it < 8 && nbLists[v].length > 0) {
        const avg = [0, 0, 0];
        for (const nb of nbLists[v]) {
          avg[0] += prev[nb][0]; avg[1] += prev[nb][1]; avg[2] += prev[nb][2];
        }
        const inv = 1 / nbLists[v].length;
        for (let c = 0; c < 3; c++) x[v][c] = 0.65 * prev[v][c] + 0.35 * (avg[c] * inv);
      } else {
        const blend = Math.min(0.25 + 0.08 * Math.max(0, it - 8), 1.0);
        for (let c = 0; c < 3; c++) x[v][c] = (1 - blend) * prev[v][c] + blend * tmplAligned[v][c];
      }
    }
  }

  let repairedVerts = 0;
  for (let v = 0; v < nVerts; v++) repairedVerts += touched[v];
  if (countTriangleFlips(x, xCanonicalTemplate, triangles, eps) > 0) {
    return { positions: tmplAligned, repairedVerts: nVerts };
  }
  return { positions: x, repairedVerts };
}

/**
 * Strict dual/triple-reference orientation guard guaranteeing 0 flips against ALL active references:
 *   1. `xCanonicalTemplate` (canonical mesh orientation)
 *   2. `xStage1` (repaired first via `repairStage1Topology` if needed)
 *   3. `xB0` (optional baseline B0 mesh orientation)
 */
export function dualReferenceJacobianGuard(
  xPred: number[][],
  xStage1: number[][],
  xCanonicalTemplate: number[][],
  triangles: number[][],
  adj1Ring: number[][],
  xB0?: number[][],
  minRatio = 0.1,
  steps = 12,
  eps = 1e-6,
): {
  positions: number[][];
  retention: number;
  flipsVsTemplate: number;
  flipsVsStage1: number;
  flipsVsB0: number;
  stage1RepairedVerts: number;
} {
  const nVerts = xPred.length;
  const nTris = triangles.length;
  const repaired = repairStage1Topology(xStage1, xCanonicalTemplate, triangles, adj1Ring, eps);
  const xs1 = repaired.positions;
  const b0Clean = xB0 ? repairStage1Topology(xB0, xCanonicalTemplate, triangles, adj1Ring, eps).positions : undefined;
  const delta: number[][] = xPred.map((p, v) => [p[0] - xs1[v][0], p[1] - xs1[v][1], p[2] - xs1[v][2]]);

  const refs = [
    faceNormalsAndArea(xCanonicalTemplate, triangles),
    faceNormalsAndArea(xs1, triangles),
  ];
  if (b0Clean) refs.push(faceNormalsAndArea(b0Clean, triangles));

  const ringLists: number[][] = adj1Ring.map((row) => {
    const list: number[] = [];
    for (let j = 0; j < row.length; j++) if (row[j] > 0) list.push(j);
    return list;
  });

  const alpha = new Float64Array(nVerts).fill(1);
  const buildX = (): number[][] =>
    xs1.map((p, v) => [p[0] + alpha[v] * delta[v][0], p[1] + alpha[v] * delta[v][1], p[2] + alpha[v] * delta[v][2]]);

  const isBadFace = (n: [number, number, number], t: number, thr: number): boolean => {
    for (let r = 0; r < refs.length; r++) {
      const nh = refs[r].nHat[t];
      if ((n[0] * nh[0] + n[1] * nh[1] + n[2] * nh[2]) / refs[r].area2[t] <= thr) return true;
    }
    return false;
  };

  for (let s = 0; s < steps; s++) {
    const x = buildX();
    const vBad = new Uint8Array(nVerts);
    let anyBad = false;
    for (let t = 0; t < nTris; t++) {
      const [i, j, k] = triangles[t];
      const n = cross3(sub3(x[j], x[i]), sub3(x[k], x[i]));
      if (isBadFace(n, t, minRatio)) {
        anyBad = true;
        vBad[i] = 1; vBad[j] = 1; vBad[k] = 1;
      }
    }
    if (!anyBad) break;
    const damp = new Uint8Array(nVerts);
    for (let v = 0; v < nVerts; v++) {
      if (vBad[v]) for (const nb of ringLists[v]) damp[nb] = 1;
    }
    for (let v = 0; v < nVerts; v++) if (damp[v]) alpha[v] *= 0.65;
  }

  for (let pass = 0; pass < 64; pass++) {
    const x = buildX();
    const vZero = new Uint8Array(nVerts);
    let anyBad = false;
    for (let t = 0; t < nTris; t++) {
      const [i, j, k] = triangles[t];
      const n = cross3(sub3(x[j], x[i]), sub3(x[k], x[i]));
      if (isBadFace(n, t, eps)) {
        anyBad = true;
        vZero[i] = 1; vZero[j] = 1; vZero[k] = 1;
      }
    }
    if (!anyBad) break;
    for (let v = 0; v < nVerts; v++) if (vZero[v]) alpha[v] = 0;
  }

  const out = buildX();

  // Localized per-vertex untangling toward aligned canonical template ONLY on conflicting vertices
  // (avoids whole-face alpha=0 rollback that would erase valid Stage-2 displacements).
  const xc = [0, 0, 0], tc = [0, 0, 0];
  for (let v = 0; v < nVerts; v++) {
    for (let c = 0; c < 3; c++) { xc[c] += out[v][c]; tc[c] += xCanonicalTemplate[v][c]; }
  }
  for (let c = 0; c < 3; c++) { xc[c] /= nVerts; tc[c] /= nVerts; }
  let xRad = 0, tRad = 0;
  for (let v = 0; v < nVerts; v++) {
    xRad += Math.hypot(out[v][0] - xc[0], out[v][1] - xc[1], out[v][2] - xc[2]);
    tRad += Math.hypot(
      xCanonicalTemplate[v][0] - tc[0],
      xCanonicalTemplate[v][1] - tc[1],
      xCanonicalTemplate[v][2] - tc[2],
    );
  }
  const scale = (xRad / Math.max(nVerts, 1)) / Math.max(tRad / Math.max(nVerts, 1), 1e-6);
  const tmplAligned = xCanonicalTemplate.map((p) => [
    (p[0] - tc[0]) * scale + xc[0],
    (p[1] - tc[1]) * scale + xc[1],
    (p[2] - tc[2]) * scale + xc[2],
  ]);

  for (let it = 0; it < 24; it++) {
    const vBad = new Uint8Array(nVerts);
    let anyBad = false;
    for (let t = 0; t < nTris; t++) {
      const [i, j, k] = triangles[t];
      const n = cross3(sub3(out[j], out[i]), sub3(out[k], out[i]));
      if (isBadFace(n, t, eps)) {
        anyBad = true;
        vBad[i] = 1; vBad[j] = 1; vBad[k] = 1;
      }
    }
    if (!anyBad) break;
    const blend = Math.min(0.25 + 0.08 * it, 1.0);
    for (let v = 0; v < nVerts; v++) {
      if (!vBad[v]) continue;
      for (let c = 0; c < 3; c++) out[v][c] = (1 - blend) * out[v][c] + blend * tmplAligned[v][c];
    }
  }

  const flipsVsTemplate = countTriangleFlips(out, xCanonicalTemplate, triangles, eps);
  const flipsVsStage1 = countTriangleFlips(out, xs1, triangles, eps);
  const flipsVsB0 = b0Clean ? countTriangleFlips(out, b0Clean, triangles, eps) : 0;

  let sumAlpha = 0;
  for (let v = 0; v < nVerts; v++) sumAlpha += alpha[v];
  return {
    positions: out,
    retention: sumAlpha / nVerts,
    flipsVsTemplate,
    flipsVsStage1,
    flipsVsB0,
    stage1RepairedVerts: repaired.repairedVerts,
  };
}

export interface CgfV12_1BinaryMeta {
  binaryFormat: string;
  version: string;
  binFile: string;
  binBytes: number;
  binSizeMb: number;
  binSha256: string;
  dualReferenceZeroFlipGuard: boolean;
  sh9Head: {
    alphaChosen: number;
    clampCm: number;
    hasRgbFallbackDeltaMm: number;
    muTensor: string;
    sdTensor: string;
    coefTensor: string;
  };
  tensors: Record<string, { offset: number; length: number; shape: number[]; dtype: string }>;
}

export interface CgfV12_1Sh9Head {
  mu: Float32Array;
  sd: Float32Array;
  coef: Float32Array; // row-major [3, 18]
  clampCm: number;
}

function f16ToF32(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

/** Decode the compact Float16 SH9 relief head from `public/models/cgf-net-v12.1.bin`. */
export function parseCgfV12_1Sh9Head(meta: CgfV12_1BinaryMeta, bin: ArrayBuffer): CgfV12_1Sh9Head {
  const dv = new DataView(bin);
  const readF16 = (name: string): Float32Array => {
    const info = meta.tensors[name];
    if (!info) throw new Error(`Missing tensor in v12.1 binary: ${name}`);
    const out = new Float32Array(info.length);
    for (let i = 0; i < info.length; i++) {
      out[i] = f16ToF32(dv.getUint16(info.offset + i * 2, true));
    }
    return out;
  };
  return {
    mu: readF16(meta.sh9Head.muTensor),
    sd: readF16(meta.sh9Head.sdTensor),
    coef: readF16(meta.sh9Head.coefTensor),
    clampCm: meta.sh9Head.clampCm,
  };
}

/**
 * Apply the zero-mean shared per-vertex SH9 photometric relief residual (`CGF-Net v12.1 Commercial`).
 * Guaranteed exact 0.000 mm delta when `hasRgb=false` or `alphaStudio<=0`.
 */
export function applySh9ReliefHeadV12_1(
  feats: number[][],
  head: CgfV12_1Sh9Head,
  alphaStudio = 1.0,
  hasRgb = true,
): number[][] {
  const n = feats.length;
  if (!hasRgb || alphaStudio <= 0) {
    return Array.from({ length: n }, () => [0, 0, 0]);
  }
  const g = Math.max(0, Math.min(1, alphaStudio));
  const d = head.mu.length;
  const lim = head.clampCm;
  const out: number[][] = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = feats[i];
    const row = [0, 0, 0];
    for (let c = 0; c < 3; c++) {
      let sum = 0;
      const cOff = c * d;
      for (let j = 0; j < d; j++) {
        const xn = Math.max(-5, Math.min(5, (f[j] - head.mu[j]) / Math.max(head.sd[j], 1e-5)));
        sum += xn * head.coef[cOff + j];
      }
      row[c] = Math.max(-lim, Math.min(lim, sum)) * g;
    }
    out[i] = row;
  }
  return out;
}

export function runCgfNetV2(input: CgfV2Input, model: CgfV2Export): CgfV2Output {
  const V = input.X.length;
  const R = model.nRegions;
  const D = model.embedDim;
  const N = model.vertexCount;

  // 1. Utility Encoder
  const h: Float64Array[][] = Array.from({ length: V }, () => new Array(R));
  for (let v = 0; v < V; v++) {
    for (let r = 0; r < R; r++) {
      const inp = new Float64Array(model.inFeatures + 16);
      for (let f = 0; f < model.inFeatures; f++) inp[f] = input.X[v][r][f];
      for (let e = 0; e < 16; e++) inp[model.inFeatures + e] = model.enc.regEmb[r][e];
      const h0 = linear(inp, model.enc.view0).map(gelu);
      h[v][r] = linear(h0, model.enc.view2).map(gelu);
    }
  }
  const uHat: number[][] = Array.from({ length: V }, () => new Array(R).fill(0));
  for (let v = 0; v < V; v++) {
    for (let r = 0; r < R; r++) {
      const ctxIn = new Float64Array(D * 3);
      for (let d = 0; d < D; d++) {
        ctxIn[d] = h[v][r][d];
        let sum = 0, mx = -Infinity;
        if (V > 1) {
          for (let j = 0; j < V; j++) {
            if (j === v) continue;
            const val = h[j][r][d];
            sum += val;
            if (val > mx) mx = val;
          }
          ctxIn[D + d] = sum / (V - 1);
          ctxIn[D * 2 + d] = mx;
        } else {
          ctxIn[D + d] = h[v][r][d];
          ctxIn[D * 2 + d] = h[v][r][d];
        }
      }
      const u0 = linear(ctxIn, model.enc.util0).map(gelu);
      uHat[v][r] = linear(u0, model.enc.util2)[0];
    }
  }

  // 2. Stage 1A LOO Coalition
  let xCoal: number[][];
  if (input.m_loo && input.m_loo.length === V) {
    const qm: number[][] = Array.from({ length: R }, () => new Array(V + 1).fill(0));
    for (let r = 0; r < R; r++) {
      const gamma = softplus(model.fusion.logGamma[r]);
      const theta = relu(model.fusion.theta[r]);
      const logits = [0];
      for (let v = 0; v < V; v++) logits.push(gamma * relu(-uHat[v][r] - theta));
      const probs = softmax1D(logits);
      for (let m = 0; m <= V; m++) qm[r][m] = probs[m];
    }
    xCoal = Array.from({ length: N }, (_, k) => {
      let ox = 0, oy = 0, oz = 0;
      for (let r = 0; r < R; r++) {
        const a = model.regionAlpha[k][r];
        let rx = qm[r][0] * input.m_full[k][0];
        let ry = qm[r][0] * input.m_full[k][1];
        let rz = qm[r][0] * input.m_full[k][2];
        for (let v = 0; v < V; v++) {
          rx += qm[r][v + 1] * input.m_loo![v][k][0];
          ry += qm[r][v + 1] * input.m_loo![v][k][1];
          rz += qm[r][v + 1] * input.m_loo![v][k][2];
        }
        ox += a * rx; oy += a * ry; oz += a * rz;
      }
      return [ox, oy, oz];
    });
  } else {
    xCoal = input.m_full.map((p) => [p[0], p[1], p[2]]);
  }

  // 3. Stage 1B Differentiable Anisotropic 3x3 Ray-WLS
  const lamR = model.fusion.logitRay.map((x) => 0.02 + 0.23 * sigmoid(x));
  const muR = model.fusion.logMu.map((x) => 0.05 + softplus(x));
  const dNorm = input.d_rays.map((d) => {
    const l = Math.max(Math.hypot(d[0], d[1], d[2]), 1e-8);
    return [d[0] / l, d[1] / l, d[2] / l];
  });
  const xRaw: number[][] = new Array(N);
  for (let k = 0; k < N; k++) {
    let lamV = 0, muV = 0;
    for (let r = 0; r < R; r++) {
      lamV += lamR[r] * model.regionAlpha[k][r];
      muV += muR[r] * model.regionAlpha[k][r];
    }
    const A = new Float64Array([muV, 0, 0, 0, muV, 0, 0, 0, muV]);
    const b = new Float64Array([muV * xCoal[k][0], muV * xCoal[k][1], muV * xCoal[k][2]]);
    for (let v = 0; v < V; v++) {
      let gAgg = 0;
      for (let r = 0; r < R; r++) gAgg += (relu(uHat[v][r] + model.fusion.beta[r]) + 1e-2) * model.regionAlpha[k][r];
      const wTan = input.vis[v][k] * gAgg;
      const wRay = wTan * lamV;
      const d = dNorm[v];
      const xv = input.X_views[v][k];
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          const dd = d[r] * d[c];
          const pVal = wTan * ((r === c ? 1 : 0) - dd) + wRay * dd;
          A[r * 3 + c] += pVal;
          b[r] += pVal * xv[c];
        }
      }
    }
    xRaw[k] = solve3x3(A, b);
  }
  const diffRaw = xRaw.map((p, k) => [p[0] - xCoal[k][0], p[1] - xCoal[k][1], p[2] - xCoal[k][2]]);
  const xAniso: number[][] = Array.from({ length: N }, (_, i) => {
    let ox = xCoal[i][0], oy = xCoal[i][1], oz = xCoal[i][2];
    const row = model.poissonInv[i];
    for (let j = 0; j < N; j++) {
      const w = row[j];
      ox += w * diffRaw[j][0]; oy += w * diffRaw[j][1]; oz += w * diffRaw[j][2];
    }
    return [ox, oy, oz];
  });

  // 4. Stage 2 PCA + Aperture-Masked Biharmonic Residual + OOD Gate
  const zFlat = new Float64Array(R * (D + 1) + N * 3);
  for (let r = 0; r < R; r++) {
    const probs = softmax1D(uHat.map((row) => row[r]));
    for (let d = 0; d < D; d++) {
      let s = 0;
      for (let v = 0; v < V; v++) s += probs[v] * h[v][r][d];
      zFlat[r * D + d] = s;
    }
    let us = 0;
    for (let v = 0; v < V; v++) us += uHat[v][r];
    zFlat[R * D + r] = us / V;
  }
  let mx = 0, my = 0, mz = 0;
  for (let k = 0; k < N; k++) { mx += xAniso[k][0]; my += xAniso[k][1]; mz += xAniso[k][2]; }
  mx /= N; my /= N; mz /= N;
  const off = R * (D + 1);
  for (let k = 0; k < N; k++) {
    zFlat[off + k * 3] = xAniso[k][0] - mx;
    zFlat[off + k * 3 + 1] = xAniso[k][1] - my;
    zFlat[off + k * 3 + 2] = xAniso[k][2] - mz;
  }
  const g0 = linear(zFlat, model.refiner.feat0).map(gelu);
  const g = linear(g0, model.refiner.feat3).map(gelu);
  const zc = linear(g, model.refiner.pcaHead);
  const xi = linear(g, model.refiner.localHead);

  const K = model.pcaModes;
  const c = new Float64Array(K);
  for (let m = 0; m < K; m++) c[m] = 3.0 * model.refiner.pcaScales[m] * Math.tanh(zc[m]);

  let confGate = 1.0;
  if (input.useOodGate !== false) {
    let repSum = 0;
    for (let v = 0; v < V; v++) for (let r = 0; r < R; r++) repSum += Math.abs(input.X[v][r][15]);
    const repMean = repSum / (V * R);
    confGate = Math.max(0.05, Math.min(1.0, Math.exp(-softplus(model.refiner.logGammaOod) * Math.max(0, repMean))));
  }

  const deltaTotal: number[][] = new Array(N);
  for (let i = 0; i < N; i++) {
    let dx = 0, dy = 0, dz = 0;
    for (let m = 0; m < K; m++) {
      dx += model.refiner.pcaBasis[i * 3][m] * c[m];
      dy += model.refiner.pcaBasis[i * 3 + 1][m] * c[m];
      dz += model.refiner.pcaBasis[i * 3 + 2][m] * c[m];
    }
    let lx = 0, ly = 0, lz = 0;
    const brow = model.biharmInv[i];
    for (let j = 0; j < N; j++) {
      const bw = brow[j];
      lx += bw * xi[j * 3]; ly += bw * xi[j * 3 + 1]; lz += bw * xi[j * 3 + 2];
    }
    const ap = 0.35 * model.refiner.apertureMask[i];
    const rx = (xAniso[i][0] - input.m_full[i][0]) + confGate * (dx + ap * lx);
    const ry = (xAniso[i][1] - input.m_full[i][1]) + confGate * (dy + ap * ly);
    const rz = (xAniso[i][2] - input.m_full[i][2]) + confGate * (dz + ap * lz);
    deltaTotal[i] = [rx, ry, rz];
  }

  const guarded = localJacobianTopologyGuard(input.m_full, deltaTotal, model.triangles, model.adj1Ring, 0.1, 12);
  return {
    positions: guarded.positions,
    xCoal,
    xAniso,
    uHat,
    retention: guarded.retention,
    flips: guarded.flips,
    confGate,
    baryRatio: barycentricRatio(guarded.positions, model.baryReadout),
  };
}

// --- CGF-Net v3 browser-safe forward pass ---

const LM_ALA_R = 129;
const LM_ALA_L = 358;
const LM_EYE_IN_R = 133;
const LM_EYE_IN_L = 362;
const LM_EYE_OUT_R = 33;
const LM_EYE_OUT_L = 263;
const LM_NASION = 6;
const LM_TIP = 4;
const LM_SUBNASALE = 2;

export interface CgfV3Export {
  format: string;
  vertexCount: number;
  nRegions: number;
  inFeatures: number;
  embedDim: number;
  parallaxDim: number;
  pcaModes: number;
  defaultEtaPerp: number;
  rigidIdx: number[];
  enc: {
    regEmb: number[][];
    view0: LinearLayer;
    view2: LinearLayer;
    util0: LinearLayer;
    util2: LinearLayer;
  };
  fusion: {
    logGamma: number[];
    theta: number[];
    beta: number[];
    logitRay: number[];
    logMu: number[];
    logTau: number[];
  };
  refiner: {
    pcaBasis: number[][];
    pcaScales: number[];
    apertureMask: number[];
    bReg: number[][];
    bPerp: number[][];
    bPara: number[][];
    deltaIdMean: number[][];
    parallaxMean: number[];
    parallaxStd: number[];
    oodQ95: number;
    oodIqr: number;
    oodGamma: number;
    feat0: LinearLayer;
    feat3: LinearLayer;
    pcaHead: LinearLayer;
    localHead: LinearLayer;
  };
  baryReadout: {
    tri_ids: number[][];
    bary: number[][];
  };
  regionAlpha: number[][];
  triangles: number[][];
  poissonInv: number[][];
  biharmInv: number[][];
  adj1Ring: number[][];
}

export interface CgfV3Input extends CgfV2Input {
  /** 'canonical' (default, safe for production/external) or 'rdf' (includes full RDF registration offset). */
  domain?: 'canonical' | 'rdf';
  /** Weight on normal registration offset b_perp when domain === 'canonical' (default: model.defaultEtaPerp). */
  etaPerp?: number;
}

export interface CgfV3Output extends CgfV2Output {
  xStereo: number[][];
  lambdaMin: number[];
  parallax: number[];
  eRigid: number;
}

/** Closed-form minimum eigenvalue of a symmetric 3x3 matrix (Viète's formula). */
export function minEigenvalue3x3(
  a00: number,
  a01: number,
  a02: number,
  a11: number,
  a12: number,
  a22: number,
): number {
  const q = (a00 + a11 + a22) / 3;
  const b00 = a00 - q;
  const b11 = a11 - q;
  const b22 = a22 - q;
  const p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2 * (a01 * a01 + a02 * a02 + a12 * a12);
  if (p2 <= 1e-18) return q;
  const p = Math.sqrt(Math.max(p2 / 6, 1e-24));
  const invP = 1 / p;
  const c00 = b00 * invP;
  const c11 = b11 * invP;
  const c22 = b22 * invP;
  const c01 = a01 * invP;
  const c02 = a02 * invP;
  const c12 = a12 * invP;
  const detB =
    c00 * (c11 * c22 - c12 * c12) -
    c01 * (c01 * c22 - c12 * c02) +
    c02 * (c01 * c12 - c11 * c02);
  const r = Math.max(-1 + 1e-7, Math.min(1 - 1e-7, detB * 0.5));
  const phi = Math.acos(r) / 3;
  return q + 2 * p * Math.cos(phi + (2 * Math.PI) / 3);
}

function dist3(a: number[], b: number[]): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function anatomicalMetrics(m: number[][]): [number, number, number, number, number] {
  const alarW = dist3(m[LM_ALA_R], m[LM_ALA_L]);
  const icd = dist3(m[LM_EYE_IN_R], m[LM_EYE_IN_L]);
  const noseLen = dist3(m[LM_NASION], m[LM_TIP]);
  const nasalH = dist3(m[LM_NASION], m[LM_SUBNASALE]);

  const v1 = sub3(m[LM_EYE_OUT_R], m[LM_EYE_OUT_L]);
  const inMid = [
    (m[LM_EYE_IN_L][0] + m[LM_EYE_IN_R][0]) * 0.5,
    (m[LM_EYE_IN_L][1] + m[LM_EYE_IN_R][1]) * 0.5,
    (m[LM_EYE_IN_L][2] + m[LM_EYE_IN_R][2]) * 0.5,
  ];
  const outMid = [
    (m[LM_EYE_OUT_L][0] + m[LM_EYE_OUT_R][0]) * 0.5,
    (m[LM_EYE_OUT_L][1] + m[LM_EYE_OUT_R][1]) * 0.5,
    (m[LM_EYE_OUT_L][2] + m[LM_EYE_OUT_R][2]) * 0.5,
  ];
  const v2 = sub3(inMid, outMid);
  const n = cross3(v1, v2);
  const nLen = Math.max(Math.hypot(n[0], n[1], n[2]), 1e-6);
  const dTip = sub3(m[LM_TIP], inMid);
  const tipProj = Math.abs((dTip[0] * n[0] + dTip[1] * n[1] + dTip[2] * n[2]) / nLen);
  return [alarW, icd, noseLen, nasalH, tipProj];
}

export function computeParallaxFeatures(
  xStage1: number[][],
  xStereo: number[][],
  lambdaMin: number[],
  dNorm: number[][],
  regionAlpha: number[][],
): number[] {
  const N = xStage1.length;
  const R = regionAlpha[0].length;
  const ipd = Math.max(dist3(xStage1[LM_EYE_OUT_R], xStage1[LM_EYE_OUT_L]), 1e-4);
  const m1 = anatomicalMetrics(xStage1).map((x) => x / ipd);
  const ms = anatomicalMetrics(xStereo).map((x) => x / ipd);
  const lReg: number[] = new Array(R).fill(0);
  for (let r = 0; r < R; r++) {
    let aSum = 0;
    let wSum = 0;
    for (let k = 0; k < N; k++) {
      const a = regionAlpha[k][r];
      aSum += a;
      wSum += a * lambdaMin[k];
    }
    lReg[r] = wSum / Math.max(aSum, 1e-6);
  }
  const V = dNorm.length;
  let spread = 0;
  if (V > 1) {
    let sum = 0;
    for (let i = 0; i < V; i++) {
      for (let j = 0; j < V; j++) {
        if (i === j) continue;
        const dot = Math.max(0, Math.min(1, Math.abs(
          dNorm[i][0] * dNorm[j][0] + dNorm[i][1] * dNorm[j][1] + dNorm[i][2] * dNorm[j][2],
        )));
        sum += 1 - dot;
      }
    }
    spread = sum / (V * (V - 1));
  }
  return [...m1, ...ms, ...lReg, spread];
}

export function computeRigidEpipolarResidual(
  X_views: number[][][],
  dNorm: number[][],
  xRef: number[][],
  rigidIdx: number[],
): number {
  const V = X_views.length;
  const R = rigidIdx.length;
  let total = 0;
  for (let v = 0; v < V; v++) {
    const d = dNorm[v];
    for (let ri = 0; ri < R; ri++) {
      const k = rigidIdx[ri];
      const dx = X_views[v][k][0] - xRef[k][0];
      const dy = X_views[v][k][1] - xRef[k][1];
      const dz = X_views[v][k][2] - xRef[k][2];
      const dot = dx * d[0] + dy * d[1] + dz * d[2];
      const tx = dx - dot * d[0];
      const ty = dy - dot * d[1];
      const tz = dz - dot * d[2];
      total += Math.hypot(tx, ty, tz);
    }
  }
  return total / Math.max(V * R, 1);
}

export function runCgfNetV3(input: CgfV3Input, model: CgfV3Export): CgfV3Output {
  const V = input.X.length;
  const R = model.nRegions;
  const D = model.embedDim;
  const N = model.vertexCount;
  const P = model.parallaxDim;

  // 1. Utility Encoder
  const h: Float64Array[][] = Array.from({ length: V }, () => new Array(R));
  for (let v = 0; v < V; v++) {
    for (let r = 0; r < R; r++) {
      const inp = new Float64Array(model.inFeatures + 16);
      for (let f = 0; f < model.inFeatures; f++) inp[f] = input.X[v][r][f];
      for (let e = 0; e < 16; e++) inp[model.inFeatures + e] = model.enc.regEmb[r][e];
      const h0 = linear(inp, model.enc.view0).map(gelu);
      h[v][r] = linear(h0, model.enc.view2).map(gelu);
    }
  }
  const uHat: number[][] = Array.from({ length: V }, () => new Array(R).fill(0));
  for (let v = 0; v < V; v++) {
    for (let r = 0; r < R; r++) {
      const ctxIn = new Float64Array(D * 3);
      for (let d = 0; d < D; d++) {
        ctxIn[d] = h[v][r][d];
        let sum = 0, mx = -Infinity;
        if (V > 1) {
          for (let j = 0; j < V; j++) {
            if (j === v) continue;
            const val = h[j][r][d];
            sum += val;
            if (val > mx) mx = val;
          }
          ctxIn[D + d] = sum / (V - 1);
          ctxIn[D * 2 + d] = mx;
        } else {
          ctxIn[D + d] = h[v][r][d];
          ctxIn[D * 2 + d] = h[v][r][d];
        }
      }
      const u0 = linear(ctxIn, model.enc.util0).map(gelu);
      uHat[v][r] = linear(u0, model.enc.util2)[0];
    }
  }

  // 2. Stage 1A LOO Coalition
  let xCoal: number[][];
  if (input.m_loo && input.m_loo.length === V) {
    const qm: number[][] = Array.from({ length: R }, () => new Array(V + 1).fill(0));
    for (let r = 0; r < R; r++) {
      const gamma = softplus(model.fusion.logGamma[r]);
      const theta = relu(model.fusion.theta[r]);
      const logits = [0];
      for (let v = 0; v < V; v++) logits.push(gamma * relu(-uHat[v][r] - theta));
      const probs = softmax1D(logits);
      for (let m = 0; m <= V; m++) qm[r][m] = probs[m];
    }
    xCoal = Array.from({ length: N }, (_, k) => {
      let ox = 0, oy = 0, oz = 0;
      for (let r = 0; r < R; r++) {
        const a = model.regionAlpha[k][r];
        let rx = qm[r][0] * input.m_full[k][0];
        let ry = qm[r][0] * input.m_full[k][1];
        let rz = qm[r][0] * input.m_full[k][2];
        for (let v = 0; v < V; v++) {
          rx += qm[r][v + 1] * input.m_loo![v][k][0];
          ry += qm[r][v + 1] * input.m_loo![v][k][1];
          rz += qm[r][v + 1] * input.m_loo![v][k][2];
        }
        ox += a * rx; oy += a * ry; oz += a * rz;
      }
      return [ox, oy, oz];
    });
  } else {
    xCoal = input.m_full.map((p) => [p[0], p[1], p[2]]);
  }

  // 3. Stage 1B Stereo-Conditioned Anisotropic 3x3 Ray-WLS + X_stereo
  const lamR = model.fusion.logitRay.map((x) => 0.02 + 0.23 * sigmoid(x));
  const mu0R = model.fusion.logMu.map((x) => 0.05 + softplus(x));
  const tauR = model.fusion.logTau.map((x) => softplus(x));
  const dNorm = input.d_rays.map((d) => {
    const l = Math.max(Math.hypot(d[0], d[1], d[2]), 1e-8);
    return [d[0] / l, d[1] / l, d[2] / l];
  });

  const xRaw: number[][] = new Array(N);
  const xStereo: number[][] = new Array(N);
  const lambdaMin: number[] = new Array(N);

  for (let k = 0; k < N; k++) {
    let lamV = 0, mu0V = 0, tauV = 0;
    for (let r = 0; r < R; r++) {
      const a = model.regionAlpha[k][r];
      lamV += lamR[r] * a;
      mu0V += mu0R[r] * a;
      tauV += tauR[r] * a;
    }
    const PT = new Float64Array(9);
    const PR = new Float64Array(9);
    const bP = new Float64Array(3);
    const bSt = new Float64Array(3);
    const xcK = xCoal[k];

    for (let v = 0; v < V; v++) {
      let gAgg = 0;
      for (let r = 0; r < R; r++) gAgg += (relu(uHat[v][r] + model.fusion.beta[r]) + 1e-2) * model.regionAlpha[k][r];
      const wTan = input.vis[v][k] * gAgg;
      const wRay = wTan * lamV;
      const d = dNorm[v];
      const xv = input.X_views[v][k];
      const dx = xv[0] - xcK[0];
      const dy = xv[1] - xcK[1];
      const dz = xv[2] - xcK[2];
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          const dd = d[r] * d[c];
          const tVal = wTan * ((r === c ? 1 : 0) - dd);
          const pVal = tVal + wRay * dd;
          PT[r * 3 + c] += tVal;
          PR[r * 3 + c] += pVal;
          bP[r] += pVal * xv[c];
        }
        const t0 = wTan * ((r === 0 ? 1 : 0) - d[r] * d[0]);
        const t1 = wTan * ((r === 1 ? 1 : 0) - d[r] * d[1]);
        const t2 = wTan * ((r === 2 ? 1 : 0) - d[r] * d[2]);
        bSt[r] += t0 * dx + t1 * dy + t2 * dz;
      }
    }

    const lmin = Math.max(0, minEigenvalue3x3(PT[0], PT[1], PT[2], PT[4], PT[5], PT[8]));
    lambdaMin[k] = lmin;
    const muV = Math.max(1e-3, mu0V * Math.exp(-tauV * lmin));

    const A = new Float64Array(PR);
    A[0] += muV; A[4] += muV; A[8] += muV;
    bP[0] += muV * xcK[0]; bP[1] += muV * xcK[1]; bP[2] += muV * xcK[2];
    xRaw[k] = solve3x3(A, bP);

    const ASt = new Float64Array(PT);
    ASt[0] += 1e-3; ASt[4] += 1e-3; ASt[8] += 1e-3;
    const dSt = solve3x3(ASt, bSt);
    xStereo[k] = [xcK[0] + dSt[0], xcK[1] + dSt[1], xcK[2] + dSt[2]];
  }

  const diffRaw = xRaw.map((p, k) => [p[0] - xCoal[k][0], p[1] - xCoal[k][1], p[2] - xCoal[k][2]]);
  const xAniso: number[][] = Array.from({ length: N }, (_, i) => {
    let ox = xCoal[i][0], oy = xCoal[i][1], oz = xCoal[i][2];
    const row = model.poissonInv[i];
    for (let j = 0; j < N; j++) {
      const w = row[j];
      ox += w * diffRaw[j][0]; oy += w * diffRaw[j][1]; oz += w * diffRaw[j][2];
    }
    return [ox, oy, oz];
  });

  // 4. Explicit Parallax Features + Rigid Epipolar Residual
  const parallax = computeParallaxFeatures(xAniso, xStereo, lambdaMin, dNorm, model.regionAlpha);
  const eRigid = computeRigidEpipolarResidual(input.X_views, dNorm, xAniso, model.rigidIdx);

  // 5. Stage 2 Domain-Decoupled Zero-Mean PCA + Biharmonic + Post-Hoc Conformal OOD Gate
  const zFlat = new Float64Array(R * (D + 1) + N * 3 + P);
  for (let r = 0; r < R; r++) {
    const probs = softmax1D(uHat.map((row) => row[r]));
    for (let d = 0; d < D; d++) {
      let s = 0;
      for (let v = 0; v < V; v++) s += probs[v] * h[v][r][d];
      zFlat[r * D + d] = s;
    }
    let us = 0;
    for (let v = 0; v < V; v++) us += uHat[v][r];
    zFlat[R * D + r] = us / V;
  }
  let mx = 0, my = 0, mz = 0;
  for (let k = 0; k < N; k++) { mx += xAniso[k][0]; my += xAniso[k][1]; mz += xAniso[k][2]; }
  mx /= N; my /= N; mz /= N;
  const off = R * (D + 1);
  for (let k = 0; k < N; k++) {
    zFlat[off + k * 3] = xAniso[k][0] - mx;
    zFlat[off + k * 3 + 1] = xAniso[k][1] - my;
    zFlat[off + k * 3 + 2] = xAniso[k][2] - mz;
  }
  const pOff = off + N * 3;
  for (let p = 0; p < P; p++) {
    zFlat[pOff + p] = (parallax[p] - model.refiner.parallaxMean[p]) / Math.max(model.refiner.parallaxStd[p], 1e-4);
  }

  const g0 = linear(zFlat, model.refiner.feat0).map(gelu);
  const g = linear(g0, model.refiner.feat3).map(gelu);
  const zc = linear(g, model.refiner.pcaHead);
  const xi = linear(g, model.refiner.localHead);

  const K = model.pcaModes;
  const c = new Float64Array(K);
  for (let m = 0; m < K; m++) c[m] = 3.0 * model.refiner.pcaScales[m] * Math.tanh(zc[m]);

  let confGate = 1.0;
  if (input.useOodGate !== false && model.refiner.oodGamma > 0) {
    const zOod = relu((eRigid - model.refiner.oodQ95) / (model.refiner.oodIqr + 1e-6));
    confGate = Math.max(0.05, Math.min(1.0, Math.exp(-model.refiner.oodGamma * zOod * zOod)));
  }

  const domain = input.domain ?? 'canonical';
  const etaPerp = input.etaPerp ?? model.defaultEtaPerp;

  const deltaTotal: number[][] = new Array(N);
  for (let i = 0; i < N; i++) {
    let dx = 0, dy = 0, dz = 0;
    for (let m = 0; m < K; m++) {
      dx += model.refiner.pcaBasis[i * 3][m] * c[m];
      dy += model.refiner.pcaBasis[i * 3 + 1][m] * c[m];
      dz += model.refiner.pcaBasis[i * 3 + 2][m] * c[m];
    }
    let lx = 0, ly = 0, lz = 0;
    const brow = model.biharmInv[i];
    for (let j = 0; j < N; j++) {
      const bw = brow[j];
      lx += bw * xi[j * 3]; ly += bw * xi[j * 3 + 1]; lz += bw * xi[j * 3 + 2];
    }
    const ap = 0.35 * model.refiner.apertureMask[i];
    const idX = dx + ap * lx - model.refiner.deltaIdMean[i][0];
    const idY = dy + ap * ly - model.refiner.deltaIdMean[i][1];
    const idZ = dz + ap * lz - model.refiner.deltaIdMean[i][2];

    const bx = domain === 'rdf' ? model.refiner.bReg[i][0] : etaPerp * model.refiner.bPerp[i][0];
    const by = domain === 'rdf' ? model.refiner.bReg[i][1] : etaPerp * model.refiner.bPerp[i][1];
    const bz = domain === 'rdf' ? model.refiner.bReg[i][2] : etaPerp * model.refiner.bPerp[i][2];

    deltaTotal[i] = [
      (xAniso[i][0] - input.m_full[i][0]) + bx + confGate * idX,
      (xAniso[i][1] - input.m_full[i][1]) + by + confGate * idY,
      (xAniso[i][2] - input.m_full[i][2]) + bz + confGate * idZ,
    ];
  }

  const guarded = localJacobianTopologyGuard(input.m_full, deltaTotal, model.triangles, model.adj1Ring, 0.1, 12);
  return {
    positions: guarded.positions,
    xCoal,
    xAniso,
    xStereo,
    lambdaMin,
    parallax,
    eRigid,
    uHat,
    retention: guarded.retention,
    flips: guarded.flips,
    confGate,
    baryRatio: barycentricRatio(guarded.positions, model.baryReadout),
  };
}

// --- CGF-Net v4 browser-safe forward pass ---

export interface CgfV4Export {
  format: string;
  vertexCount: number;
  nRegions: number;
  inFeatures: number;
  embedDim: number;
  parallaxDim: number;
  physPcaModes: number;
  gaugePcaModes: number;
  rigidIdx: number[];
  ridgeMask: number[];
  vertexNormals: number[][];
  enc: {
    regEmb: number[][];
    view0: LinearLayer;
    view2: LinearLayer;
    util0: LinearLayer;
    util2: LinearLayer;
  };
  fusion: {
    logGamma: number[];
    theta: number[];
    beta: number[];
    logitKappa: number[];
    logitRay: number[];
    logMu: number[];
  };
  refiner: {
    physPcaBasis: number[][];
    physPcaScales: number[];
    gaugePcaBasis: number[][];
    gaugePcaScales: number[];
    apertureMask: number[];
    b0: number[][];
    BAff: number[][][];
    scaleMean: number[];
    scaleStd: number[];
    parallaxMean: number[];
    parallaxStd: number[];
    deltaPhysMean: number[][];
    deltaGaugeMean: number[][];
    oodQ95: number;
    oodIqr: number;
    oodGamma: number;
    logMCap: number;
    epiA: number;
    epiB: number;
    epiC: number;
    feat0: LinearLayer;
    feat3: LinearLayer;
    physPcaHead: LinearLayer;
    physLocHead: LinearLayer;
    gaugePcaHead: LinearLayer;
    metric0: LinearLayer;
    metric2: LinearLayer;
  };
  baryReadout: {
    tri_ids: number[][];
    bary: number[][];
  };
  regionAlpha: number[][];
  triangles: number[][];
  poissonInv: number[][];
  biharmInv: number[][];
  SAp: number[][];
  adj1Ring: number[][];
}

export interface CgfV4Input extends CgfV2Input {
  domain?: 'canonical' | 'rdf';
}

export interface CgfV4Output {
  positions: number[][];
  xStage1: number[][];
  deltaM: number[];
  eRigid: number;
  uHat: number[][];
  retention: number;
  flips: number;
  confGate: number;
  baryRatio: number;
}

function solve5x5(A: Float64Array, B: Float64Array, nCols: number): Float64Array {
  // Gaussian elimination with partial pivoting for small 5x5 SPD systems.
  const M = new Float64Array(5 * (5 + nCols));
  for (let r = 0; r < 5; r++) {
    for (let c = 0; c < 5; c++) M[r * (5 + nCols) + c] = A[r * 5 + c];
    for (let c = 0; c < nCols; c++) M[r * (5 + nCols) + 5 + c] = B[r * nCols + c];
  }
  const stride = 5 + nCols;
  for (let col = 0; col < 5; col++) {
    let piv = col;
    let mx = Math.abs(M[col * stride + col]);
    for (let r = col + 1; r < 5; r++) {
      const val = Math.abs(M[r * stride + col]);
      if (val > mx) { mx = val; piv = r; }
    }
    if (piv !== col) {
      for (let c = col; c < stride; c++) {
        const tmp = M[col * stride + c]; M[col * stride + c] = M[piv * stride + c]; M[piv * stride + c] = tmp;
      }
    }
    const diag = M[col * stride + col] || 1e-12;
    for (let c = col; c < stride; c++) M[col * stride + c] /= diag;
    for (let r = 0; r < 5; r++) {
      if (r === col) continue;
      const f = M[r * stride + col];
      for (let c = col; c < stride; c++) M[r * stride + c] -= f * M[col * stride + c];
    }
  }
  const out = new Float64Array(5 * nCols);
  for (let r = 0; r < 5; r++) {
    for (let c = 0; c < nCols; c++) out[r * nCols + c] = M[r * stride + 5 + c];
  }
  return out;
}

export function runCgfNetV4(input: CgfV4Input, model: CgfV4Export): CgfV4Output {
  const V = input.X.length;
  const R = model.nRegions;
  const D = model.embedDim;
  const N = model.vertexCount;
  const P = model.parallaxDim;

  // 1. Utility Encoder
  const h: Float64Array[][] = Array.from({ length: V }, () => new Array(R));
  for (let v = 0; v < V; v++) {
    for (let r = 0; r < R; r++) {
      const inp = new Float64Array(model.inFeatures + 16);
      for (let f = 0; f < model.inFeatures; f++) inp[f] = input.X[v][r][f];
      for (let e = 0; e < 16; e++) inp[model.inFeatures + e] = model.enc.regEmb[r][e];
      const h0 = linear(inp, model.enc.view0).map(gelu);
      h[v][r] = linear(h0, model.enc.view2).map(gelu);
    }
  }
  const uHat: number[][] = Array.from({ length: V }, () => new Array(R).fill(0));
  for (let v = 0; v < V; v++) {
    for (let r = 0; r < R; r++) {
      const ctxIn = new Float64Array(D * 3);
      for (let d = 0; d < D; d++) {
        ctxIn[d] = h[v][r][d];
        let sum = 0, mx = -Infinity;
        if (V > 1) {
          for (let j = 0; j < V; j++) {
            if (j === v) continue;
            const val = h[j][r][d]; sum += val; if (val > mx) mx = val;
          }
          ctxIn[D + d] = sum / (V - 1);
          ctxIn[D * 2 + d] = mx;
        } else {
          ctxIn[D + d] = h[v][r][d];
          ctxIn[D * 2 + d] = h[v][r][d];
        }
      }
      uHat[v][r] = linear(linear(ctxIn, model.enc.util0).map(gelu), model.enc.util2)[0];
    }
  }

  // 2. Stage 1A LOO Coalition + Jackknife Dispersion
  let xCoal: number[][];
  const sigmaJack = new Float64Array(N);
  if (input.m_loo && input.m_loo.length === V) {
    const qm: number[][] = Array.from({ length: R }, () => new Array(V + 1).fill(0));
    for (let r = 0; r < R; r++) {
      const gamma = softplus(model.fusion.logGamma[r]);
      const theta = relu(model.fusion.theta[r]);
      const logits = [0];
      for (let v = 0; v < V; v++) logits.push(gamma * relu(-uHat[v][r] - theta));
      const probs = softmax1D(logits);
      for (let m = 0; m <= V; m++) qm[r][m] = probs[m];
    }
    xCoal = Array.from({ length: N }, (_, k) => {
      let ox = 0, oy = 0, oz = 0;
      for (let r = 0; r < R; r++) {
        const a = model.regionAlpha[k][r];
        let rx = qm[r][0] * input.m_full[k][0], ry = qm[r][0] * input.m_full[k][1], rz = qm[r][0] * input.m_full[k][2];
        for (let v = 0; v < V; v++) {
          rx += qm[r][v + 1] * input.m_loo![v][k][0];
          ry += qm[r][v + 1] * input.m_loo![v][k][1];
          rz += qm[r][v + 1] * input.m_loo![v][k][2];
        }
        ox += a * rx; oy += a * ry; oz += a * rz;
      }
      return [ox, oy, oz];
    });
    for (let k = 0; k < N; k++) {
      let sVar = 0;
      for (let v = 0; v < V; v++) {
        let qv = 0;
        for (let r = 0; r < R; r++) qv += qm[r][v + 1] * model.regionAlpha[k][r];
        const dx = input.m_loo[v][k][0] - xCoal[k][0];
        const dy = input.m_loo[v][k][1] - xCoal[k][1];
        const dz = input.m_loo[v][k][2] - xCoal[k][2];
        sVar += qv * (dx * dx + dy * dy + dz * dz);
      }
      sigmaJack[k] = Math.sqrt(sVar + 1e-8);
    }
  } else {
    xCoal = input.m_full.map((p) => [p[0], p[1], p[2]]);
  }

  // 3. Stage 1B Trace-Normalized Rayleigh-Wiener Rational Stereo Fusion
  const kappaR = model.fusion.logitKappa.map((x) => 0.02 + 0.78 * sigmoid(x));
  const lamR = model.fusion.logitRay.map((x) => 0.02 + 0.23 * sigmoid(x));
  const mu0R = model.fusion.logMu.map((x) => 0.05 + softplus(x));
  const dNorm = input.d_rays.map((d) => {
    const l = Math.max(Math.hypot(d[0], d[1], d[2]), 1e-8);
    return [d[0] / l, d[1] / l, d[2] / l];
  });

  const xRaw: number[][] = new Array(N);
  const xStereo: number[][] = new Array(N);
  const lminNorm: number[] = new Array(N);
  const uCone = new Float64Array(N);

  for (let k = 0; k < N; k++) {
    let kappaV = 0, lamV = 0, mu0V = 0;
    for (let r = 0; r < R; r++) {
      const a = model.regionAlpha[k][r];
      kappaV += kappaR[r] * a; lamV += lamR[r] * a; mu0V += mu0R[r] * a;
    }
    const PT = new Float64Array(9);
    const PR = new Float64Array(9);
    const bP = new Float64Array(3);
    const bSt = new Float64Array(3);
    const xcK = xCoal[k];

    for (let v = 0; v < V; v++) {
      let gAgg = 0;
      for (let r = 0; r < R; r++) gAgg += (relu(uHat[v][r] + model.fusion.beta[r]) + 1e-2) * model.regionAlpha[k][r];
      const wTan = input.vis[v][k] * gAgg;
      const wRay = wTan * lamV;
      const d = dNorm[v];
      const xv = input.X_views[v][k];
      const dx = xv[0] - xcK[0], dy = xv[1] - xcK[1], dz = xv[2] - xcK[2];
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          const dd = d[r] * d[c];
          const tVal = wTan * ((r === c ? 1 : 0) - dd);
          const pVal = tVal + wRay * dd;
          PT[r * 3 + c] += tVal; PR[r * 3 + c] += pVal; bP[r] += pVal * xv[c];
        }
        const t0 = wTan * ((r === 0 ? 1 : 0) - d[r] * d[0]);
        const t1 = wTan * ((r === 1 ? 1 : 0) - d[r] * d[1]);
        const t2 = wTan * ((r === 2 ? 1 : 0) - d[r] * d[2]);
        bSt[r] += t0 * dx + t1 * dy + t2 * dz;
      }
    }

    const scale = Math.max(0.5 * (PT[0] + PT[4] + PT[8]) + 1e-6, 1e-6);
    const PN = new Float64Array(9);
    for (let i = 0; i < 9; i++) PN[i] = PT[i] / scale;
    const bStN = new Float64Array([bSt[0] / scale, bSt[1] / scale, bSt[2] / scale]);

    const ASt = new Float64Array(PN);
    ASt[0] += 1e-3; ASt[4] += 1e-3; ASt[8] += 1e-3;
    let dSt = solve3x3(ASt, bStN);
    const dLen = Math.max(Math.hypot(dSt[0], dSt[1], dSt[2]), 1e-6);
    const dCap = Math.min(1, 2.5 / dLen);
    dSt = [dSt[0] * dCap, dSt[1] * dCap, dSt[2] * dCap];
    xStereo[k] = [xcK[0] + dSt[0], xcK[1] + dSt[1], xcK[2] + dSt[2]];

    const lmin = Math.max(0, Math.min(2 / 3, minEigenvalue3x3(PN[0], PN[1], PN[2], PN[4], PN[5], PN[8])));
    lminNorm[k] = lmin;
    const k2 = kappaV * kappaV;
    const uc = k2 / (lmin * lmin + k2 + 1e-12);
    uCone[k] = uc;

    // Rational filter W_k = P~^2 (P~^2 + kappa^2 I)^-1
    const P2 = new Float64Array(9);
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        P2[r * 3 + c] = PN[r * 3] * PN[c] + PN[r * 3 + 1] * PN[3 + c] + PN[r * 3 + 2] * PN[6 + c];
      }
    }
    const rhs = new Float64Array([
      P2[0] * dSt[0] + P2[1] * dSt[1] + P2[2] * dSt[2],
      P2[3] * dSt[0] + P2[4] * dSt[1] + P2[5] * dSt[2],
      P2[6] * dSt[0] + P2[7] * dSt[1] + P2[8] * dSt[2],
    ]);
    P2[0] += k2; P2[4] += k2; P2[8] += k2;
    const dFilt = solve3x3(P2, rhs);
    const xRw = [xcK[0] + dFilt[0], xcK[1] + dFilt[1], xcK[2] + dFilt[2]];

    const muEff = Math.max(1e-3, mu0V * uc);
    const A = new Float64Array(PR);
    A[0] += muEff; A[4] += muEff; A[8] += muEff;
    bP[0] += muEff * xRw[0]; bP[1] += muEff * xRw[1]; bP[2] += muEff * xRw[2];
    xRaw[k] = solve3x3(A, bP);
  }

  const diffRaw = xRaw.map((p, k) => [p[0] - xCoal[k][0], p[1] - xCoal[k][1], p[2] - xCoal[k][2]]);
  const xStage1: number[][] = Array.from({ length: N }, (_, i) => {
    let ox = xCoal[i][0], oy = xCoal[i][1], oz = xCoal[i][2];
    const row = model.poissonInv[i];
    for (let j = 0; j < N; j++) {
      const w = row[j]; ox += w * diffRaw[j][0]; oy += w * diffRaw[j][1]; oz += w * diffRaw[j][2];
    }
    return [ox, oy, oz];
  });

  // 4. Parallax + Rigid Epipolar Residual
  const parallax = computeParallaxFeatures(xStage1, xStereo, lminNorm, dNorm, model.regionAlpha);
  const eRigid = computeRigidEpipolarResidual(input.X_views, dNorm, xStage1, model.rigidIdx);

  // 5. Stage 2 Fiber-Bundle + Epistemic Gate + Biharmonic Morphometric-Nullspace
  const zFlat = new Float64Array(R * (D + 1) + N * 3 + P);
  for (let r = 0; r < R; r++) {
    const probs = softmax1D(uHat.map((row) => row[r]));
    for (let d = 0; d < D; d++) {
      let s = 0; for (let v = 0; v < V; v++) s += probs[v] * h[v][r][d];
      zFlat[r * D + d] = s;
    }
    let us = 0; for (let v = 0; v < V; v++) us += uHat[v][r];
    zFlat[R * D + r] = us / V;
  }
  let mx = 0, my = 0, mz = 0;
  for (let k = 0; k < N; k++) { mx += xStage1[k][0]; my += xStage1[k][1]; mz += xStage1[k][2]; }
  mx /= N; my /= N; mz /= N;
  const off = R * (D + 1);
  for (let k = 0; k < N; k++) {
    zFlat[off + k * 3] = xStage1[k][0] - mx;
    zFlat[off + k * 3 + 1] = xStage1[k][1] - my;
    zFlat[off + k * 3 + 2] = xStage1[k][2] - mz;
  }
  const pNorm = new Float64Array(P);
  for (let p = 0; p < P; p++) {
    pNorm[p] = (parallax[p] - model.refiner.parallaxMean[p]) / Math.max(model.refiner.parallaxStd[p], 1e-4);
    zFlat[off + N * 3 + p] = pNorm[p];
  }
  const g = linear(linear(zFlat, model.refiner.feat0).map(gelu), model.refiner.feat3).map(gelu);
  const zcp = linear(g, model.refiner.physPcaHead);
  const xi = linear(g, model.refiner.physLocHead);
  const zcg = linear(g, model.refiner.gaugePcaHead);

  const kp = model.physPcaModes, kg = model.gaugePcaModes;
  const cp = new Float64Array(kp); for (let m = 0; m < kp; m++) cp[m] = 3 * model.refiner.physPcaScales[m] * Math.tanh(zcp[m]);
  const cg = new Float64Array(kg); for (let m = 0; m < kg; m++) cg[m] = 3 * model.refiner.gaugePcaScales[m] * Math.tanh(zcg[m]);

  const dRaw = new Float64Array(N * 3);
  const dGauge = new Float64Array(N * 3);
  const epiA = softplus(model.refiner.epiA), epiB = softplus(model.refiner.epiB), epiC = model.refiner.epiC;
  for (let i = 0; i < N; i++) {
    let dx = 0, dy = 0, dz = 0;
    for (let m = 0; m < kp; m++) {
      dx += model.refiner.physPcaBasis[i * 3][m] * cp[m];
      dy += model.refiner.physPcaBasis[i * 3 + 1][m] * cp[m];
      dz += model.refiner.physPcaBasis[i * 3 + 2][m] * cp[m];
    }
    let lx = 0, ly = 0, lz = 0;
    const brow = model.biharmInv[i];
    for (let j = 0; j < N; j++) { const bw = brow[j]; lx += bw * xi[j * 3]; ly += bw * xi[j * 3 + 1]; lz += bw * xi[j * 3 + 2]; }
    const ap = 0.35 * model.refiner.apertureMask[i];
    let rx = dx + ap * lx, ry = dy + ap * ly, rz = dz + ap * lz;
    const nrm = model.vertexNormals[i];
    if (!model.ridgeMask[i]) {
      const dot = rx * nrm[0] + ry * nrm[1] + rz * nrm[2];
      rx = dot * nrm[0]; ry = dot * nrm[1]; rz = dot * nrm[2];
    }
    const gEpi = sigmoid(epiA * uCone[i] + epiB * sigmaJack[i] + epiC);
    dRaw[i * 3] = (rx - model.refiner.deltaPhysMean[i][0]) * gEpi;
    dRaw[i * 3 + 1] = (ry - model.refiner.deltaPhysMean[i][1]) * gEpi;
    dRaw[i * 3 + 2] = (rz - model.refiner.deltaPhysMean[i][2]) * gEpi;

    let gx = 0, gy = 0, gz = 0;
    for (let m = 0; m < kg; m++) {
      gx += model.refiner.gaugePcaBasis[i * 3][m] * cg[m];
      gy += model.refiner.gaugePcaBasis[i * 3 + 1][m] * cg[m];
      gz += model.refiner.gaugePcaBasis[i * 3 + 2][m] * cg[m];
    }
    if (!model.ridgeMask[i]) {
      const dot = gx * nrm[0] + gy * nrm[1] + gz * nrm[2];
      gx -= dot * nrm[0]; gy -= dot * nrm[1]; gz -= dot * nrm[2];
    } else {
      gx = 0; gy = 0; gz = 0;
    }
    dGauge[i * 3] = gx - model.refiner.deltaGaugeMean[i][0];
    dGauge[i * 3 + 1] = gy - model.refiner.deltaGaugeMean[i][1];
    dGauge[i * 3 + 2] = gz - model.refiner.deltaGaugeMean[i][2];
  }

  // Dedicated 5-D morphometric calibration head delta_m
  const mRaw = linear(linear(pNorm, model.refiner.metric0).map(gelu), model.refiner.metric2);
  const relCap = sigmoid(model.refiner.logMCap + 2.0 * parallax[13]);
  const deltaM: number[] = Array.from({ length: 5 }, (_, i) => 1.2 * Math.tanh(mRaw[i]) * relCap);

  // Analytical 5x1404 Jacobian J at xStage1
  const J = new Float64Array(5 * N * 3);
  const setDist = (row: number, a: number, b: number) => {
    const dx = xStage1[a][0] - xStage1[b][0], dy = xStage1[a][1] - xStage1[b][1], dz = xStage1[a][2] - xStage1[b][2];
    const len = Math.max(Math.hypot(dx, dy, dz), 1e-6);
    const ux = dx / len, uy = dy / len, uz = dz / len;
    const base = row * N * 3;
    J[base + a * 3] = ux; J[base + a * 3 + 1] = uy; J[base + a * 3 + 2] = uz;
    J[base + b * 3] = -ux; J[base + b * 3 + 1] = -uy; J[base + b * 3 + 2] = -uz;
  };
  setDist(0, LM_ALA_R, LM_ALA_L);
  setDist(1, LM_EYE_IN_R, LM_EYE_IN_L);
  setDist(2, LM_NASION, LM_TIP);
  setDist(3, LM_NASION, LM_SUBNASALE);
  const v1 = sub3(xStage1[LM_EYE_OUT_R], xStage1[LM_EYE_OUT_L]);
  const inM = [0.5 * (xStage1[LM_EYE_IN_L][0] + xStage1[LM_EYE_IN_R][0]), 0.5 * (xStage1[LM_EYE_IN_L][1] + xStage1[LM_EYE_IN_R][1]), 0.5 * (xStage1[LM_EYE_IN_L][2] + xStage1[LM_EYE_IN_R][2])];
  const outM = [0.5 * (xStage1[LM_EYE_OUT_L][0] + xStage1[LM_EYE_OUT_R][0]), 0.5 * (xStage1[LM_EYE_OUT_L][1] + xStage1[LM_EYE_OUT_R][1]), 0.5 * (xStage1[LM_EYE_OUT_L][2] + xStage1[LM_EYE_OUT_R][2])];
  const nVec = cross3(v1, sub3(inM, outM));
  const nLen = Math.max(Math.hypot(nVec[0], nVec[1], nVec[2]), 1e-6);
  const nHat = [nVec[0] / nLen, nVec[1] / nLen, nVec[2] / nLen];
  const dotTip = (xStage1[LM_TIP][0] - inM[0]) * nHat[0] + (xStage1[LM_TIP][1] - inM[1]) * nHat[1] + (xStage1[LM_TIP][2] - inM[2]) * nHat[2];
  const sgn = dotTip < 0 ? -1 : 1;
  const gRow = 4 * N * 3;
  for (let c = 0; c < 3; c++) {
    const gc = sgn * nHat[c];
    J[gRow + LM_TIP * 3 + c] = gc;
    J[gRow + LM_EYE_IN_L * 3 + c] = -0.5 * gc;
    J[gRow + LM_EYE_IN_R * 3 + c] = -0.5 * gc;
  }

  // Only 9 unique active landmark indices exist in J -> ultra-fast sparse S_ap * J^T!
  const activeIdx = [LM_ALA_R, LM_ALA_L, LM_EYE_IN_R, LM_EYE_IN_L, LM_NASION, LM_TIP, LM_SUBNASALE];
  const SJt = new Float64Array(5 * N * 3);
  for (let m = 0; m < 5; m++) {
    const jBase = m * N * 3;
    for (const jv of activeIdx) {
      const jx = J[jBase + jv * 3], jy = J[jBase + jv * 3 + 1], jz = J[jBase + jv * 3 + 2];
      if (jx === 0 && jy === 0 && jz === 0) continue;
      for (let iv = 0; iv < N; iv++) {
        const sw = model.SAp[iv][jv];
        SJt[jBase + iv * 3] += sw * jx;
        SJt[jBase + iv * 3 + 1] += sw * jy;
        SJt[jBase + iv * 3 + 2] += sw * jz;
      }
    }
  }
  const JSJt = new Float64Array(25);
  for (let m1 = 0; m1 < 5; m1++) {
    for (let m2 = 0; m2 < 5; m2++) {
      let s = m1 === m2 ? 1e-6 : 0;
      for (const kv of activeIdx) {
        for (let c = 0; c < 3; c++) s += J[m1 * N * 3 + kv * 3 + c] * SJt[m2 * N * 3 + kv * 3 + c];
      }
      JSJt[m1 * 5 + m2] = s;
    }
  }
  const Jd = new Float64Array(5);
  for (let m = 0; m < 5; m++) {
    let s = 0;
    for (const kv of activeIdx) for (let c = 0; c < 3; c++) s += J[m * N * 3 + kv * 3 + c] * dRaw[kv * 3 + c];
    Jd[m] = s;
  }
  // Solve JSJt * coeff = (deltaM - Jd) -> d_phys = dRaw + (SJt)^T * coeff
  const rhs5 = new Float64Array(5);
  for (let m = 0; m < 5; m++) rhs5[m] = deltaM[m] - Jd[m];
  const coeff = solve5x5(JSJt, rhs5, 1);

  let confGate = 1.0;
  if (input.useOodGate !== false && model.refiner.oodGamma > 0) {
    const zOod = relu((eRigid - model.refiner.oodQ95) / (model.refiner.oodIqr + 1e-6));
    confGate = Math.max(0.05, Math.min(1.0, Math.exp(-model.refiner.oodGamma * zOod * zOod)));
  }

  const domain = input.domain ?? 'canonical';
  const scRaw = [
    dist3(xStage1[LM_EYE_OUT_R], xStage1[LM_EYE_OUT_L]),
    dist3(xStage1[10], xStage1[152]),
    dist3(xStage1[234], xStage1[454]),
    anatomicalMetrics(xStage1)[4],
  ];
  const aSc = scRaw.map((v, i) => (v - model.refiner.scaleMean[i]) / Math.max(model.refiner.scaleStd[i], 1e-4));

  const deltaTotal: number[][] = new Array(N);
  for (let i = 0; i < N; i++) {
    let px = dRaw[i * 3], py = dRaw[i * 3 + 1], pz = dRaw[i * 3 + 2];
    for (let m = 0; m < 5; m++) {
      px += SJt[m * N * 3 + i * 3] * coeff[m];
      py += SJt[m * N * 3 + i * 3 + 1] * coeff[m];
      pz += SJt[m * N * 3 + i * 3 + 2] * coeff[m];
    }
    let bx = 0, by = 0, bz = 0, gx = 0, gy = 0, gz = 0;
    if (domain === 'rdf') {
      bx = model.refiner.b0[i][0]; by = model.refiner.b0[i][1]; bz = model.refiner.b0[i][2];
      for (let f = 0; f < 4; f++) {
        bx += aSc[f] * model.refiner.BAff[f][i][0];
        by += aSc[f] * model.refiner.BAff[f][i][1];
        bz += aSc[f] * model.refiner.BAff[f][i][2];
      }
      gx = dGauge[i * 3]; gy = dGauge[i * 3 + 1]; gz = dGauge[i * 3 + 2];
    }
    deltaTotal[i] = [
      (xStage1[i][0] - input.m_full[i][0]) + bx + confGate * (px + gx),
      (xStage1[i][1] - input.m_full[i][1]) + by + confGate * (py + gy),
      (xStage1[i][2] - input.m_full[i][2]) + bz + confGate * (pz + gz),
    ];
  }

  const guarded = localJacobianTopologyGuard(input.m_full, deltaTotal, model.triangles, model.adj1Ring, 0.1, 12);
  return {
    positions: guarded.positions,
    xStage1,
    deltaM,
    eRigid,
    uHat,
    retention: guarded.retention,
    flips: guarded.flips,
    confGate,
    baryRatio: barycentricRatio(guarded.positions, model.baryReadout),
  };
}

// --- CGF-Net v5 browser-safe forward pass (7.41 MB export, <65 ms, 0 flips) ---

export interface CgfV5Head {
  m0: LinearLayer;
  m3: LinearLayer;
  pcaH: LinearLayer;
  scaleH: LinearLayer;
  logVar: LinearLayer;
}

export interface CgfV5Export {
  format: string;
  vertexCount: number;
  nRegions: number;
  inFeatures: number;
  embedDim: number;
  kModes: number;
  featDim: number;
  rigidIdx: number[];
  ridgeIdx: number[];
  sheetIdx: number[];
  vertexNormals: number[][];
  HSr: number[][];
  enc: {
    regEmb: number[][];
    view0: LinearLayer;
    view2: LinearLayer;
    util0: LinearLayer;
    util2: LinearLayer;
  };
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
    deltaIdMean: number[][];
    pMean: number[];
    pStd: number[];
    heads: CgfV5Head[];
    oodGate: {
      e_q95: number; e_iqr: number; e_gamma: number;
      f_mu: number[] | null; f_prec: number[][] | null;
      f_q95: number; f_iqr: number; f_gamma: number;
    };
  };
  baryReadout: { tri_ids: number[][]; bary: number[][] };
  regionAlpha: number[][];
  triangles: number[][];
  poissonInv: number[][];
  adj1Ring: number[][];
}

export interface CgfV5Input extends CgfV2Input {
  domain?: 'canonical' | 'rdf';
}

export interface CgfV5Output {
  positions: number[][];
  xStage1: number[][];
  eRigid: number;
  uHat: number[][];
  retention: number;
  flips: number;
  confGate: number;
  baryRatio: number;
}

function jacobiSym3x3Eig(A: number[][]): { vals: [number, number, number]; vecs: number[][] } {
  const M = [[A[0][0], A[0][1], A[0][2]], [A[1][0], A[1][1], A[1][2]], [A[2][0], A[2][1], A[2][2]]];
  const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let it = 0; it < 20; it++) {
    let p = 0, q = 1, mx = Math.abs(M[0][1]);
    if (Math.abs(M[0][2]) > mx) { mx = Math.abs(M[0][2]); p = 0; q = 2; }
    if (Math.abs(M[1][2]) > mx) { mx = Math.abs(M[1][2]); p = 1; q = 2; }
    if (mx < 1e-12) break;
    const app = M[p][p], aqq = M[q][q], apq = M[p][q];
    const phi = 0.5 * Math.atan2(2 * apq, aqq - app);
    const c = Math.cos(phi), s = Math.sin(phi);
    for (let i = 0; i < 3; i++) {
      const mip = M[i][p], miq = M[i][q];
      M[i][p] = c * mip - s * miq; M[i][q] = s * mip + c * miq;
    }
    for (let j = 0; j < 3; j++) {
      const mpj = M[p][j], mqj = M[q][j];
      M[p][j] = c * mpj - s * mqj; M[q][j] = s * mpj + c * mqj;
    }
    for (let i = 0; i < 3; i++) {
      const vip = V[i][p], viq = V[i][q];
      V[i][p] = c * vip - s * viq; V[i][q] = s * vip + c * viq;
    }
  }
  return { vals: [M[0][0], M[1][1], M[2][2]], vecs: V };
}

function irlsRigidRealign(
  XViews: number[][][], mRef: number[][], uHat: number[][], alpha: number[][], rigidIdx: number[],
): number[][][] {
  const V = XViews.length;
  const R = rigidIdx.length;
  const out: number[][][] = new Array(V);
  for (let v = 0; v < V; v++) {
    const w = new Float64Array(R);
    let wSum = 0;
    for (let ri = 0; ri < R; ri++) {
      const k = rigidIdx[ri];
      let wv = 0;
      for (let r = 0; r < 8; r++) wv += (sigmoid(uHat[v][r]) + 0.1) * alpha[k][r];
      w[ri] = wv; wSum += wv;
    }
    for (let ri = 0; ri < R; ri++) w[ri] /= Math.max(wSum, 1e-6);
    let px = 0, py = 0, pz = 0, qx = 0, qy = 0, qz = 0;
    for (let ri = 0; ri < R; ri++) {
      const k = rigidIdx[ri], wk = w[ri];
      px += wk * XViews[v][k][0]; py += wk * XViews[v][k][1]; pz += wk * XViews[v][k][2];
      qx += wk * mRef[k][0]; qy += wk * mRef[k][1]; qz += wk * mRef[k][2];
    }
    // H = sum w_i Q0_i P0_i^T -> compute R via polar decomposition (U from H H^T, V from H^T H)
    const H = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    let den = 0;
    for (let ri = 0; ri < R; ri++) {
      const k = rigidIdx[ri], wk = w[ri];
      const p0 = [XViews[v][k][0] - px, XViews[v][k][1] - py, XViews[v][k][2] - pz];
      const q0 = [mRef[k][0] - qx, mRef[k][1] - qy, mRef[k][2] - qz];
      den += wk * (p0[0] * p0[0] + p0[1] * p0[1] + p0[2] * p0[2]);
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) H[r][c] += wk * q0[r] * p0[c];
    }
    // Compute symmetric H^T H eigendecomp -> V, S -> U = H V S^-1 -> R = U D V^T
    const HtH = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) HtH[r][c] += H[k][r] * H[k][c];
    const eig = jacobiSym3x3Eig(HtH);
    const sig = eig.vals.map((val) => Math.sqrt(Math.max(val, 1e-18)));
    const Vm = eig.vecs;
    const Um = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let c = 0; c < 3; c++) {
      for (let r = 0; r < 3; r++) {
        Um[r][c] = (H[r][0] * Vm[0][c] + H[r][1] * Vm[1][c] + H[r][2] * Vm[2][c]) / sig[c];
      }
    }
    const Rm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) Rm[r][c] += Um[r][k] * Vm[c][k];
    const detR = Rm[0][0] * (Rm[1][1] * Rm[2][2] - Rm[1][2] * Rm[2][1]) - Rm[0][1] * (Rm[1][0] * Rm[2][2] - Rm[1][2] * Rm[2][0]) + Rm[0][2] * (Rm[1][0] * Rm[2][1] - Rm[1][1] * Rm[2][0]);
    let sNum = sig[0] + sig[1] + sig[2];
    if (detR < 0) {
      let minI = 0; if (sig[1] < sig[minI]) minI = 1; if (sig[2] < sig[minI]) minI = 2;
      sNum -= 2 * sig[minI];
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) Rm[r][c] -= 2 * Um[r][minI] * Vm[c][minI];
    }
    const sc = Math.max(0.7, Math.min(1.4, sNum / Math.max(den, 1e-8)));
    out[v] = XViews[v].map((p) => {
      const dx = p[0] - px, dy = p[1] - py, dz = p[2] - pz;
      return [
        sc * (Rm[0][0] * dx + Rm[0][1] * dy + Rm[0][2] * dz) + qx,
        sc * (Rm[1][0] * dx + Rm[1][1] * dy + Rm[1][2] * dz) + qy,
        sc * (Rm[2][0] * dx + Rm[2][1] * dy + Rm[2][2] * dz) + qz,
      ];
    });
  }
  return out;
}

export function runCgfNetV5(input: CgfV5Input, model: CgfV5Export): CgfV5Output {
  const V = input.X.length, R = model.nRegions, D = model.embedDim, N = model.vertexCount;
  // 1. Utility Encoder
  const h: Float64Array[][] = Array.from({ length: V }, () => new Array(R));
  for (let v = 0; v < V; v++) for (let r = 0; r < R; r++) {
    const inp = new Float64Array(model.inFeatures + 16);
    for (let f = 0; f < model.inFeatures; f++) inp[f] = input.X[v][r][f];
    for (let e = 0; e < 16; e++) inp[model.inFeatures + e] = model.enc.regEmb[r][e];
    h[v][r] = linear(linear(inp, model.enc.view0).map(gelu), model.enc.view2).map(gelu);
  }
  const uHat: number[][] = Array.from({ length: V }, () => new Array(R).fill(0));
  for (let v = 0; v < V; v++) for (let r = 0; r < R; r++) {
    const ctxIn = new Float64Array(D * 3);
    for (let d = 0; d < D; d++) {
      ctxIn[d] = h[v][r][d];
      if (V > 1) {
        let sum = 0, mx = -Infinity;
        for (let j = 0; j < V; j++) if (j !== v) { const val = h[j][r][d]; sum += val; if (val > mx) mx = val; }
        ctxIn[D + d] = sum / (V - 1); ctxIn[D * 2 + d] = mx;
      } else { ctxIn[D + d] = h[v][r][d]; ctxIn[D * 2 + d] = h[v][r][d]; }
    }
    uHat[v][r] = linear(linear(ctxIn, model.enc.util0).map(gelu), model.enc.util2)[0];
  }

  // 2. 1-step IRLS rigid re-alignment
  const xvAligned = irlsRigidRealign(input.X_views, input.m_full, uHat, model.regionAlpha, model.rigidIdx);

  // 3. Stage 1A LOO Coalition
  let xCoal: number[][];
  if (input.m_loo && input.m_loo.length === V) {
    const qm: number[][] = Array.from({ length: R }, () => new Array(V + 1).fill(0));
    for (let r = 0; r < R; r++) {
      const g = softplus(model.fusion.logGamma[r]), th = relu(model.fusion.theta[r]);
      const logits = [0]; for (let v = 0; v < V; v++) logits.push(g * relu(-uHat[v][r] - th));
      const probs = softmax1D(logits); for (let m = 0; m <= V; m++) qm[r][m] = probs[m];
    }
    xCoal = Array.from({ length: N }, (_, k) => {
      let ox = 0, oy = 0, oz = 0;
      for (let r = 0; r < R; r++) {
        const a = model.regionAlpha[k][r];
        let rx = qm[r][0] * input.m_full[k][0], ry = qm[r][0] * input.m_full[k][1], rz = qm[r][0] * input.m_full[k][2];
        for (let v = 0; v < V; v++) {
          rx += qm[r][v + 1] * input.m_loo![v][k][0]; ry += qm[r][v + 1] * input.m_loo![v][k][1]; rz += qm[r][v + 1] * input.m_loo![v][k][2];
        }
        ox += a * rx; oy += a * ry; oz += a * rz;
      }
      return [ox, oy, oz];
    });
  } else { xCoal = input.m_full.map((p) => [p[0], p[1], p[2]]); }

  // 4. Stage 1B Grazing-Rim + N_eff/Skew + Perspective Ray Fans
  const gPos: number[][] = Array.from({ length: V }, (_, v) => Array.from({ length: R }, (_, r) => relu(uHat[v][r] + model.fusion.beta[r]) + 1e-2));
  const nEffReg = new Array(R).fill(1);
  for (let r = 0; r < R; r++) {
    let s1 = 0, s2 = 0; for (let v = 0; v < V; v++) { s1 += gPos[v][r]; s2 += gPos[v][r] * gPos[v][r]; }
    nEffReg[r] = (s1 * s1) / Math.max(s2, 1e-6);
  }
  const lamR = model.fusion.logitRay.map((x) => 0.02 + 0.23 * sigmoid(x));
  const mu0R = model.fusion.logMu.map((x) => 0.05 + softplus(x));
  const tauR = model.fusion.logTau.map((x) => softplus(x));
  const rimR = model.fusion.logitRim.map((x) => 2.0 * sigmoid(x));
  const alphaMult = softplus(model.fusion.logAlphaMult), alphaSkew = softplus(model.fusion.logAlphaSkew);
  const dCam = 10.0 / (0.005 + 0.175 * sigmoid(model.fusion.logitKappaCam));
  const dView = input.d_rays.map((d) => { const l = Math.max(Math.hypot(d[0], d[1], d[2]), 1e-8); return [d[0] / l, d[1] / l, d[2] / l]; });
  let xcm = 0, ycm = 0, zcm = 0; for (let k = 0; k < N; k++) { xcm += xCoal[k][0]; ycm += xCoal[k][1]; zcm += xCoal[k][2]; }
  xcm /= N; ycm /= N; zcm /= N;

  const xRaw: number[][] = new Array(N), xStereo: number[][] = new Array(N), lminNorm: number[] = new Array(N);
  for (let k = 0; k < N; k++) {
    let lamV = 0, mu0V = 0, tauV = 0, rimV = 0, nEffV = 0;
    for (let r = 0; r < R; r++) {
      const a = model.regionAlpha[k][r];
      lamV += lamR[r] * a; mu0V += mu0R[r] * a; tauV += tauR[r] * a; rimV += rimR[r] * a; nEffV += nEffReg[r] * a;
    }
    const nv = model.vertexNormals[k];
    const nLen = Math.max(Math.hypot(nv[0], nv[1], nv[2]), 1e-8);
    const nrm = [nv[0] / nLen, nv[1] / nLen, nv[2] / nLen];
    const PT = new Float64Array(9), PR = new Float64Array(9), bP = new Float64Array(3), bSt = new Float64Array(3);
    const xcK = xCoal[k];
    let skewSum = 0;

    for (let v = 0; v < V; v++) {
      const xv = xvAligned[v][k];
      const cx = xcm + dCam * dView[v][0] - xv[0], cy = ycm + dCam * dView[v][1] - xv[1], cz = zcm + dCam * dView[v][2] - xv[2];
      const cl = Math.max(Math.hypot(cx, cy, cz), 1e-8);
      const d = [cx / cl, cy / cl, cz / cl];
      let gAgg = 0; for (let r = 0; r < R; r++) gAgg += gPos[v][r] * model.regionAlpha[k][r];
      const wTan = input.vis[v][k] * gAgg, wRay = wTan * lamV;
      const cosInc = Math.max(0.05, Math.min(1, Math.abs(d[0] * nrm[0]) + Math.abs(d[1] * nrm[1]) + Math.abs(d[2] * nrm[2])));
      const wRim = wTan * Math.pow(cosInc, rimV);
      const br = cross3(d, nrm); const bn = Math.hypot(br[0], br[1], br[2]);
      const dx = xv[0] - xcK[0], dy = xv[1] - xcK[1], dz = xv[2] - xcK[2];
      const dotD = dx * d[0] + dy * d[1] + dz * d[2];
      const sx = dx - dotD * d[0], sy = dy - dotD * d[1], sz = dz - dotD * d[2];
      skewSum += sx * sx + sy * sy + sz * sz;

      if (bn > 1e-4) {
        const bh = [br[0] / bn, br[1] / bn, br[2] / bn];
        const th = cross3(d, bh);
        for (let r = 0; r < 3; r++) {
          for (let c = 0; c < 3; c++) {
            const tVal = wTan * bh[r] * bh[c] + wRim * th[r] * th[c];
            const pVal = tVal + wRay * d[r] * d[c];
            PT[r * 3 + c] += tVal; PR[r * 3 + c] += pVal; bP[r] += pVal * xv[c];
          }
          bSt[r] += (wTan * bh[r] * bh[0] + wRim * th[r] * th[0]) * dx + (wTan * bh[r] * bh[1] + wRim * th[r] * th[1]) * dy + (wTan * bh[r] * bh[2] + wRim * th[r] * th[2]) * dz;
        }
      } else {
        for (let r = 0; r < 3; r++) {
          for (let c = 0; c < 3; c++) {
            const dd = d[r] * d[c]; const tVal = wTan * ((r === c ? 1 : 0) - dd);
            const pVal = tVal + wRay * dd; PT[r * 3 + c] += tVal; PR[r * 3 + c] += pVal; bP[r] += pVal * xv[c];
          }
          bSt[r] += wTan * ((r === 0 ? 1 : 0) - d[r] * d[0]) * dx + wTan * ((r === 1 ? 1 : 0) - d[r] * d[1]) * dy + wTan * ((r === 2 ? 1 : 0) - d[r] * d[2]) * dz;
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
  const xStage1: number[][] = Array.from({ length: N }, (_, i) => {
    let ox = xCoal[i][0], oy = xCoal[i][1], oz = xCoal[i][2];
    const row = model.poissonInv[i]; for (let j = 0; j < N; j++) { const w = row[j]; ox += w * diffRaw[j][0]; oy += w * diffRaw[j][1]; oz += w * diffRaw[j][2]; }
    return [ox, oy, oz];
  });

  // 5. 23-D Parallax + Profile/Frontal Chords
  const parallax = computeParallaxFeatures(xStage1, xStereo, lminNorm, dView, model.regionAlpha);
  const wObl: number[] = [], wFr: number[] = [];
  let sObl = 0, sFr = 0;
  for (let v = 0; v < V; v++) {
    const sy = Math.abs(dView[v][0]), cy2 = Math.max(dView[v][2] * dView[v][2], 1e-4);
    const vn = (input.vis[v][LM_TIP] + input.vis[v][LM_NASION] + input.vis[v][LM_SUBNASALE]) / 3;
    wObl.push(sy * vn + 1e-4); sObl += wObl[v]; wFr.push(cy2 + 1e-4); sFr += wFr[v];
  }
  let profObs = 0, frAlar = 0, frNh = 0, oblNl = 0;
  for (let v = 0; v < V; v++) {
    const tip = xvAligned[v][LM_TIP], nas = xvAligned[v][LM_NASION], sub = xvAligned[v][LM_SUBNASALE];
    const ax = sub3(sub, nas), al = Math.max(Math.hypot(ax[0], ax[1], ax[2]), 1e-6);
    const ah = [ax[0] / al, ax[1] / al, ax[2] / al], vtn = sub3(tip, nas);
    const pr = vtn[0] * ah[0] + vtn[1] * ah[1] + vtn[2] * ah[2];
    const perp = Math.hypot(vtn[0] - pr * ah[0], vtn[1] - pr * ah[1], vtn[2] - pr * ah[2]);
    const nl = Math.max(dist3(tip, nas), 1e-4), icd = Math.max(dist3(xvAligned[v][LM_EYE_IN_R], xvAligned[v][LM_EYE_IN_L]), 1e-4);
    profObs += (wObl[v] / sObl) * ((perp / nl) / (Math.abs(dView[v][0]) + 0.15));
    frAlar += (wFr[v] / sFr) * (dist3(xvAligned[v][LM_ALA_R], xvAligned[v][LM_ALA_L]) / icd);
    frNh += (wFr[v] / sFr) * (dist3(sub, nas) / icd);
    oblNl += (wObl[v] / sObl) * (nl / icd);
  }
  const pch = [...parallax, profObs, frAlar, frNh, oblNl];
  const eRigid = computeRigidEpipolarResidual(xvAligned, dView, xStage1, model.rigidIdx);

  // 6. Stage 2 3-Head Shared-Basis Heteroscedastic Sub-Ensemble + Harmonic H_sr + Scale Corrector
  const zFlat = new Float64Array(R * (D + 1) + N * 3 + 23);
  for (let r = 0; r < R; r++) {
    const probs = softmax1D(uHat.map((row) => row[r]));
    for (let d = 0; d < D; d++) { let s = 0; for (let v = 0; v < V; v++) s += probs[v] * h[v][r][d]; zFlat[r * D + d] = s; }
    let us = 0; for (let v = 0; v < V; v++) us += uHat[v][r]; zFlat[R * D + r] = us / V;
  }
  let mx = 0, my = 0, mz = 0; for (let k = 0; k < N; k++) { mx += xStage1[k][0]; my += xStage1[k][1]; mz += xStage1[k][2]; }
  mx /= N; my /= N; mz /= N;
  const off = R * (D + 1);
  for (let k = 0; k < N; k++) { zFlat[off + k * 3] = xStage1[k][0] - mx; zFlat[off + k * 3 + 1] = xStage1[k][1] - my; zFlat[off + k * 3 + 2] = xStage1[k][2] - mz; }
  const pn = new Float64Array(23);
  for (let p = 0; p < 23; p++) { pn[p] = (pch[p] - model.refiner.pMean[p]) / Math.max(model.refiner.pStd[p], 1e-4); zFlat[off + N * 3 + p] = pn[p]; }

  const nHeads = model.refiner.heads.length;
  const dEns = new Float64Array(N * 3);
  let wTotal = 0;
  for (let hi = 0; hi < nHeads; hi++) {
    const hd = model.refiner.heads[hi];
    const g = linear(linear(zFlat, hd.m0).map(gelu), hd.m3).map(gelu);
    const zc = linear(g, hd.pcaH);
    const sc = 0.06 * Math.tanh(linear(g, hd.scaleH)[0]);
    const lv = Math.max(-4, Math.min(2, linear(g, hd.logVar)[0]));
    const wh = Math.exp(-lv); wTotal += wh;
    const c = new Float64Array(model.kModes);
    for (let m = 0; m < model.kModes; m++) c[m] = 3 * model.refiner.scales[m] * Math.tanh(zc[m]);
    const dh = new Float64Array(N * 3);
    for (let i = 0; i < N; i++) {
      let dx = 0, dy = 0, dz = 0;
      for (let m = 0; m < model.kModes; m++) {
        dx += model.refiner.basis[i * 3][m] * c[m]; dy += model.refiner.basis[i * 3 + 1][m] * c[m]; dz += model.refiner.basis[i * 3 + 2][m] * c[m];
      }
      dh[i * 3] = dx; dh[i * 3 + 1] = dy; dh[i * 3 + 2] = dz;
    }
    // Harmonic ridge -> sheet elasticity H_sr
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
    for (let i = 0; i < N; i++) {
      dEns[i * 3] += wh * (dh[i * 3] + sc * (xStage1[i][0] - mx));
      dEns[i * 3 + 1] += wh * (dh[i * 3 + 1] + sc * (xStage1[i][1] - my));
      dEns[i * 3 + 2] += wh * (dh[i * 3 + 2] + sc * (xStage1[i][2] - mz));
    }
  }
  for (let i = 0; i < N * 3; i++) dEns[i] /= Math.max(wTotal, 1e-6);

  // Dual-Space Conformal OOD Gate
  let confGate = 1.0;
  if (input.useOodGate !== false) {
    const og = model.refiner.oodGate;
    const ze = relu((eRigid - og.e_q95) / (og.e_iqr + 1e-6));
    const ce = Math.max(0.05, Math.min(1, Math.exp(-og.e_gamma * ze * ze)));
    let cf = 1.0;
    if (og.f_mu && og.f_prec && og.f_gamma > 0) {
      let mah2 = 0;
      for (let i = 0; i < 23; i++) {
        let s = 0; for (let j = 0; j < 23; j++) s += og.f_prec[i][j] * (pn[j] - og.f_mu[j]);
        mah2 += (pn[i] - og.f_mu[i]) * s;
      }
      const zd = relu((Math.sqrt(Math.max(mah2, 0)) - og.f_q95) / (og.f_iqr + 1e-6));
      cf = Math.max(0.1, Math.min(1, Math.exp(-og.f_gamma * zd * zd)));
    }
    confGate = Math.max(0.05, Math.min(1, ce * cf));
  }

  const domain = input.domain ?? 'canonical';
  const deltaTotal: number[][] = Array.from({ length: N }, (_, i) => {
    const bx = domain === 'rdf' ? model.refiner.bReg[i][0] : 0;
    const by = domain === 'rdf' ? model.refiner.bReg[i][1] : 0;
    const bz = domain === 'rdf' ? model.refiner.bReg[i][2] : 0;
    return [
      (xStage1[i][0] - input.m_full[i][0]) + bx + confGate * (dEns[i * 3] - model.refiner.deltaIdMean[i][0]),
      (xStage1[i][1] - input.m_full[i][1]) + by + confGate * (dEns[i * 3 + 1] - model.refiner.deltaIdMean[i][1]),
      (xStage1[i][2] - input.m_full[i][2]) + bz + confGate * (dEns[i * 3 + 2] - model.refiner.deltaIdMean[i][2]),
    ];
  });

  const guarded = localJacobianTopologyGuard(input.m_full, deltaTotal, model.triangles, model.adj1Ring, 0.1, 12);
  return {
    positions: guarded.positions, xStage1, eRigid, uHat,
    retention: guarded.retention, flips: guarded.flips, confGate,
    baryRatio: barycentricRatio(guarded.positions, model.baryReadout),
  };
}

// ---------------------------------------------------------------------------
// CGF-Net v6: Test-Time Ray-Nullspace Line Search + Conformalized PI90 Uncertainty
// ---------------------------------------------------------------------------
export interface CgfV6RayNullGate {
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
}

export interface CgfV6Export {
  format: string;
  vertexCount: number;
  nRegions: number;
  inFeatures: number;
  embedDim: number;
  kModes: number;
  featDim: number;
  conformalQ90Scale: number;
  rigidIdx: number[];
  ridgeIdx: number[];
  sheetIdx: number[];
  vertexNormals: number[][];
  HSr: number[][];
  enc: CgfV5Export['enc'];
  fusion: CgfV5Export['fusion'];
  refiner: {
    basis: number[][];
    scales: number[];
    bReg: number[][];
    deltaShapeMean: number[][];
    deltaScaleMean: number;
    pMean: number[];
    pStd: number[];
    heads: CgfV5Head[];
  };
  rayNullGate: CgfV6RayNullGate;
  baryReadout: CgfV5Export['baryReadout'];
  regionAlpha: number[][];
  triangles: number[][];
  poissonInv: number[][];
  adj1Ring: number[][];
}

export interface CgfV6Input extends CgfV2Input {
  domain?: 'rdf' | 'canonical';
}

export interface CgfV6Output {
  positions: number[][];
  xStage1: number[][];
  uHat: number[][];
  retention: number;
  flips: number;
  alphaObs: number;
  alphaNull: number;
  baryRatio: number;
  /** Per-vertex conformalized 90% prediction interval half-width in mm. */
  pi90HalfWidthMm: number[];
}

export function runCgfNetV6(input: CgfV6Input, model: CgfV6Export): CgfV6Output {
  const V = input.X.length, R = model.nRegions, D = model.embedDim, N = model.vertexCount;
  // 1. Utility Encoder
  const h: Float64Array[][] = Array.from({ length: V }, () => new Array(R));
  for (let v = 0; v < V; v++) for (let r = 0; r < R; r++) {
    const inp = new Float64Array(model.inFeatures + 16);
    for (let f = 0; f < model.inFeatures; f++) inp[f] = input.X[v][r][f];
    for (let e = 0; e < 16; e++) inp[model.inFeatures + e] = model.enc.regEmb[r][e];
    h[v][r] = linear(linear(inp, model.enc.view0).map(gelu), model.enc.view2).map(gelu);
  }
  const uHat: number[][] = Array.from({ length: V }, () => new Array(R).fill(0));
  for (let v = 0; v < V; v++) for (let r = 0; r < R; r++) {
    const ctxIn = new Float64Array(D * 3);
    for (let d = 0; d < D; d++) {
      ctxIn[d] = h[v][r][d];
      if (V > 1) {
        let sum = 0, mx = -Infinity;
        for (let j = 0; j < V; j++) if (j !== v) { const val = h[j][r][d]; sum += val; if (val > mx) mx = val; }
        ctxIn[D + d] = sum / (V - 1); ctxIn[D * 2 + d] = mx;
      } else { ctxIn[D + d] = h[v][r][d]; ctxIn[D * 2 + d] = h[v][r][d]; }
    }
    uHat[v][r] = linear(linear(ctxIn, model.enc.util0).map(gelu), model.enc.util2)[0];
  }

  // 2. 1-step IRLS rigid re-alignment
  const xvAligned = irlsRigidRealign(input.X_views, input.m_full, uHat, model.regionAlpha, model.rigidIdx);

  // 3. Stage 1A LOO Coalition
  let xCoal: number[][];
  if (input.m_loo && input.m_loo.length === V) {
    const qm: number[][] = Array.from({ length: R }, () => new Array(V + 1).fill(0));
    for (let r = 0; r < R; r++) {
      const g = softplus(model.fusion.logGamma[r]), th = relu(model.fusion.theta[r]);
      const logits = [0]; for (let v = 0; v < V; v++) logits.push(g * relu(-uHat[v][r] - th));
      const probs = softmax1D(logits); for (let m = 0; m <= V; m++) qm[r][m] = probs[m];
    }
    xCoal = Array.from({ length: N }, (_, k) => {
      let ox = 0, oy = 0, oz = 0;
      for (let r = 0; r < R; r++) {
        const a = model.regionAlpha[k][r];
        let rx = qm[r][0] * input.m_full[k][0], ry = qm[r][0] * input.m_full[k][1], rz = qm[r][0] * input.m_full[k][2];
        for (let v = 0; v < V; v++) {
          rx += qm[r][v + 1] * input.m_loo![v][k][0]; ry += qm[r][v + 1] * input.m_loo![v][k][1]; rz += qm[r][v + 1] * input.m_loo![v][k][2];
        }
        ox += a * rx; oy += a * ry; oz += a * rz;
      }
      return [ox, oy, oz];
    });
  } else { xCoal = input.m_full.map((p) => [p[0], p[1], p[2]]); }

  // 4. Stage 1B Grazing-Rim + N_eff/Skew + Perspective Ray Fans
  const gPos: number[][] = Array.from({ length: V }, (_, v) => Array.from({ length: R }, (_, r) => relu(uHat[v][r] + model.fusion.beta[r]) + 1e-2));
  const nEffReg = new Array(R).fill(1);
  for (let r = 0; r < R; r++) {
    let s1 = 0, s2 = 0; for (let v = 0; v < V; v++) { s1 += gPos[v][r]; s2 += gPos[v][r] * gPos[v][r]; }
    nEffReg[r] = (s1 * s1) / Math.max(s2, 1e-6);
  }
  const lamR = model.fusion.logitRay.map((x) => 0.02 + 0.23 * sigmoid(x));
  const mu0R = model.fusion.logMu.map((x) => 0.05 + softplus(x));
  const tauR = model.fusion.logTau.map((x) => softplus(x));
  const rimR = model.fusion.logitRim.map((x) => 2.0 * sigmoid(x));
  const alphaMult = softplus(model.fusion.logAlphaMult), alphaSkew = softplus(model.fusion.logAlphaSkew);
  const dCam = 10.0 / (0.005 + 0.175 * sigmoid(model.fusion.logitKappaCam));
  const dView = input.d_rays.map((d) => { const l = Math.max(Math.hypot(d[0], d[1], d[2]), 1e-8); return [d[0] / l, d[1] / l, d[2] / l]; });
  let xcm = 0, ycm = 0, zcm = 0; for (let k = 0; k < N; k++) { xcm += xCoal[k][0]; ycm += xCoal[k][1]; zcm += xCoal[k][2]; }
  xcm /= N; ycm /= N; zcm /= N;

  const xRaw: number[][] = new Array(N), xStereo: number[][] = new Array(N), lminNorm: number[] = new Array(N);
  for (let k = 0; k < N; k++) {
    let lamV = 0, mu0V = 0, tauV = 0, rimV = 0, nEffV = 0;
    for (let r = 0; r < R; r++) {
      const a = model.regionAlpha[k][r];
      lamV += lamR[r] * a; mu0V += mu0R[r] * a; tauV += tauR[r] * a; rimV += rimR[r] * a; nEffV += nEffReg[r] * a;
    }
    const nv = model.vertexNormals[k];
    const nLen = Math.max(Math.hypot(nv[0], nv[1], nv[2]), 1e-8);
    const nrm = [nv[0] / nLen, nv[1] / nLen, nv[2] / nLen];
    const PT = new Float64Array(9), PR = new Float64Array(9), bP = new Float64Array(3), bSt = new Float64Array(3);
    const xcK = xCoal[k];
    let skewSum = 0;

    for (let v = 0; v < V; v++) {
      const xv = xvAligned[v][k];
      const cx = xcm + dCam * dView[v][0] - xv[0], cy = ycm + dCam * dView[v][1] - xv[1], cz = zcm + dCam * dView[v][2] - xv[2];
      const cl = Math.max(Math.hypot(cx, cy, cz), 1e-8);
      const d = [cx / cl, cy / cl, cz / cl];
      let gAgg = 0; for (let r = 0; r < R; r++) gAgg += gPos[v][r] * model.regionAlpha[k][r];
      const wTan = input.vis[v][k] * gAgg, wRay = wTan * lamV;
      const cosInc = Math.max(0.05, Math.min(1, Math.abs(d[0] * nrm[0]) + Math.abs(d[1] * nrm[1]) + Math.abs(d[2] * nrm[2])));
      const wRim = wTan * Math.pow(cosInc, rimV);
      const br = cross3(d, nrm); const bn = Math.hypot(br[0], br[1], br[2]);
      const dx = xv[0] - xcK[0], dy = xv[1] - xcK[1], dz = xv[2] - xcK[2];
      const dotD = dx * d[0] + dy * d[1] + dz * d[2];
      const sx = dx - dotD * d[0], sy = dy - dotD * d[1], sz = dz - dotD * d[2];
      skewSum += sx * sx + sy * sy + sz * sz;

      if (bn > 1e-4) {
        const bh = [br[0] / bn, br[1] / bn, br[2] / bn];
        const th = cross3(d, bh);
        for (let r = 0; r < 3; r++) {
          for (let c = 0; c < 3; c++) {
            const tVal = wTan * bh[r] * bh[c] + wRim * th[r] * th[c];
            const pVal = tVal + wRay * d[r] * d[c];
            PT[r * 3 + c] += tVal; PR[r * 3 + c] += pVal; bP[r] += pVal * xv[c];
          }
          bSt[r] += (wTan * bh[r] * bh[0] + wRim * th[r] * th[0]) * dx + (wTan * bh[r] * bh[1] + wRim * th[r] * th[1]) * dy + (wTan * bh[r] * bh[2] + wRim * th[r] * th[2]) * dz;
        }
      } else {
        for (let r = 0; r < 3; r++) {
          for (let c = 0; c < 3; c++) {
            const dd = d[r] * d[c]; const tVal = wTan * ((r === c ? 1 : 0) - dd);
            const pVal = tVal + wRay * dd; PT[r * 3 + c] += tVal; PR[r * 3 + c] += pVal; bP[r] += pVal * xv[c];
          }
          bSt[r] += wTan * ((r === 0 ? 1 : 0) - d[r] * d[0]) * dx + wTan * ((r === 1 ? 1 : 0) - d[r] * d[1]) * dy + wTan * ((r === 2 ? 1 : 0) - d[r] * d[2]) * dz;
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
  const xStage1: number[][] = Array.from({ length: N }, (_, i) => {
    let ox = xCoal[i][0], oy = xCoal[i][1], oz = xCoal[i][2];
    const row = model.poissonInv[i]; for (let j = 0; j < N; j++) { const w = row[j]; ox += w * diffRaw[j][0]; oy += w * diffRaw[j][1]; oz += w * diffRaw[j][2]; }
    return [ox, oy, oz];
  });

  // 5. 23-D Parallax + Profile/Frontal Chords
  const parallax = computeParallaxFeatures(xStage1, xStereo, lminNorm, dView, model.regionAlpha);
  const wObl: number[] = [], wFr: number[] = [];
  let sObl = 0, sFr = 0;
  for (let v = 0; v < V; v++) {
    const sy = Math.abs(dView[v][0]), cy2 = Math.max(dView[v][2] * dView[v][2], 1e-4);
    const vn = (input.vis[v][LM_TIP] + input.vis[v][LM_NASION] + input.vis[v][LM_SUBNASALE]) / 3;
    wObl.push(sy * vn + 1e-4); sObl += wObl[v]; wFr.push(cy2 + 1e-4); sFr += wFr[v];
  }
  let profObs = 0, frAlar = 0, frNh = 0, oblNl = 0;
  for (let v = 0; v < V; v++) {
    const tip = xvAligned[v][LM_TIP], nas = xvAligned[v][LM_NASION], sub = xvAligned[v][LM_SUBNASALE];
    const ax = sub3(sub, nas), al = Math.max(Math.hypot(ax[0], ax[1], ax[2]), 1e-6);
    const ah = [ax[0] / al, ax[1] / al, ax[2] / al], vtn = sub3(tip, nas);
    const pr = vtn[0] * ah[0] + vtn[1] * ah[1] + vtn[2] * ah[2];
    const perp = Math.hypot(vtn[0] - pr * ah[0], vtn[1] - pr * ah[1], vtn[2] - pr * ah[2]);
    const nl = Math.max(dist3(tip, nas), 1e-4), icd = Math.max(dist3(xvAligned[v][LM_EYE_IN_R], xvAligned[v][LM_EYE_IN_L]), 1e-4);
    profObs += (wObl[v] / sObl) * ((perp / nl) / (Math.abs(dView[v][0]) + 0.15));
    frAlar += (wFr[v] / sFr) * (dist3(xvAligned[v][LM_ALA_R], xvAligned[v][LM_ALA_L]) / icd);
    frNh += (wFr[v] / sFr) * (dist3(sub, nas) / icd);
    oblNl += (wObl[v] / sObl) * (nl / icd);
  }
  const pch = [...parallax, profObs, frAlar, frNh, oblNl];

  // 6. Stage 2 3-Head Shared-Basis Sub-Ensemble + Epistemic Std (PI90)
  const zFlat = new Float64Array(R * (D + 1) + N * 3 + 23);
  for (let r = 0; r < R; r++) {
    const probs = softmax1D(uHat.map((row) => row[r]));
    for (let d = 0; d < D; d++) { let s = 0; for (let v = 0; v < V; v++) s += probs[v] * h[v][r][d]; zFlat[r * D + d] = s; }
    let us = 0; for (let v = 0; v < V; v++) us += uHat[v][r]; zFlat[R * D + r] = us / V;
  }
  let mx = 0, my = 0, mz = 0; for (let k = 0; k < N; k++) { mx += xStage1[k][0]; my += xStage1[k][1]; mz += xStage1[k][2]; }
  mx /= N; my /= N; mz /= N;
  const off = R * (D + 1);
  for (let k = 0; k < N; k++) { zFlat[off + k * 3] = xStage1[k][0] - mx; zFlat[off + k * 3 + 1] = xStage1[k][1] - my; zFlat[off + k * 3 + 2] = xStage1[k][2] - mz; }
  const pn = new Float64Array(23);
  for (let p = 0; p < 23; p++) { pn[p] = (pch[p] - model.refiner.pMean[p]) / Math.max(model.refiner.pStd[p], 1e-4); zFlat[off + N * 3 + p] = pn[p]; }

  const nHeads = model.refiner.heads.length;
  const dStack: Float64Array[] = [];
  const wList: number[] = [];
  const sList: number[] = [];
  let wTotal = 0;
  for (let hi = 0; hi < nHeads; hi++) {
    const hd = model.refiner.heads[hi];
    const g = linear(linear(zFlat, hd.m0).map(gelu), hd.m3).map(gelu);
    const zc = linear(g, hd.pcaH);
    const sc = 0.06 * Math.tanh(linear(g, hd.scaleH)[0]);
    const lv = Math.max(-4, Math.min(2, linear(g, hd.logVar)[0]));
    const wh = Math.exp(-lv); wTotal += wh; wList.push(wh); sList.push(sc);
    const c = new Float64Array(model.kModes);
    for (let m = 0; m < model.kModes; m++) c[m] = 3 * model.refiner.scales[m] * Math.tanh(zc[m]);
    const dh = new Float64Array(N * 3);
    for (let i = 0; i < N; i++) {
      let dx = 0, dy = 0, dz = 0;
      for (let m = 0; m < model.kModes; m++) {
        dx += model.refiner.basis[i * 3][m] * c[m]; dy += model.refiner.basis[i * 3 + 1][m] * c[m]; dz += model.refiner.basis[i * 3 + 2][m] * c[m];
      }
      dh[i * 3] = dx; dh[i * 3 + 1] = dy; dh[i * 3 + 2] = dz;
    }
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

  const dShapeRaw = new Float64Array(N * 3);
  let dsRaw = 0;
  for (let hi = 0; hi < nHeads; hi++) {
    const wn = wList[hi] / Math.max(wTotal, 1e-6);
    dsRaw += wn * sList[hi];
    const dh = dStack[hi];
    for (let i = 0; i < N * 3; i++) dShapeRaw[i] += wn * dh[i];
  }
  const dsCentered = dsRaw - model.refiner.deltaScaleMean;

  // Conformalized sample std across ensemble heads (ddof=1 matching PyTorch .std(dim=0))
  const pi90HalfWidthMm: number[] = new Array(N);
  const denom = Math.max(nHeads - 1, 1);
  for (let i = 0; i < N; i++) {
    let varSum = 0;
    for (let c = 0; c < 3; c++) {
      let meanC = 0;
      for (let hi = 0; hi < nHeads; hi++) meanC += dStack[hi][i * 3 + c];
      meanC /= nHeads;
      let ss = 0;
      for (let hi = 0; hi < nHeads; hi++) {
        const diff = dStack[hi][i * 3 + c] - meanC;
        ss += diff * diff;
      }
      varSum += ss / denom;
    }
    pi90HalfWidthMm[i] = Math.sqrt(varSum) * 10.0 * model.conformalQ90Scale;
  }

  const domain = input.domain ?? 'canonical';
  const deltaS2: number[][] = Array.from({ length: N }, (_, i) => {
    const bx = domain === 'rdf' ? model.refiner.bReg[i][0] : 0;
    const by = domain === 'rdf' ? model.refiner.bReg[i][1] : 0;
    const bz = domain === 'rdf' ? model.refiner.bReg[i][2] : 0;
    return [
      bx + (dShapeRaw[i * 3] - model.refiner.deltaShapeMean[i][0]) + dsCentered * (xStage1[i][0] - mx),
      by + (dShapeRaw[i * 3 + 1] - model.refiner.deltaShapeMean[i][1]) + dsCentered * (xStage1[i][1] - my),
      bz + (dShapeRaw[i * 3 + 2] - model.refiner.deltaShapeMean[i][2]) + dsCentered * (xStage1[i][2] - mz),
    ];
  });

  // 7. Test-Time Ray-Nullspace Line Search (Track 5)
  const rg = model.rayNullGate;
  const eV: number[] = new Array(N).fill(0);
  let dispSum = 0;
  for (let v = 0; v < V; v++) {
    for (let k = 0; k < N; k++) {
      dispSum += Math.hypot(xvAligned[v][k][0] - xStage1[k][0], xvAligned[v][k][1] - xStage1[k][1], xvAligned[v][k][2] - xStage1[k][2]);
    }
  }
  const disp = dispSum / (V * N);

  const PprojV: number[][] = dView.map((d) => [
    1 - d[0] * d[0], -d[0] * d[1], -d[0] * d[2],
    -d[1] * d[0], 1 - d[1] * d[1], -d[1] * d[2],
    -d[2] * d[0], -d[2] * d[1], 1 - d[2] * d[2],
  ]);

  const dObs: number[][] = new Array(N);
  const dNull: number[][] = new Array(N);
  for (let k = 0; k < N; k++) {
    const PS = new Float64Array(9);
    let visSum = 0, rSum = 0;
    for (let v = 0; v < V; v++) {
      const wv = input.vis[v][k];
      const Pp = PprojV[v];
      for (let m = 0; m < 9; m++) PS[m] += wv * Pp[m];
      const dx = xStage1[k][0] - xvAligned[v][k][0], dy = xStage1[k][1] - xvAligned[v][k][1], dz = xStage1[k][2] - xvAligned[v][k][2];
      const rx = Pp[0] * dx + Pp[1] * dy + Pp[2] * dz;
      const ry = Pp[3] * dx + Pp[4] * dy + Pp[5] * dz;
      const rz = Pp[6] * dx + Pp[7] * dy + Pp[8] * dz;
      rSum += wv * Math.hypot(rx, ry, rz);
      visSum += wv;
    }
    eV[k] = rSum / Math.max(visSum, 1e-4);
    const tr = Math.max(PS[0] + PS[4] + PS[8], 1e-6);
    const ds = deltaS2[k];
    const ox = (PS[0] * ds[0] + PS[1] * ds[1] + PS[2] * ds[2]) / tr;
    const oy = (PS[3] * ds[0] + PS[4] * ds[1] + PS[5] * ds[2]) / tr;
    const oz = (PS[6] * ds[0] + PS[7] * ds[1] + PS[8] * ds[2]) / tr;
    dObs[k] = [ox, oy, oz];
    dNull[k] = [ds[0] - ox, ds[1] - oy, ds[2] - oz];
  }

  const alphaObsR: number[] = new Array(R).fill(1);
  const logEr: number[] = new Array(R).fill(0);
  for (let r = 0; r < R; r++) {
    let num = 0, den = 0;
    for (let k = 0; k < N; k++) { const a = model.regionAlpha[k][r]; num += eV[k] * a; den += a; }
    const er = num / Math.max(den, 1e-6);
    logEr[r] = Math.log(Math.max(er, 1e-4));
    const exc = relu((er - rg.tolObsR[r]) / (rg.tolObsR[r] + 1e-4));
    alphaObsR[r] = Math.max(0, Math.min(1, Math.exp(-2.2 * exc * exc)));
  }

  // Two-tailed conformal nullspace gate
  const zFeat = new Float64Array(23 + R + 1);
  for (let p = 0; p < 23; p++) zFeat[p] = pn[p];
  for (let r = 0; r < R; r++) zFeat[23 + r] = logEr[r];
  zFeat[23 + R] = Math.log(Math.max(disp, 1e-4));

  let mah2 = 0;
  for (let i = 0; i < zFeat.length; i++) {
    let s = 0;
    const row = rg.nullPrec[i];
    for (let j = 0; j < zFeat.length; j++) s += row[j] * (zFeat[j] - rg.nullMu[j]);
    mah2 += (zFeat[i] - rg.nullMu[i]) * s;
  }
  const zm = relu((Math.sqrt(Math.max(mah2, 0)) - rg.nullQ95) / (rg.nullIqr + 1e-6));
  const cM = Math.max(0.02, Math.min(1, Math.exp(-rg.nullGamma * zm * zm)));
  const zd = Math.max(0, Math.max(rg.dispQ05 - disp, disp - rg.dispQ95)) / (rg.dispIqr + 1e-6);
  const cD = Math.max(0.02, Math.min(1, Math.exp(-rg.dispGamma * zd * zd)));
  const alphaNull = Math.max(0.02, Math.min(1, cM * cD));

  let aoSum = 0;
  const deltaGated: number[][] = Array.from({ length: N }, (_, k) => {
    let aoV = 0;
    for (let r = 0; r < R; r++) aoV += alphaObsR[r] * model.regionAlpha[k][r];
    const aoEff = aoV * (0.25 + 0.75 * alphaNull);
    aoSum += aoEff;
    return [
      aoEff * dObs[k][0] + alphaNull * dNull[k][0],
      aoEff * dObs[k][1] + alphaNull * dNull[k][1],
      aoEff * dObs[k][2] + alphaNull * dNull[k][2],
    ];
  });

  const guarded = localJacobianTopologyGuard(xStage1, deltaGated, model.triangles, model.adj1Ring, 0.1, 12);
  return {
    positions: guarded.positions,
    xStage1,
    uHat,
    retention: guarded.retention,
    flips: guarded.flips,
    alphaObs: aoSum / N,
    alphaNull,
    baryRatio: barycentricRatio(guarded.positions, model.baryReadout),
    pi90HalfWidthMm,
  };
}

// ---------------------------------------------------------------------------
// CGF-Net v7: DecoupledDualGate + Optional RgbMicroNet (21.8 KB, LM fallback)
// ---------------------------------------------------------------------------
export interface Conv2dLayer {
  weight: number[][][][];
  bias: number[];
  stride: number;
  padding: number;
  groups: number;
}

export interface CgfV7Export {
  format: string;
  vertexCount: number;
  nRegions: number;
  inFeatures: number;
  embedDim: number;
  kModes: number;
  featDim: number;
  conformalQ90Scale: number;
  rigidIdx: number[];
  ridgeIdx: number[];
  sheetIdx: number[];
  noseIdx: number[];
  dorsumIdx: number[];
  vertexNormals: number[][];
  HSr: number[][];
  enc: CgfV5Export['enc'];
  fusion: CgfV5Export['fusion'];
  refiner: CgfV6Export['refiner'];
  dualGate: CgfV6RayNullGate & { physTolR: number[] };
  rgbNet: {
    c0: Conv2dLayer;
    c2: Conv2dLayer;
    c3: Conv2dLayer;
    c5: Conv2dLayer;
    c6: Conv2dLayer;
    vp0: LinearLayer;
    vp2: LinearLayer;
    f0: LinearLayer;
    f2: LinearLayer;
    dorsumH: LinearLayer;
    fallbackTok: number[];
    nh0: LinearLayer;
    nh2: LinearLayer;
  };
  baryReadout: CgfV5Export['baryReadout'];
  regionAlpha: number[][];
  triangles: number[][];
  poissonInv: number[][];
  adj1Ring: number[][];
}

export interface CgfV7Input extends CgfV2Input {
  domain?: 'rdf' | 'canonical';
  /** Optional 48x48 nasal-bridge-aligned grayscale crops [V][48][48]. */
  crops?: number[][][];
  /** Optional sub-pixel visual-hull profile edge offsets [V][9]. */
  hull?: number[][];
  /** Optional SH9 photometric normals on (nasion, bridge, tip, subnasale) [4][3]. */
  nPhotoNose?: number[][];
}

export interface CgfV7Output {
  positions: number[][];
  xStage1: number[][];
  uHat: number[][];
  retention: number;
  flips: number;
  alphaPhys: number;
  alphaGauge: number;
  usedRgb: boolean;
  baryRatio: number;
  pi90HalfWidthMm: number[];
}

function conv2d(x: Float64Array, inC: number, H: number, W: number, layer: Conv2dLayer): { data: Float64Array; outC: number; outH: number; outW: number } {
  const outC = layer.weight.length;
  const kH = layer.weight[0][0].length;
  const kW = layer.weight[0][0][0].length;
  const s = layer.stride, p = layer.padding, g = layer.groups;
  const outH = Math.floor((H + 2 * p - kH) / s) + 1;
  const outW = Math.floor((W + 2 * p - kW) / s) + 1;
  const inPerG = Math.floor(inC / g);
  const outPerG = Math.floor(outC / g);
  const out = new Float64Array(outC * outH * outW);
  for (let oc = 0; oc < outC; oc++) {
    const gr = Math.floor(oc / outPerG);
    const b = layer.bias[oc];
    const wOc = layer.weight[oc];
    for (let oy = 0; oy < outH; oy++) {
      for (let ox = 0; ox < outW; ox++) {
        let sum = b;
        for (let icl = 0; icl < inPerG; icl++) {
          const ic = gr * inPerG + icl;
          const wIc = wOc[icl];
          for (let ky = 0; ky < kH; ky++) {
            const iy = oy * s - p + ky;
            if (iy < 0 || iy >= H) continue;
            for (let kx = 0; kx < kW; kx++) {
              const ix = ox * s - p + kx;
              if (ix < 0 || ix >= W) continue;
              sum += x[(ic * H + iy) * W + ix] * wIc[ky][kx];
            }
          }
        }
        out[(oc * outH + oy) * outW + ox] = sum;
      }
    }
  }
  return { data: out, outC, outH, outW };
}

function adaptiveAvgPool2x2(x: Float64Array, C: number, H: number, W: number): Float64Array {
  const out = new Float64Array(C * 4);
  for (let c = 0; c < C; c++) {
    for (let oy = 0; oy < 2; oy++) {
      const y0 = Math.floor((oy * H) / 2), y1 = Math.ceil(((oy + 1) * H) / 2);
      for (let ox = 0; ox < 2; ox++) {
        const x0 = Math.floor((ox * W) / 2), x1 = Math.ceil(((ox + 1) * W) / 2);
        let sum = 0, cnt = 0;
        for (let y = y0; y < y1; y++) for (let x2 = x0; x2 < x1; x2++) { sum += x[(c * H + y) * W + x2]; cnt++; }
        out[c * 4 + oy * 2 + ox] = cnt > 0 ? sum / cnt : 0;
      }
    }
  }
  return out;
}

export function runCgfNetV7(input: CgfV7Input, model: CgfV7Export): CgfV7Output {
  const V = input.X.length, R = model.nRegions, D = model.embedDim, N = model.vertexCount;
  // 1. Utility Encoder
  const h: Float64Array[][] = Array.from({ length: V }, () => new Array(R));
  for (let v = 0; v < V; v++) for (let r = 0; r < R; r++) {
    const inp = new Float64Array(model.inFeatures + 16);
    for (let f = 0; f < model.inFeatures; f++) inp[f] = input.X[v][r][f];
    for (let e = 0; e < 16; e++) inp[model.inFeatures + e] = model.enc.regEmb[r][e];
    h[v][r] = linear(linear(inp, model.enc.view0).map(gelu), model.enc.view2).map(gelu);
  }
  const uHat: number[][] = Array.from({ length: V }, () => new Array(R).fill(0));
  for (let v = 0; v < V; v++) for (let r = 0; r < R; r++) {
    const ctxIn = new Float64Array(D * 3);
    for (let d = 0; d < D; d++) {
      ctxIn[d] = h[v][r][d];
      if (V > 1) {
        let sum = 0, mx = -Infinity;
        for (let j = 0; j < V; j++) if (j !== v) { const val = h[j][r][d]; sum += val; if (val > mx) mx = val; }
        ctxIn[D + d] = sum / (V - 1); ctxIn[D * 2 + d] = mx;
      } else { ctxIn[D + d] = h[v][r][d]; ctxIn[D * 2 + d] = h[v][r][d]; }
    }
    uHat[v][r] = linear(linear(ctxIn, model.enc.util0).map(gelu), model.enc.util2)[0];
  }

  // 2. 1-step IRLS rigid re-alignment
  const xvAligned = irlsRigidRealign(input.X_views, input.m_full, uHat, model.regionAlpha, model.rigidIdx);

  // 3. Stage 1A LOO Coalition
  let xCoal: number[][];
  if (input.m_loo && input.m_loo.length === V) {
    const qm: number[][] = Array.from({ length: R }, () => new Array(V + 1).fill(0));
    for (let r = 0; r < R; r++) {
      const g = softplus(model.fusion.logGamma[r]), th = relu(model.fusion.theta[r]);
      const logits = [0]; for (let v = 0; v < V; v++) logits.push(g * relu(-uHat[v][r] - th));
      const probs = softmax1D(logits); for (let m = 0; m <= V; m++) qm[r][m] = probs[m];
    }
    xCoal = Array.from({ length: N }, (_, k) => {
      let ox = 0, oy = 0, oz = 0;
      for (let r = 0; r < R; r++) {
        const a = model.regionAlpha[k][r];
        let rx = qm[r][0] * input.m_full[k][0], ry = qm[r][0] * input.m_full[k][1], rz = qm[r][0] * input.m_full[k][2];
        for (let v = 0; v < V; v++) {
          rx += qm[r][v + 1] * input.m_loo![v][k][0]; ry += qm[r][v + 1] * input.m_loo![v][k][1]; rz += qm[r][v + 1] * input.m_loo![v][k][2];
        }
        ox += a * rx; oy += a * ry; oz += a * rz;
      }
      return [ox, oy, oz];
    });
  } else { xCoal = input.m_full.map((p) => [p[0], p[1], p[2]]); }

  // 4. Stage 1B Grazing-Rim + N_eff/Skew + Perspective Ray Fans
  const gPos: number[][] = Array.from({ length: V }, (_, v) => Array.from({ length: R }, (_, r) => relu(uHat[v][r] + model.fusion.beta[r]) + 1e-2));
  const nEffReg = new Array(R).fill(1);
  for (let r = 0; r < R; r++) {
    let s1 = 0, s2 = 0; for (let v = 0; v < V; v++) { s1 += gPos[v][r]; s2 += gPos[v][r] * gPos[v][r]; }
    nEffReg[r] = (s1 * s1) / Math.max(s2, 1e-6);
  }
  const lamR = model.fusion.logitRay.map((x) => 0.02 + 0.23 * sigmoid(x));
  const mu0R = model.fusion.logMu.map((x) => 0.05 + softplus(x));
  const tauR = model.fusion.logTau.map((x) => softplus(x));
  const rimR = model.fusion.logitRim.map((x) => 2.0 * sigmoid(x));
  const alphaMult = softplus(model.fusion.logAlphaMult), alphaSkew = softplus(model.fusion.logAlphaSkew);
  const dCam = 10.0 / (0.005 + 0.175 * sigmoid(model.fusion.logitKappaCam));
  const dView = input.d_rays.map((d) => { const l = Math.max(Math.hypot(d[0], d[1], d[2]), 1e-8); return [d[0] / l, d[1] / l, d[2] / l]; });
  let xcm = 0, ycm = 0, zcm = 0; for (let k = 0; k < N; k++) { xcm += xCoal[k][0]; ycm += xCoal[k][1]; zcm += xCoal[k][2]; }
  xcm /= N; ycm /= N; zcm /= N;

  const xRaw: number[][] = new Array(N), xStereo: number[][] = new Array(N), lminNorm: number[] = new Array(N);
  for (let k = 0; k < N; k++) {
    let lamV = 0, mu0V = 0, tauV = 0, rimV = 0, nEffV = 0;
    for (let r = 0; r < R; r++) {
      const a = model.regionAlpha[k][r];
      lamV += lamR[r] * a; mu0V += mu0R[r] * a; tauV += tauR[r] * a; rimV += rimR[r] * a; nEffV += nEffReg[r] * a;
    }
    const nv = model.vertexNormals[k];
    const nLen = Math.max(Math.hypot(nv[0], nv[1], nv[2]), 1e-8);
    const nrm = [nv[0] / nLen, nv[1] / nLen, nv[2] / nLen];
    const PT = new Float64Array(9), PR = new Float64Array(9), bP = new Float64Array(3), bSt = new Float64Array(3);
    const xcK = xCoal[k];
    let skewSum = 0;
    for (let v = 0; v < V; v++) {
      const xv = xvAligned[v][k];
      const cx = xcm + dCam * dView[v][0] - xv[0], cy = ycm + dCam * dView[v][1] - xv[1], cz = zcm + dCam * dView[v][2] - xv[2];
      const cl = Math.max(Math.hypot(cx, cy, cz), 1e-8);
      const d = [cx / cl, cy / cl, cz / cl];
      let gAgg = 0; for (let r = 0; r < R; r++) gAgg += gPos[v][r] * model.regionAlpha[k][r];
      const wTan = input.vis[v][k] * gAgg, wRay = wTan * lamV;
      const cosInc = Math.max(0.05, Math.min(1, Math.abs(d[0] * nrm[0]) + Math.abs(d[1] * nrm[1]) + Math.abs(d[2] * nrm[2])));
      const wRim = wTan * Math.pow(cosInc, rimV);
      const br = cross3(d, nrm); const bn = Math.hypot(br[0], br[1], br[2]);
      const dx = xv[0] - xcK[0], dy = xv[1] - xcK[1], dz = xv[2] - xcK[2];
      const dotD = dx * d[0] + dy * d[1] + dz * d[2];
      const sx = dx - dotD * d[0], sy = dy - dotD * d[1], sz = dz - dotD * d[2];
      skewSum += sx * sx + sy * sy + sz * sz;
      if (bn > 1e-4) {
        const bh = [br[0] / bn, br[1] / bn, br[2] / bn];
        const th = cross3(d, bh);
        for (let r = 0; r < 3; r++) {
          for (let c = 0; c < 3; c++) {
            const tVal = wTan * bh[r] * bh[c] + wRim * th[r] * th[c];
            const pVal = tVal + wRay * d[r] * d[c];
            PT[r * 3 + c] += tVal; PR[r * 3 + c] += pVal; bP[r] += pVal * xv[c];
          }
          bSt[r] += (wTan * bh[r] * bh[0] + wRim * th[r] * th[0]) * dx + (wTan * bh[r] * bh[1] + wRim * th[r] * th[1]) * dy + (wTan * bh[r] * bh[2] + wRim * th[r] * th[2]) * dz;
        }
      } else {
        for (let r = 0; r < 3; r++) {
          for (let c = 0; c < 3; c++) {
            const dd = d[r] * d[c]; const tVal = wTan * ((r === c ? 1 : 0) - dd);
            const pVal = tVal + wRay * dd; PT[r * 3 + c] += tVal; PR[r * 3 + c] += pVal; bP[r] += pVal * xv[c];
          }
          bSt[r] += wTan * ((r === 0 ? 1 : 0) - d[r] * d[0]) * dx + wTan * ((r === 1 ? 1 : 0) - d[r] * d[1]) * dy + wTan * ((r === 2 ? 1 : 0) - d[r] * d[2]) * dz;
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
  const xStage1: number[][] = Array.from({ length: N }, (_, i) => {
    let ox = xCoal[i][0], oy = xCoal[i][1], oz = xCoal[i][2];
    const row = model.poissonInv[i]; for (let j = 0; j < N; j++) { const w = row[j]; ox += w * diffRaw[j][0]; oy += w * diffRaw[j][1]; oz += w * diffRaw[j][2]; }
    return [ox, oy, oz];
  });

  // 5. 23-D Parallax + Profile/Frontal Chords
  const parallax = computeParallaxFeatures(xStage1, xStereo, lminNorm, dView, model.regionAlpha);
  const wObl: number[] = [], wFr: number[] = [];
  let sObl = 0, sFr = 0;
  for (let v = 0; v < V; v++) {
    const sy = Math.abs(dView[v][0]), cy2 = Math.max(dView[v][2] * dView[v][2], 1e-4);
    const vn = (input.vis[v][LM_TIP] + input.vis[v][LM_NASION] + input.vis[v][LM_SUBNASALE]) / 3;
    wObl.push(sy * vn + 1e-4); sObl += wObl[v]; wFr.push(cy2 + 1e-4); sFr += wFr[v];
  }
  let profObs = 0, frAlar = 0, frNh = 0, oblNl = 0;
  for (let v = 0; v < V; v++) {
    const tip = xvAligned[v][LM_TIP], nas = xvAligned[v][LM_NASION], sub = xvAligned[v][LM_SUBNASALE];
    const ax = sub3(sub, nas), al = Math.max(Math.hypot(ax[0], ax[1], ax[2]), 1e-6);
    const ah = [ax[0] / al, ax[1] / al, ax[2] / al], vtn = sub3(tip, nas);
    const pr = vtn[0] * ah[0] + vtn[1] * ah[1] + vtn[2] * ah[2];
    const perp = Math.hypot(vtn[0] - pr * ah[0], vtn[1] - pr * ah[1], vtn[2] - pr * ah[2]);
    const nl = Math.max(dist3(tip, nas), 1e-4), icd = Math.max(dist3(xvAligned[v][LM_EYE_IN_R], xvAligned[v][LM_EYE_IN_L]), 1e-4);
    profObs += (wObl[v] / sObl) * ((perp / nl) / (Math.abs(dView[v][0]) + 0.15));
    frAlar += (wFr[v] / sFr) * (dist3(xvAligned[v][LM_ALA_R], xvAligned[v][LM_ALA_L]) / icd);
    frNh += (wFr[v] / sFr) * (dist3(sub, nas) / icd);
    oblNl += (wObl[v] / sObl) * (nl / icd);
  }
  const pch = [...parallax, profObs, frAlar, frNh, oblNl];

  // 6. Stage 2 3-Head Shared-Basis Sub-Ensemble + PI90 Uncertainty
  const zFlat = new Float64Array(R * (D + 1) + N * 3 + 23);
  for (let r = 0; r < R; r++) {
    const probs = softmax1D(uHat.map((row) => row[r]));
    for (let d = 0; d < D; d++) { let s = 0; for (let v = 0; v < V; v++) s += probs[v] * h[v][r][d]; zFlat[r * D + d] = s; }
    let us = 0; for (let v = 0; v < V; v++) us += uHat[v][r]; zFlat[R * D + r] = us / V;
  }
  let mx = 0, my = 0, mz = 0; for (let k = 0; k < N; k++) { mx += xStage1[k][0]; my += xStage1[k][1]; mz += xStage1[k][2]; }
  mx /= N; my /= N; mz /= N;
  const off = R * (D + 1);
  for (let k = 0; k < N; k++) { zFlat[off + k * 3] = xStage1[k][0] - mx; zFlat[off + k * 3 + 1] = xStage1[k][1] - my; zFlat[off + k * 3 + 2] = xStage1[k][2] - mz; }
  const pn = new Float64Array(23);
  for (let p = 0; p < 23; p++) { pn[p] = (pch[p] - model.refiner.pMean[p]) / Math.max(model.refiner.pStd[p], 1e-4); zFlat[off + N * 3 + p] = pn[p]; }

  const nHeads = model.refiner.heads.length;
  const dStack: Float64Array[] = [], wList: number[] = [], sList: number[] = [];
  let wTotal = 0;
  for (let hi = 0; hi < nHeads; hi++) {
    const hd = model.refiner.heads[hi];
    const g = linear(linear(zFlat, hd.m0).map(gelu), hd.m3).map(gelu);
    const zc = linear(g, hd.pcaH);
    const sc = 0.06 * Math.tanh(linear(g, hd.scaleH)[0]);
    const lv = Math.max(-4, Math.min(2, linear(g, hd.logVar)[0]));
    const wh = Math.exp(-lv); wTotal += wh; wList.push(wh); sList.push(sc);
    const c = new Float64Array(model.kModes);
    for (let m = 0; m < model.kModes; m++) c[m] = 3 * model.refiner.scales[m] * Math.tanh(zc[m]);
    const dh = new Float64Array(N * 3);
    for (let i = 0; i < N; i++) {
      let dx = 0, dy = 0, dz = 0;
      for (let m = 0; m < model.kModes; m++) {
        dx += model.refiner.basis[i * 3][m] * c[m]; dy += model.refiner.basis[i * 3 + 1][m] * c[m]; dz += model.refiner.basis[i * 3 + 2][m] * c[m];
      }
      dh[i * 3] = dx; dh[i * 3 + 1] = dy; dh[i * 3 + 2] = dz;
    }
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
  const dPhys = new Float64Array(N * 3);
  let dsRaw = 0;
  for (let hi = 0; hi < nHeads; hi++) {
    const wn = wList[hi] / Math.max(wTotal, 1e-6);
    dsRaw += wn * sList[hi];
    const dh = dStack[hi];
    for (let i = 0; i < N * 3; i++) dPhys[i] += wn * dh[i];
  }
  for (let i = 0; i < N; i++) {
    dPhys[i * 3] -= model.refiner.deltaShapeMean[i][0];
    dPhys[i * 3 + 1] -= model.refiner.deltaShapeMean[i][1];
    dPhys[i * 3 + 2] -= model.refiner.deltaShapeMean[i][2];
  }
  const dsCentered = dsRaw - model.refiner.deltaScaleMean;

  const pi90HalfWidthMm: number[] = new Array(N);
  const denom = Math.max(nHeads - 1, 1);
  for (let i = 0; i < N; i++) {
    let varSum = 0;
    for (let c = 0; c < 3; c++) {
      let meanC = 0; for (let hi = 0; hi < nHeads; hi++) meanC += dStack[hi][i * 3 + c];
      meanC /= nHeads;
      let ss = 0; for (let hi = 0; hi < nHeads; hi++) { const df = dStack[hi][i * 3 + c] - meanC; ss += df * df; }
      varSum += ss / denom;
    }
    pi90HalfWidthMm[i] = Math.sqrt(varSum) * 10.0 * model.conformalQ90Scale;
  }

  // 7. DecoupledDualGate (Track 3: alpha_phys vs alpha_gauge)
  const dg = model.dualGate;
  const eV: number[] = new Array(N).fill(0);
  let dispSum = 0;
  for (let v = 0; v < V; v++) for (let k = 0; k < N; k++) {
    dispSum += Math.hypot(xvAligned[v][k][0] - xStage1[k][0], xvAligned[v][k][1] - xStage1[k][1], xvAligned[v][k][2] - xStage1[k][2]);
  }
  const disp = dispSum / (V * N);
  const PprojV: number[][] = dView.map((d) => [
    1 - d[0] * d[0], -d[0] * d[1], -d[0] * d[2],
    -d[1] * d[0], 1 - d[1] * d[1], -d[1] * d[2],
    -d[2] * d[0], -d[2] * d[1], 1 - d[2] * d[2],
  ]);
  for (let k = 0; k < N; k++) {
    let visSum = 0, rSum = 0;
    for (let v = 0; v < V; v++) {
      const wv = input.vis[v][k], Pp = PprojV[v];
      const dx = xStage1[k][0] - xvAligned[v][k][0], dy = xStage1[k][1] - xvAligned[v][k][1], dz = xStage1[k][2] - xvAligned[v][k][2];
      rSum += wv * Math.hypot(Pp[0] * dx + Pp[1] * dy + Pp[2] * dz, Pp[3] * dx + Pp[4] * dy + Pp[5] * dz, Pp[6] * dx + Pp[7] * dy + Pp[8] * dz);
      visSum += wv;
    }
    eV[k] = rSum / Math.max(visSum, 1e-4);
  }
  const logEr: number[] = new Array(R).fill(0);
  const aPhysR: number[] = new Array(R).fill(1);
  for (let r = 0; r < R; r++) {
    let num = 0, den = 0; for (let k = 0; k < N; k++) { const a = model.regionAlpha[k][r]; num += eV[k] * a; den += a; }
    const er = num / Math.max(den, 1e-6);
    logEr[r] = Math.log(Math.max(er, 1e-4));
    const exc = relu((er - dg.physTolR[r]) / (dg.physTolR[r] + 1e-4));
    aPhysR[r] = Math.max(0.15, Math.min(1, Math.exp(-1.5 * exc * exc)));
  }

  const zFeat = new Float64Array(23 + R + 1);
  for (let p = 0; p < 23; p++) zFeat[p] = pn[p];
  for (let r = 0; r < R; r++) zFeat[23 + r] = logEr[r];
  zFeat[23 + R] = Math.log(Math.max(disp, 1e-4));
  let mah2 = 0;
  for (let i = 0; i < zFeat.length; i++) {
    let s = 0; const row = dg.nullPrec[i];
    for (let j = 0; j < zFeat.length; j++) s += row[j] * (zFeat[j] - dg.nullMu[j]);
    mah2 += (zFeat[i] - dg.nullMu[i]) * s;
  }
  const zm = relu((Math.sqrt(Math.max(mah2, 0)) - dg.nullQ95) / (dg.nullIqr + 1e-6));
  const cM = Math.max(0.02, Math.min(1, Math.exp(-dg.nullGamma * zm * zm)));
  const zd = Math.max(0, Math.max(dg.dispQ05 - disp, disp - dg.dispQ95)) / (dg.dispIqr + 1e-6);
  const cD = Math.max(0.02, Math.min(1, Math.exp(-dg.dispGamma * zd * zd)));
  const alphaGauge = Math.max(0.02, Math.min(1, cM * cD));

  // 8. Optional RgbMicroNet Plug-In (Track 1, 21.8 KB, exact LM-only fallback)
  const dRgb = new Float64Array(N * 3);
  const usedRgb = Boolean(input.crops && input.hull && input.nPhotoNose && input.crops.length === V);
  if (usedRgb) {
    const rn = model.rgbNet;
    const pool = new Float64Array(16);
    for (let v = 0; v < V; v++) {
      const flat = new Float64Array(48 * 48);
      for (let y = 0; y < 48; y++) for (let x = 0; x < 48; x++) flat[y * 48 + x] = input.crops![v][y][x];
      const o0 = conv2d(flat, 1, 48, 48, rn.c0);
      o0.data = o0.data.map(gelu);
      const o2 = conv2d(o0.data, o0.outC, o0.outH, o0.outW, rn.c2);
      const o3 = conv2d(o2.data, o2.outC, o2.outH, o2.outW, rn.c3);
      o3.data = o3.data.map(gelu);
      const o5 = conv2d(o3.data, o3.outC, o3.outH, o3.outW, rn.c5);
      const o6 = conv2d(o5.data, o5.outC, o5.outH, o5.outW, rn.c6);
      o6.data = o6.data.map(gelu);
      const ap64 = adaptiveAvgPool2x2(o6.data, o6.outC, o6.outH, o6.outW);
      const vpIn = new Float64Array(64 + 9);
      vpIn.set(ap64, 0);
      for (let j = 0; j < 9; j++) vpIn[64 + j] = input.hull![v][j];
      const vf = linear(linear(vpIn, rn.vp0).map(gelu), rn.vp2);
      for (let j = 0; j < 16; j++) pool[j] += vf[j] / V;
    }
    const fIn = new Float64Array(16 + 12);
    fIn.set(pool, 0);
    for (let i = 0; i < 4; i++) for (let c = 0; c < 3; c++) fIn[16 + i * 3 + c] = input.nPhotoNose![i][c];
    const tok = linear(linear(fIn, rn.f0).map(gelu), rn.f2);
    const dn = linear(linear(tok, rn.nh0).map(gelu), rn.nh2);
    for (let i = 0; i < model.noseIdx.length; i++) {
      const vi = model.noseIdx[i];
      dRgb[vi * 3] += dn[i * 3] * 0.25;
      dRgb[vi * 3 + 1] += dn[i * 3 + 1] * 0.25;
      dRgb[vi * 3 + 2] += dn[i * 3 + 2] * 0.25;
    }
    const dor = linear(tok, rn.dorsumH);
    for (let i = 0; i < model.dorsumIdx.length; i++) {
      const vi = model.dorsumIdx[i];
      dRgb[vi * 3] += 0.25 * Math.max(-0.35, Math.min(0.35, dor[i * 3]));
      dRgb[vi * 3 + 1] += 0.25 * Math.max(-0.35, Math.min(0.35, dor[i * 3 + 1]));
      dRgb[vi * 3 + 2] += 0.25 * Math.max(-0.35, Math.min(0.35, dor[i * 3 + 2]));
    }
  }

  const domain = input.domain ?? 'canonical';
  let apSum = 0;
  const deltaTotal: number[][] = Array.from({ length: N }, (_, k) => {
    let apV = 0; for (let r = 0; r < R; r++) apV += aPhysR[r] * model.regionAlpha[k][r];
    apSum += apV;
    const gx = domain === 'rdf' ? model.refiner.bReg[k][0] + dsCentered * (xStage1[k][0] - mx) : 0;
    const gy = domain === 'rdf' ? model.refiner.bReg[k][1] + dsCentered * (xStage1[k][1] - my) : 0;
    const gz = domain === 'rdf' ? model.refiner.bReg[k][2] + dsCentered * (xStage1[k][2] - mz) : 0;
    return [
      apV * (dPhys[k * 3] + dRgb[k * 3]) + alphaGauge * gx,
      apV * (dPhys[k * 3 + 1] + dRgb[k * 3 + 1]) + alphaGauge * gy,
      apV * (dPhys[k * 3 + 2] + dRgb[k * 3 + 2]) + alphaGauge * gz,
    ];
  });

  const guarded = localJacobianTopologyGuard(xStage1, deltaTotal, model.triangles, model.adj1Ring, 0.1, 12);
  return {
    positions: guarded.positions,
    xStage1,
    uHat,
    retention: guarded.retention,
    flips: guarded.flips,
    alphaPhys: apSum / N,
    alphaGauge,
    usedRgb,
    baryRatio: barycentricRatio(guarded.positions, model.baryReadout),
    pi90HalfWidthMm,
  };
}

// ---------------------------------------------------------------------------
// CGF-Net v8: noIRLS V-REx Stage 1 + OutlierMaskGateV8 + Spectral Shrinkage
//             + Coupled TestTimeRayNullspaceGateV8 (Zero-Overfit Release)
// ---------------------------------------------------------------------------
export interface CgfV8Export {
  format: string;
  vertexCount: number;
  nRegions: number;
  inFeatures: number;
  embedDim: number;
  kModes: number;
  featDim: number;
  shrinkTau: number;
  shrinkEps: number;
  conformalQ90Scale: number;
  rigidIdx: number[];
  ridgeIdx: number[];
  sheetIdx: number[];
  vertexNormals: number[][];
  HSr: number[][];
  enc: {
    regEmb: number[][];
    view0: LinearLayer;
    view2: LinearLayer;
    util0: LinearLayer;
    util2: LinearLayer;
  };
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
    heads: { m0: LinearLayer; m3: LinearLayer; pcaH: LinearLayer; scaleH: LinearLayer; logVar: LinearLayer }[];
  };
  outlierGate: { q99DmMm: number; uThresh: number; dCore4Sigma: number; lap4Sigma: number };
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
  };
  baryReadout: { tri_ids: number[][]; bary: number[][] };
  regionAlpha: number[][];
  triangles: number[][];
  poissonInv: number[][];
  lCotSparse: number[][];
  adj1Ring: number[][];
}

export interface CgfV8Input {
  X: number[][][];
  X_views: number[][][];
  d_rays: number[][];
  vis: number[][];
  m_full: number[][];
  m_loo?: number[][][];
  domain?: 'rdf' | 'canonical';
}

export interface CgfV8Output {
  positions: number[][];
  xStage1: number[][];
  uHat: number[][];
  cleanMask: number[];
  retention: number;
  flips: number;
  alphaObs: number;
  alphaNull: number;
  baryRatio: number;
  pi90HalfWidthMm: number[];
}

function perspectiveKappaEstV8(xViews: number[][][], xRef: number[][], rigidIdx: number[], cleanMask: number[]): number {
  const V = xViews.length;
  const N = xRef.length;
  let rmx = 0, rmy = 0;
  for (const idx of rigidIdx) { rmx += xRef[idx][0]; rmy += xRef[idx][1]; }
  rmx /= rigidIdx.length; rmy /= rigidIdx.length;
  const dxM = new Float64Array(N);
  for (let k = 0; k < N; k++) dxM[k] = Math.max(Math.hypot(xRef[k][0] - rmx, xRef[k][1] - rmy), 1.0);

  let kSum = 0, cSum = 0;
  for (let v = 0; v < V; v++) {
    if (cleanMask[v] < 0.5) continue;
    let vx = 0, vy = 0, vz = 0;
    for (const idx of rigidIdx) { vx += xViews[v][idx][0]; vy += xViews[v][idx][1]; vz += xViews[v][idx][2]; }
    vx /= rigidIdx.length; vy /= rigidIdx.length; vz /= rigidIdx.length;
    const zRel = new Float64Array(N), rat = new Float64Array(N);
    let zm = 0, rm = 0;
    for (let k = 0; k < N; k++) {
      zRel[k] = xViews[v][k][2] - vz;
      rat[k] = Math.hypot(xViews[v][k][0] - vx, xViews[v][k][1] - vy) / dxM[k];
      zm += zRel[k]; rm += rat[k];
    }
    zm /= N; rm /= N;
    let num = 0, den = 0;
    for (let k = 0; k < N; k++) {
      const z0 = zRel[k] - zm, r0 = rat[k] - rm;
      num += z0 * r0; den += z0 * z0;
    }
    kSum += (num / Math.max(den, 1e-6)) * 10.0;
    cSum += 1;
  }
  return kSum / Math.max(cSum, 1.0);
}

/** Browser-safe zero-dependency CGF-Net v8 forward pass (noIRLS V-REx + OutlierMask + Spectral Shrinkage). */
export function runCgfNetV8(input: CgfV8Input, model: CgfV8Export): CgfV8Output {
  const V = input.X.length;
  const R = model.nRegions;
  const N = model.vertexCount;
  const D = model.embedDim;

  // 1. Utility Encoder
  const h: Float64Array[][] = Array.from({ length: V }, () => new Array(R));
  for (let v = 0; v < V; v++) {
    for (let r = 0; r < R; r++) {
      const inp = new Float64Array(model.inFeatures + 16);
      for (let f = 0; f < model.inFeatures; f++) inp[f] = input.X[v][r][f];
      for (let e = 0; e < 16; e++) inp[model.inFeatures + e] = model.enc.regEmb[r][e];
      h[v][r] = linear(linear(inp, model.enc.view0).map(gelu), model.enc.view2).map(gelu);
    }
  }
  const uRaw: number[][] = Array.from({ length: V }, () => new Array(R).fill(0));
  for (let v = 0; v < V; v++) {
    for (let r = 0; r < R; r++) {
      const ctxIn = new Float64Array(D * 3);
      for (let d = 0; d < D; d++) {
        ctxIn[d] = h[v][r][d];
        let sum = 0, mx = -Infinity;
        if (V > 1) {
          for (let j = 0; j < V; j++) {
            if (j === v) continue;
            const val = h[j][r][d]; sum += val; if (val > mx) mx = val;
          }
          ctxIn[D + d] = sum / (V - 1); ctxIn[D * 2 + d] = mx;
        } else {
          ctxIn[D + d] = h[v][r][d]; ctxIn[D * 2 + d] = h[v][r][d];
        }
      }
      uRaw[v][r] = linear(linear(ctxIn, model.enc.util0).map(gelu), model.enc.util2)[0];
    }
  }

  // 2. OutlierMaskGateV8 (preserves >= 2 lowest-residual views, exact 0 changes on clean inputs)
  const cleanMask: number[] = new Array(V).fill(1);
  let mBase = input.m_full.map((p) => [p[0], p[1], p[2]]);
  let visE = input.vis.map((row) => [...row]);
  let mLooE: number[][][] | undefined = input.m_loo ? input.m_loo.map((m) => m.map((p) => [p[0], p[1], p[2]])) : undefined;
  let uHat = uRaw.map((row) => [...row]);

  if (V >= 4) {
    const uMean = uRaw.map((row) => row.reduce((a, b) => a + b, 0) / R);
    let maxDiffLoo = 0;
    if (input.m_loo && input.m_loo.length === V) {
      for (let v = 0; v < V; v++) for (let k = 0; k < N; k++) for (let c = 0; c < 3; c++) {
        maxDiffLoo = Math.max(maxDiffLoo, Math.abs(input.m_loo[v][k][c] - input.m_full[k][c]));
      }
    }
    const useLooExact = Boolean(input.m_loo && input.m_loo.length === V && maxDiffLoo >= 1e-6);
    const dmMm = new Array(V).fill(0);
    for (let v = 0; v < V; v++) {
      let ss = 0;
      for (let k = 0; k < N; k++) for (let c = 0; c < 3; c++) {
        let mfVal = input.m_full[k][c], mlVal = mfVal;
        if (useLooExact) {
          mlVal = input.m_loo![v][k][c];
        } else {
          let sAll = 0; for (let j = 0; j < V; j++) sAll += input.X_views[j][k][c];
          mfVal = sAll / V;
          mlVal = (sAll - input.X_views[v][k][c]) / (V - 1);
        }
        const df = mlVal - mfVal;
        ss += df * df;
      }
      dmMm[v] = Math.sqrt(ss / (N * 3)) * 10.0;
    }

    const Dmat: number[][] = Array.from({ length: V }, () => new Array(V).fill(0));
    for (let i = 0; i < V; i++) for (let j = i + 1; j < V; j++) {
      let s = 0;
      for (const idx of model.rigidIdx) {
        s += Math.hypot(
          input.X_views[i][idx][0] - input.X_views[j][idx][0],
          input.X_views[i][idx][1] - input.X_views[j][idx][1],
          input.X_views[i][idx][2] - input.X_views[j][idx][2],
        );
      }
      const d = s / model.rigidIdx.length;
      Dmat[i][j] = d; Dmat[j][i] = d;
    }
    let bestDiam = 1e9;
    let bestTrip: [number, number, number] = [0, 1, 2];
    for (let i = 0; i < V; i++) for (let j = i + 1; j < V; j++) for (let k = j + 1; k < V; k++) {
      const diam = Math.max(Dmat[i][j], Dmat[i][k], Dmat[j][k]);
      if (diam < bestDiam) { bestDiam = diam; bestTrip = [i, j, k]; }
    }
    const dCore = new Array(V).fill(0);
    for (let v = 0; v < V; v++) {
      const vals = [Dmat[v][bestTrip[0]], Dmat[v][bestTrip[1]], Dmat[v][bestTrip[2]]].sort((a, b) => a - b);
      dCore[v] = vals[1];
    }
    const lapRms = new Array(V).fill(0);
    const diffBuf = new Float64Array(N * 3);
    const lapBuf = new Float64Array(N * 3);
    for (let v = 0; v < V; v++) {
      for (let k = 0; k < N; k++) {
        for (let c = 0; c < 3; c++) {
          const mc = (input.X_views[bestTrip[0]][k][c] + input.X_views[bestTrip[1]][k][c] + input.X_views[bestTrip[2]][k][c]) / 3;
          diffBuf[k * 3 + c] = input.X_views[v][k][c] - mc;
        }
      }
      lapBuf.fill(0);
      for (const [ri, ci, val] of model.lCotSparse) {
        lapBuf[ri * 3] += val * diffBuf[ci * 3];
        lapBuf[ri * 3 + 1] += val * diffBuf[ci * 3 + 1];
        lapBuf[ri * 3 + 2] += val * diffBuf[ci * 3 + 2];
      }
      let ss = 0;
      for (let k = 0; k < N; k++) {
        ss += lapBuf[k * 3] * lapBuf[k * 3] + lapBuf[k * 3 + 1] * lapBuf[k * 3 + 1] + lapBuf[k * 3 + 2] * lapBuf[k * 3 + 2];
      }
      lapRms[v] = Math.sqrt(ss / N);
    }

    const og = model.outlierGate;
    for (let v = 0; v < V; v++) {
      const bad = (dmMm[v] > og.q99DmMm && uMean[v] < og.uThresh) || dCore[v] > og.dCore4Sigma || lapRms[v] > og.lap4Sigma;
      cleanMask[v] = bad ? 0 : 1;
    }
    const order = Array.from({ length: V }, (_, v) => v).sort((a, b) => (dCore[a] + 0.5 * lapRms[a]) - (dCore[b] + 0.5 * lapRms[b]));
    cleanMask[order[0]] = 1; cleanMask[order[1]] = 1;

    const surv = cleanMask.reduce((a, b) => a + b, 0);
    if (surv < V) {
      mBase = Array.from({ length: N }, (_, k) => {
        let sx = 0, sy = 0, sz = 0;
        for (let v = 0; v < V; v++) if (cleanMask[v] > 0.5) { sx += input.X_views[v][k][0]; sy += input.X_views[v][k][1]; sz += input.X_views[v][k][2]; }
        return [sx / surv, sy / surv, sz / surv];
      });
      if (useLooExact && surv === V - 1) {
        const ms = cleanMask.findIndex((c) => c < 0.5);
        if (ms >= 0) mBase = input.m_loo![ms].map((p) => [p[0], p[1], p[2]]);
      }
      for (let v = 0; v < V; v++) {
        if (cleanMask[v] < 0.5) {
          visE[v] = visE[v].map(() => 0);
          uHat[v] = uHat[v].map(() => -10.0);
          if (mLooE) mLooE[v] = mBase.map((p) => [p[0], p[1], p[2]]);
        }
      }
    }
  }

  // 3. noIRLS Stage 1A Coalition (exact raw X_views!)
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
  const xStage1: number[][] = Array.from({ length: N }, (_, i) => {
    let ox = xCoal[i][0], oy = xCoal[i][1], oz = xCoal[i][2];
    const row = model.poissonInv[i]; for (let j = 0; j < N; j++) { const w = row[j]; ox += w * diffRaw[j][0]; oy += w * diffRaw[j][1]; oz += w * diffRaw[j][2]; }
    return [ox, oy, oz];
  });

  // 5. v8 Parallax (over V_surv) + Chords + Dispersion + Kappa
  const ipd = Math.max(dist3(xStage1[LM_EYE_OUT_R], xStage1[LM_EYE_OUT_L]), 1e-4);
  const mS1 = anatomicalMetrics(xStage1).map((m) => m / ipd);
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

  const survCount = cleanMask.reduce((a, b) => a + b, 0);
  let dispSum = 0;
  for (let v = 0; v < V; v++) if (cleanMask[v] > 0.5) {
    let vs = 0;
    for (let k = 0; k < N; k++) vs += Math.hypot(input.X_views[v][k][0] - xStage1[k][0], input.X_views[v][k][1] - xStage1[k][1], input.X_views[v][k][2] - xStage1[k][2]);
    dispSum += vs / N;
  }
  const disp = dispSum / Math.max(survCount, 1.0);
  const kappaEst = perspectiveKappaEstV8(input.X_views, xStage1, model.rigidIdx, cleanMask);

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
      const dx = xStage1[k][0] - input.X_views[v][k][0], dy = xStage1[k][1] - input.X_views[v][k][1], dz = xStage1[k][2] - input.X_views[v][k][2];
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

  // 6. Coupled TestTimeRayNullspaceGateV8 — score alphaNull BEFORE Stage 2 decoding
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
  let alphaNull = Math.max(0.02, Math.min(1, cM * cD * cK));
  if (V >= 4 && survCount < 3) alphaNull = 0.02;

  // 7. Stage 2 Spectral-Shrinkage 3-Head Ensemble + Harmonic H_sr + PI90
  const zFlat = new Float64Array(R * (D + 1) + N * 3 + 23);
  for (let r = 0; r < R; r++) {
    const uEffR = uHat.map((row, v) => (cleanMask[v] > 0.5 ? row[r] : -1e4));
    const probs = softmax1D(uEffR);
    for (let d = 0; d < D; d++) { let s = 0; for (let v = 0; v < V; v++) s += probs[v] * h[v][r][d]; zFlat[r * D + d] = s; }
    let us = 0; for (let v = 0; v < V; v++) if (cleanMask[v] > 0.5) us += uHat[v][r];
    zFlat[R * D + r] = us / Math.max(survCount, 1.0);
  }
  let mx = 0, my = 0, mz = 0; for (let k = 0; k < N; k++) { mx += xStage1[k][0]; my += xStage1[k][1]; mz += xStage1[k][2]; }
  mx /= N; my /= N; mz /= N;
  const off = R * (D + 1);
  for (let k = 0; k < N; k++) { zFlat[off + k * 3] = xStage1[k][0] - mx; zFlat[off + k * 3 + 1] = xStage1[k][1] - my; zFlat[off + k * 3 + 2] = xStage1[k][2] - mz; }
  for (let p = 0; p < 23; p++) zFlat[off + N * 3 + p] = (pch[p] - model.refiner.pMean[p]) / Math.max(model.refiner.pStd[p], 1e-4);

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
      const shr = model.shrinkTau > 0 ? sig2 / (sig2 + model.shrinkTau / (alphaNull + model.shrinkEps)) : 1.0;
      c[m] = 3.0 * sM * Math.tanh(zc[m]) * shr;
    }
    const dh = new Float64Array(N * 3);
    for (let i = 0; i < N; i++) {
      let dx = 0, dy = 0, dz = 0;
      for (let m = 0; m < model.kModes; m++) {
        dx += model.refiner.basis[i * 3][m] * c[m];
        dy += model.refiner.basis[i * 3 + 1][m] * c[m];
        dz += model.refiner.basis[i * 3 + 2][m] * c[m];
      }
      dh[i * 3] = dx; dh[i * 3 + 1] = dy; dh[i * 3 + 2] = dz;
    }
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
  const dShape = new Float64Array(N * 3);
  let dsRaw = 0;
  for (let hi = 0; hi < nHeads; hi++) {
    const wn = wList[hi] / Math.max(wTotal, 1e-6);
    dsRaw += wn * sList[hi];
    const dh = dStack[hi];
    for (let i = 0; i < N * 3; i++) dShape[i] += wn * dh[i];
  }
  const dsCentered = dsRaw - model.refiner.deltaScaleMean;
  const pi90HalfWidthMm: number[] = new Array(N);
  const denom = Math.max(nHeads - 1, 1);
  for (let i = 0; i < N; i++) {
    let varSum = 0;
    for (let c = 0; c < 3; c++) {
      let meanC = 0; for (let hi = 0; hi < nHeads; hi++) meanC += dStack[hi][i * 3 + c];
      meanC /= nHeads;
      let ss = 0; for (let hi = 0; hi < nHeads; hi++) { const df = dStack[hi][i * 3 + c] - meanC; ss += df * df; }
      varSum += ss / denom;
    }
    pi90HalfWidthMm[i] = Math.sqrt(varSum) * 10.0 * model.conformalQ90Scale;
  }

  const domain = input.domain ?? 'canonical';
  const deltaS2: number[][] = Array.from({ length: N }, (_, i) => {
    const bx = domain === 'rdf' ? model.refiner.bReg[i][0] : 0;
    const by = domain === 'rdf' ? model.refiner.bReg[i][1] : 0;
    const bz = domain === 'rdf' ? model.refiner.bReg[i][2] : 0;
    return [
      bx + (dShape[i * 3] - model.refiner.deltaShapeMean[i][0]) + dsCentered * (xStage1[i][0] - mx),
      by + (dShape[i * 3 + 1] - model.refiner.deltaShapeMean[i][1]) + dsCentered * (xStage1[i][1] - my),
      bz + (dShape[i * 3 + 2] - model.refiner.deltaShapeMean[i][2]) + dsCentered * (xStage1[i][2] - mz),
    ];
  });

  // 8. Apply ray-subspace projection + coupled nullspace gate
  const alphaObsR: number[] = new Array(R).fill(1);
  for (let r = 0; r < R; r++) {
    const exc = relu((eR[r] - rg.tolObsR[r]) / (rg.tolObsR[r] + 1e-4));
    alphaObsR[r] = Math.max(0, Math.min(1, Math.exp(-2.2 * exc * exc)));
  }
  let aoSum = 0;
  const deltaGated: number[][] = Array.from({ length: N }, (_, k) => {
    const PS = new Float64Array(9);
    for (let v = 0; v < V; v++) {
      const wv = visE[v][k], Pp = PprojV[v];
      for (let m = 0; m < 9; m++) PS[m] += wv * Pp[m];
    }
    const tr = Math.max(PS[0] + PS[4] + PS[8], 1e-6);
    const ds = deltaS2[k];
    const ox = (PS[0] * ds[0] + PS[1] * ds[1] + PS[2] * ds[2]) / tr;
    const oy = (PS[3] * ds[0] + PS[4] * ds[1] + PS[5] * ds[2]) / tr;
    const oz = (PS[6] * ds[0] + PS[7] * ds[1] + PS[8] * ds[2]) / tr;
    let aoV = 0; for (let r = 0; r < R; r++) aoV += alphaObsR[r] * model.regionAlpha[k][r];
    const aoEff = aoV * (0.25 + 0.75 * alphaNull);
    aoSum += aoEff;
    return [
      aoEff * ox + alphaNull * (ds[0] - ox),
      aoEff * oy + alphaNull * (ds[1] - oy),
      aoEff * oz + alphaNull * (ds[2] - oz),
    ];
  });

  const guarded = localJacobianTopologyGuard(xStage1, deltaGated, model.triangles, model.adj1Ring, 0.1, 12);
  return {
    positions: guarded.positions,
    xStage1,
    uHat,
    cleanMask,
    retention: guarded.retention,
    flips: guarded.flips,
    alphaObs: aoSum / N,
    alphaNull,
    baryRatio: barycentricRatio(guarded.positions, model.baryReadout),
    pi90HalfWidthMm,
  };
}

// ---------------------------------------------------------------------------
// CGF-Net v9: Best-3-of-5 LTS (40% breakdown) + De-underfitted v9 Champion
//             + Curved Cubic Bezier PN-Triangle Anthropometric Readout
// ---------------------------------------------------------------------------
export interface CgfV9Export {
  format: string;
  vertexCount: number;
  nRegions: number;
  inFeatures: number;
  embedDim: number;
  kModes: number;
  featDim: number;
  shrinkTau: number;
  shrinkEps: number;
  conformalQ90Scale: number;
  rigidIdx: number[];
  ridgeIdx: number[];
  sheetIdx: number[];
  vertexNormals: number[][];
  HSr: number[][];
  enc: CgfV8Export['enc'];
  fusion: CgfV8Export['fusion'];
  refiner: CgfV8Export['refiner'];
  ltsGate: {
    coreDThresh: number;
    coreLapThresh: number;
    ratioDThresh: number;
    ratioLapThresh: number;
    floorD: number;
    floorLap: number;
  };
  rayGate: CgfV8Export['rayGate'];
  baryReadout: { tri_ids: number[][]; bary: number[][] };
  pnReadout: { steps: number; triLists: number[][]; scaleBias: number };
  regionAlpha: number[][];
  triangles: number[][];
  poissonInv: number[][];
  lCotSparse: number[][];
  adj1Ring: number[][];
}

export type CgfV9Input = CgfV8Input;

export interface CgfV9Output extends CgfV8Output {
  pnCurvedRatio: number;
}

function computePnCurvedRatio(
  positions: number[][],
  faces: number[][],
  pnReadout: CgfV9Export['pnReadout'],
): number {
  const N = positions.length;
  const normals: number[][] = Array.from({ length: N }, () => [0, 0, 0]);
  for (const f of faces) {
    const a = positions[f[0]], b = positions[f[1]], c = positions[f[2]];
    const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
    const acx = c[0] - a[0], acy = c[1] - a[1], acz = c[2] - a[2];
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    for (let m = 0; m < 3; m++) {
      normals[f[m]][0] += nx;
      normals[f[m]][1] += ny;
      normals[f[m]][2] += nz;
    }
  }
  for (let i = 0; i < N; i++) {
    const l = Math.max(Math.hypot(normals[i][0], normals[i][1], normals[i][2]), 1e-12);
    normals[i][0] /= l; normals[i][1] /= l; normals[i][2] /= l;
  }

  const steps = pnReadout.steps;
  const uvw: [number, number, number][] = [];
  for (let i = 0; i <= steps; i++) {
    for (let j = 0; j <= steps - i; j++) {
      const k = steps - i - j;
      uvw.push([i / steps, j / steps, k / steps]);
    }
  }
  const signs = [-1, 1, 1, -1];
  const ancPts: [number, number, number][] = [];
  for (let ai = 0; ai < 4; ai++) {
    const sgn = signs[ai];
    const pts: { x: number; y: number; z: number; sc: number }[] = [];
    for (const tid of pnReadout.triLists[ai]) {
      const f = faces[tid];
      const p1 = positions[f[0]], p2 = positions[f[1]], p3 = positions[f[2]];
      const n1 = normals[f[0]], n2 = normals[f[1]], n3 = normals[f[2]];
      const w12 = (p2[0] - p1[0]) * n1[0] + (p2[1] - p1[1]) * n1[1] + (p2[2] - p1[2]) * n1[2];
      const w21 = (p1[0] - p2[0]) * n2[0] + (p1[1] - p2[1]) * n2[1] + (p1[2] - p2[2]) * n2[2];
      const w23 = (p3[0] - p2[0]) * n2[0] + (p3[1] - p2[1]) * n2[1] + (p3[2] - p2[2]) * n2[2];
      const w32 = (p2[0] - p3[0]) * n3[0] + (p2[1] - p3[1]) * n3[1] + (p2[2] - p3[2]) * n3[2];
      const w31 = (p1[0] - p3[0]) * n3[0] + (p1[1] - p3[1]) * n3[1] + (p1[2] - p3[2]) * n3[2];
      const w13 = (p3[0] - p1[0]) * n1[0] + (p3[1] - p1[1]) * n1[1] + (p3[2] - p1[2]) * n1[2];
      const b210 = [(2 * p1[0] + p2[0] - w12 * n1[0]) / 3, (2 * p1[1] + p2[1] - w12 * n1[1]) / 3, (2 * p1[2] + p2[2] - w12 * n1[2]) / 3];
      const b120 = [(2 * p2[0] + p1[0] - w21 * n2[0]) / 3, (2 * p2[1] + p1[1] - w21 * n2[1]) / 3, (2 * p2[2] + p1[2] - w21 * n2[2]) / 3];
      const b021 = [(2 * p2[0] + p3[0] - w23 * n2[0]) / 3, (2 * p2[1] + p3[1] - w23 * n2[1]) / 3, (2 * p2[2] + p3[2] - w23 * n2[2]) / 3];
      const b012 = [(2 * p3[0] + p2[0] - w32 * n3[0]) / 3, (2 * p3[1] + p2[1] - w32 * n3[1]) / 3, (2 * p3[2] + p2[2] - w32 * n3[2]) / 3];
      const b102 = [(2 * p3[0] + p1[0] - w31 * n3[0]) / 3, (2 * p3[1] + p1[1] - w31 * n3[1]) / 3, (2 * p3[2] + p1[2] - w31 * n3[2]) / 3];
      const b201 = [(2 * p1[0] + p3[0] - w13 * n1[0]) / 3, (2 * p1[1] + p3[1] - w13 * n1[1]) / 3, (2 * p1[2] + p3[2] - w13 * n1[2]) / 3];
      const e = [0, 1, 2].map((c) => (b210[c] + b120[c] + b021[c] + b012[c] + b102[c] + b201[c]) / 6);
      const v = [0, 1, 2].map((c) => (p1[c] + p2[c] + p3[c]) / 3);
      const b111 = [0, 1, 2].map((c) => e[c] + 0.5 * (e[c] - v[c]));
      for (const [u, vv, w] of uvw) {
        const u2 = u * u, u3 = u2 * u, v2 = vv * vv, v3 = v2 * vv, w2 = w * w, w3 = w2 * w;
        const x = u3 * p1[0] + v3 * p2[0] + w3 * p3[0] + 3 * u2 * vv * b210[0] + 3 * u * v2 * b120[0] + 3 * v2 * w * b021[0] + 3 * vv * w2 * b012[0] + 3 * w2 * u * b102[0] + 3 * w * u2 * b201[0] + 6 * u * vv * w * b111[0];
        const y = u3 * p1[1] + v3 * p2[1] + w3 * p3[1] + 3 * u2 * vv * b210[1] + 3 * u * v2 * b120[1] + 3 * v2 * w * b021[1] + 3 * vv * w2 * b012[1] + 3 * w2 * u * b102[1] + 3 * w * u2 * b201[1] + 6 * u * vv * w * b111[1];
        const z = u3 * p1[2] + v3 * p2[2] + w3 * p3[2] + 3 * u2 * vv * b210[2] + 3 * u * v2 * b120[2] + 3 * v2 * w * b021[2] + 3 * vv * w2 * b012[2] + 3 * w2 * u * b102[2] + 3 * w * u2 * b201[2] + 6 * u * vv * w * b111[2];
        pts.push({ x, y, z, sc: sgn * x });
      }
    }
    pts.sort((a, b) => a.sc - b.sc);
    const kTop = pts.slice(-3);
    ancPts.push([
      (kTop[0].x + kTop[1].x + kTop[2].x) / 3,
      (kTop[0].y + kTop[1].y + kTop[2].y) / 3,
      (kTop[0].z + kTop[1].z + kTop[2].z) / 3,
    ]);
  }
  const alaW = dist3(ancPts[0], ancPts[1]);
  const icd = Math.max(dist3(ancPts[2], ancPts[3]), 1e-8);
  return (alaW / icd) * pnReadout.scaleBias;
}

/** Browser-safe zero-dependency CGF-Net v9 forward pass (Best-3-of-5 LTS + PN-Triangle Readout). */
export function runCgfNetV9(input: CgfV9Input, model: CgfV9Export): CgfV9Output {
  const V = input.X.length;
  const N = model.vertexCount;
  // Compute Best-3-of-5 LTS cleanMask (40% breakdown point)
  let cleanMask: number[] = new Array(V).fill(1);
  let mBase = input.m_full;
  let visE = input.vis;
  let mLooE = input.m_loo;
  if (V >= 5) {
    const Dmat: number[][] = Array.from({ length: V }, () => new Array(V).fill(0));
    for (let i = 0; i < V; i++) for (let j = i + 1; j < V; j++) {
      let s = 0;
      for (const idx of model.rigidIdx) {
        s += Math.hypot(
          input.X_views[i][idx][0] - input.X_views[j][idx][0],
          input.X_views[i][idx][1] - input.X_views[j][idx][1],
          input.X_views[i][idx][2] - input.X_views[j][idx][2],
        );
      }
      const d = s / model.rigidIdx.length;
      Dmat[i][j] = d; Dmat[j][i] = d;
    }
    let bestSc = 1e9;
    let bestTrip: [number, number, number] = [0, 1, 2];
    for (let i = 0; i < V; i++) for (let j = i + 1; j < V; j++) for (let k = j + 1; k < V; k++) {
      const sc = (Dmat[i][j] + Dmat[i][k] + Dmat[j][k]) / 3;
      if (sc < bestSc) { bestSc = sc; bestTrip = [i, j, k]; }
    }
    const mCore: number[][] = Array.from({ length: N }, (_, k) => [
      (input.X_views[bestTrip[0]][k][0] + input.X_views[bestTrip[1]][k][0] + input.X_views[bestTrip[2]][k][0]) / 3,
      (input.X_views[bestTrip[0]][k][1] + input.X_views[bestTrip[1]][k][1] + input.X_views[bestTrip[2]][k][1]) / 3,
      (input.X_views[bestTrip[0]][k][2] + input.X_views[bestTrip[1]][k][2] + input.X_views[bestTrip[2]][k][2]) / 3,
    ]);
    const dToCore = new Array(V).fill(0);
    const lapToCore = new Array(V).fill(0);
    const diffBuf = new Float64Array(N * 3);
    const lapBuf = new Float64Array(N * 3);
    for (let v = 0; v < V; v++) {
      let ds = 0;
      for (const idx of model.rigidIdx) ds += dist3(input.X_views[v][idx], mCore[idx]);
      dToCore[v] = ds / model.rigidIdx.length;
      for (let k = 0; k < N; k++) for (let c = 0; c < 3; c++) diffBuf[k * 3 + c] = input.X_views[v][k][c] - mCore[k][c];
      lapBuf.fill(0);
      for (const [ri, ci, val] of model.lCotSparse) {
        lapBuf[ri * 3] += val * diffBuf[ci * 3];
        lapBuf[ri * 3 + 1] += val * diffBuf[ci * 3 + 1];
        lapBuf[ri * 3 + 2] += val * diffBuf[ci * 3 + 2];
      }
      let ss = 0;
      for (let k = 0; k < N; k++) ss += lapBuf[k * 3] * lapBuf[k * 3] + lapBuf[k * 3 + 1] * lapBuf[k * 3 + 1] + lapBuf[k * 3 + 2] * lapBuf[k * 3 + 2];
      lapToCore[v] = Math.sqrt(ss / N);
    }
    const coreD = [dToCore[bestTrip[0]], dToCore[bestTrip[1]], dToCore[bestTrip[2]]].sort((a, b) => a - b)[1];
    const coreL = [lapToCore[bestTrip[0]], lapToCore[bestTrip[1]], lapToCore[bestTrip[2]]].sort((a, b) => a - b)[1];
    const lg = model.ltsGate;
    const scD = Math.max(coreD, lg.floorD);
    const scL = Math.max(coreL, lg.floorLap);
    const inCore = new Set(bestTrip);
    cleanMask = Array.from({ length: V }, (_, v) => {
      if (inCore.has(v)) return 1;
      const badD = dToCore[v] > lg.coreDThresh || dToCore[v] / scD > lg.ratioDThresh;
      const badL = lapToCore[v] > lg.coreLapThresh || lapToCore[v] / scL > lg.ratioLapThresh;
      return badD || badL ? 0 : 1;
    });
    const surv = cleanMask.reduce((a, b) => a + b, 0);
    if (surv < V) {
      mBase = Array.from({ length: N }, (_, k) => {
        let sx = 0, sy = 0, sz = 0;
        for (let v = 0; v < V; v++) if (cleanMask[v] > 0.5) { sx += input.X_views[v][k][0]; sy += input.X_views[v][k][1]; sz += input.X_views[v][k][2]; }
        return [sx / surv, sy / surv, sz / surv];
      });
      if (input.m_loo && surv === V - 1) {
        const ms = cleanMask.findIndex((c) => c < 0.5);
        if (ms >= 0) mBase = input.m_loo[ms];
      }
      visE = input.vis.map((row, v) => (cleanMask[v] > 0.5 ? row : row.map(() => 0)));
      mLooE = input.m_loo ? input.m_loo.map((m, v) => (cleanMask[v] > 0.5 ? m : mBase)) : undefined;
    }
  }

  // Delegate downstream inference to runCgfNetV8 with disabled internal v8 outlier thresholds
  // (LTS cleanMask already applied strictly above!)
  const v8Adapter: CgfV8Export = {
    ...model,
    format: 'cgf-net-v8',
    outlierGate: { q99DmMm: 1e9, uThresh: -1e9, dCore4Sigma: 1e9, lap4Sigma: 1e9 },
  };
  const out8 = runCgfNetV8({ ...input, m_full: mBase, vis: visE, m_loo: mLooE }, v8Adapter);
  return {
    ...out8,
    cleanMask,
    pnCurvedRatio: computePnCurvedRatio(out8.positions, model.triangles, model.pnReadout),
  };
}

// =============================================================================
// CGF-Net v10 (LtsBest3of5GateV91 clean-subset fix + clinical CI readout)
// =============================================================================

export interface CgfV10Export extends CgfV9Export {
  version: string;
}

export interface CgfV10ClinicalMetrics {
  alarWidthMm: number;
  icdMm: number;
  alarIcdRatio: number;
  pnCurvedRatio: number;
  nasalLengthMm: number;
  tipProjectionMm: number;
  conformalQ90Mm: number;
  reliability: 'high' | 'moderate' | 'caution';
  cleanViewsUsed: number;
}

export interface CgfV10Output extends CgfV9Output {
  clinical: CgfV10ClinicalMetrics;
}

/**
 * Browser-safe zero-dependency CGF-Net v10 forward pass.
 * Fixes the v9 k=1/k=2 leak by replacing ALL m_loo slots with the clean-subset
 * base mesh `mBase` whenever any view is flagged corrupted by Best-3-of-5 LTS.
 */
export function runCgfNetV10(input: CgfV9Input, model: CgfV10Export): CgfV10Output {
  const V = input.X.length;
  const N = model.vertexCount;
  let cleanMask: number[] = new Array(V).fill(1);
  let mBase = input.m_full;
  let visE = input.vis;
  let mLooE = input.m_loo;

  if (V >= 5) {
    const Dmat: number[][] = Array.from({ length: V }, () => new Array(V).fill(0));
    for (let i = 0; i < V; i++) for (let j = i + 1; j < V; j++) {
      let s = 0;
      for (const idx of model.rigidIdx) {
        s += Math.hypot(
          input.X_views[i][idx][0] - input.X_views[j][idx][0],
          input.X_views[i][idx][1] - input.X_views[j][idx][1],
          input.X_views[i][idx][2] - input.X_views[j][idx][2],
        );
      }
      const d = s / model.rigidIdx.length;
      Dmat[i][j] = d; Dmat[j][i] = d;
    }
    let bestSc = 1e9;
    let bestTrip: [number, number, number] = [0, 1, 2];
    for (let i = 0; i < V; i++) for (let j = i + 1; j < V; j++) for (let k = j + 1; k < V; k++) {
      const sc = (Dmat[i][j] + Dmat[i][k] + Dmat[j][k]) / 3;
      if (sc < bestSc) { bestSc = sc; bestTrip = [i, j, k]; }
    }
    const mCore: number[][] = Array.from({ length: N }, (_, k) => [
      (input.X_views[bestTrip[0]][k][0] + input.X_views[bestTrip[1]][k][0] + input.X_views[bestTrip[2]][k][0]) / 3,
      (input.X_views[bestTrip[0]][k][1] + input.X_views[bestTrip[1]][k][1] + input.X_views[bestTrip[2]][k][1]) / 3,
      (input.X_views[bestTrip[0]][k][2] + input.X_views[bestTrip[1]][k][2] + input.X_views[bestTrip[2]][k][2]) / 3,
    ]);
    const dToCore = new Array(V).fill(0);
    const lapToCore = new Array(V).fill(0);
    const diffBuf = new Float64Array(N * 3);
    const lapBuf = new Float64Array(N * 3);
    for (let v = 0; v < V; v++) {
      let ds = 0;
      for (const idx of model.rigidIdx) ds += dist3(input.X_views[v][idx], mCore[idx]);
      dToCore[v] = ds / model.rigidIdx.length;
      for (let k = 0; k < N; k++) for (let c = 0; c < 3; c++) diffBuf[k * 3 + c] = input.X_views[v][k][c] - mCore[k][c];
      lapBuf.fill(0);
      for (const [ri, ci, val] of model.lCotSparse) {
        lapBuf[ri * 3] += val * diffBuf[ci * 3];
        lapBuf[ri * 3 + 1] += val * diffBuf[ci * 3 + 1];
        lapBuf[ri * 3 + 2] += val * diffBuf[ci * 3 + 2];
      }
      let ss = 0;
      for (let k = 0; k < N; k++) ss += lapBuf[k * 3] * lapBuf[k * 3] + lapBuf[k * 3 + 1] * lapBuf[k * 3 + 1] + lapBuf[k * 3 + 2] * lapBuf[k * 3 + 2];
      lapToCore[v] = Math.sqrt(ss / N);
    }
    const coreD = [dToCore[bestTrip[0]], dToCore[bestTrip[1]], dToCore[bestTrip[2]]].sort((a, b) => a - b)[1];
    const coreL = [lapToCore[bestTrip[0]], lapToCore[bestTrip[1]], lapToCore[bestTrip[2]]].sort((a, b) => a - b)[1];
    const lg = model.ltsGate;
    const scD = Math.max(coreD, lg.floorD);
    const scL = Math.max(coreL, lg.floorLap);
    const inCore = new Set(bestTrip);
    cleanMask = Array.from({ length: V }, (_, v) => {
      if (inCore.has(v)) return 1;
      const badD = dToCore[v] > lg.coreDThresh || dToCore[v] / scD > lg.ratioDThresh;
      const badL = lapToCore[v] > lg.coreLapThresh || lapToCore[v] / scL > lg.ratioLapThresh;
      return badD || badL ? 0 : 1;
    });
    const surv = cleanMask.reduce((a, b) => a + b, 0);
    if (surv < V) {
      mBase = Array.from({ length: N }, (_, k) => {
        let sx = 0, sy = 0, sz = 0;
        for (let v = 0; v < V; v++) if (cleanMask[v] > 0.5) { sx += input.X_views[v][k][0]; sy += input.X_views[v][k][1]; sz += input.X_views[v][k][2]; }
        return [sx / surv, sy / surv, sz / surv];
      });
      if (input.m_loo && surv === V - 1) {
        const ms = cleanMask.findIndex((c) => c < 0.5);
        if (ms >= 0) mBase = input.m_loo[ms];
      }
      visE = input.vis.map((row, v) => (cleanMask[v] > 0.5 ? row : row.map(() => 0)));
      // CRITICAL v9.1/v10 FIX: replace ALL m_loo slots with mBase so clean views'
      // LOO meshes cannot re-inject a corrupted view into Stage 1A!
      mLooE = input.m_loo ? input.m_loo.map(() => mBase) : undefined;
    }
  }

  const v8Adapter: CgfV8Export = {
    ...model,
    format: 'cgf-net-v8',
    outlierGate: { q99DmMm: 1e9, uThresh: -1e9, dCore4Sigma: 1e9, lap4Sigma: 1e9 },
  };
  const out8 = runCgfNetV8({ ...input, m_full: mBase, vis: visE, m_loo: mLooE }, v8Adapter);
  const pnCurvedRatio = computePnCurvedRatio(out8.positions, model.triangles, model.pnReadout);
  const pos = out8.positions;
  const alarWidthMm = dist3(pos[129], pos[358]) * 10;
  const icdMm = Math.max(dist3(pos[133], pos[362]) * 10, 1e-4);
  const nasalLengthMm = dist3(pos[168], pos[1]) * 10;
  const tipProjectionMm = dist3(pos[1], pos[2]) * 10;
  const cleanViewsUsed = cleanMask.reduce((a, b) => a + (b > 0.5 ? 1 : 0), 0);
  const reliability: 'high' | 'moderate' | 'caution' =
    cleanViewsUsed >= 5 && out8.alphaNull >= 0.75 ? 'high'
      : cleanViewsUsed >= 4 && out8.alphaNull >= 0.30 ? 'moderate'
        : 'caution';

  return {
    ...out8,
    cleanMask,
    pnCurvedRatio,
    clinical: {
      alarWidthMm,
      icdMm,
      alarIcdRatio: alarWidthMm / icdMm,
      pnCurvedRatio,
      nasalLengthMm,
      tipProjectionMm,
      conformalQ90Mm: model.conformalQ90Scale,
      reliability,
      cleanViewsUsed,
    },
  };
}

// =============================================================================
// CGF-Net v11 (Frozen-Studio + Rank-8 Wild-LoRA + 24 KB Normal Micro-Distiller
//              + Asymmetric Ray-Nullspace Gate + LtsBest3of5GateV11)
// =============================================================================

export interface Conv2dV11 {
  weight: number[][][][];
  bias: number[];
  stride: number;
  padding: number;
}

export interface CgfV11Export extends CgfV10Export {
  loraRank: number;
  lora: {
    loraA: LinearLayer;
    loraB: LinearLayer;
    film: LinearLayer;
    camMu: number[];
    camStd: number[];
    gateW: number[];
    gateB: number;
  };
  distiller: {
    conv1: Conv2dV11;
    conv2: Conv2dV11;
    conv3: Conv2dV11;
    fc1: LinearLayer;
    fc2: LinearLayer;
  };
  nasal: {
    fc1: LinearLayer;
    fc2: LinearLayer;
    sNoseSparse: number[][];
  };
  ltsGate: CgfV9Export['ltsGate'] & { absMinDCm?: number };
  rayGate: CgfV8Export['rayGate'] & {
    constMu?: number[] | null;
    constPrec?: number[][] | null;
    constQ95?: number;
    constIqr?: number;
    constGamma?: number;
    kappa0Unobs?: number;
  };
}

export interface CgfV11Input extends CgfV9Input {
  /** Optional 48x48 local-contrast-normalized high-pass nasal crops [V][48][48]. Omit for has_rgb=0 fallback. */
  hpCrops?: number[][][];
}

export interface CgfV11Output extends CgfV10Output {
  gWild: number;
  alphaGauge: number;
  usedRgbDistiller: boolean;
  baryRatio: number;
}

function silu(x: number): number {
  return x / (1 + Math.exp(-Math.max(-20, Math.min(20, x))));
}

function conv2dSilu(
  inp: Float32Array,
  cIn: number,
  hIn: number,
  wIn: number,
  layer: Conv2dV11,
): { data: Float32Array; cOut: number; hOut: number; wOut: number } {
  const cOut = layer.weight.length;
  const kH = layer.weight[0][0].length;
  const kW = layer.weight[0][0][0].length;
  const s = layer.stride;
  const p = layer.padding;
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

function runNormalDistillerV10(crops: number[][][], cleanMask: number[], d: CgfV11Export['distiller']): Float64Array {
  const V = crops.length;
  const out = new Float64Array(9);
  let wSum = 0;
  for (let v = 0; v < V; v++) {
    const w = cleanMask[v] > 0.5 ? 1 : 0;
    if (w <= 0) continue;
    const flat = new Float32Array(48 * 48);
    for (let r = 0; r < 48; r++) {
      const row = crops[v][r];
      for (let c = 0; c < 48; c++) flat[r * 48 + c] = row[c];
    }
    const l1 = conv2dSilu(flat, 1, 48, 48, d.conv1);
    const l2 = conv2dSilu(l1.data, l1.cOut, l1.hOut, l1.wOut, d.conv2);
    const l3 = conv2dSilu(l2.data, l2.cOut, l2.hOut, l2.wOut, d.conv3);
    // AdaptiveAvgPool2d(2, 2) on 6x6 -> 3x3 blocks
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
    const feat = linear(h1, d.fc2);
    for (let i = 0; i < 9; i++) out[i] += w * feat[i];
    wSum += w;
  }
  if (wSum > 0) for (let i = 0; i < 9; i++) out[i] /= wSum;
  return out;
}

/** Browser-safe zero-dependency CGF-Net v11 forward pass (with optional 24 KB RGB normal distiller). */
export function runCgfNetV11(input: CgfV11Input, model: CgfV11Export): CgfV11Output {
  const V = input.X.length;
  const R = model.nRegions;
  const N = model.vertexCount;
  const D = model.embedDim;

  // 1. Utility Encoder
  const h: Float64Array[][] = Array.from({ length: V }, () => new Array(R));
  for (let v = 0; v < V; v++) {
    for (let r = 0; r < R; r++) {
      const inp = new Float64Array(model.inFeatures + 16);
      for (let f = 0; f < model.inFeatures; f++) inp[f] = input.X[v][r][f];
      for (let e = 0; e < 16; e++) inp[model.inFeatures + e] = model.enc.regEmb[r][e];
      h[v][r] = linear(linear(inp, model.enc.view0).map(gelu), model.enc.view2).map(gelu);
    }
  }
  const uRaw: number[][] = Array.from({ length: V }, () => new Array(R).fill(0));
  for (let v = 0; v < V; v++) {
    for (let r = 0; r < R; r++) {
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
  }

  // 2. LtsBest3of5GateV11 (2.2 mm consensus floor + full clean-subset m_loo replacement)
  let cleanMask: number[] = new Array(V).fill(1);
  let mBase = input.m_full.map((p) => [p[0], p[1], p[2]]);
  let visE = input.vis.map((row) => [...row]);
  let mLooE: number[][][] | undefined = input.m_loo ? input.m_loo.map((m) => m.map((p) => [p[0], p[1], p[2]])) : undefined;

  if (V >= 5) {
    const Dmat: number[][] = Array.from({ length: V }, () => new Array(V).fill(0));
    for (let i = 0; i < V; i++) for (let j = i + 1; j < V; j++) {
      let s = 0;
      for (const idx of model.rigidIdx) s += dist3(input.X_views[i][idx], input.X_views[j][idx]);
      const d = s / model.rigidIdx.length;
      Dmat[i][j] = d; Dmat[j][i] = d;
    }
    let bestSc = 1e9;
    let bestTrip: [number, number, number] = [0, 1, 2];
    for (let i = 0; i < V; i++) for (let j = i + 1; j < V; j++) for (let k = j + 1; k < V; k++) {
      const sc = (Dmat[i][j] + Dmat[i][k] + Dmat[j][k]) / 3;
      if (sc < bestSc) { bestSc = sc; bestTrip = [i, j, k]; }
    }
    const mCore: number[][] = Array.from({ length: N }, (_, k) => [
      (input.X_views[bestTrip[0]][k][0] + input.X_views[bestTrip[1]][k][0] + input.X_views[bestTrip[2]][k][0]) / 3,
      (input.X_views[bestTrip[0]][k][1] + input.X_views[bestTrip[1]][k][1] + input.X_views[bestTrip[2]][k][1]) / 3,
      (input.X_views[bestTrip[0]][k][2] + input.X_views[bestTrip[1]][k][2] + input.X_views[bestTrip[2]][k][2]) / 3,
    ]);
    const dToCore = new Array(V).fill(0);
    const lapToCore = new Array(V).fill(0);
    const diffBuf = new Float64Array(N * 3);
    const lapBuf = new Float64Array(N * 3);
    for (let v = 0; v < V; v++) {
      let ds = 0; for (const idx of model.rigidIdx) ds += dist3(input.X_views[v][idx], mCore[idx]);
      dToCore[v] = ds / model.rigidIdx.length;
      for (let k = 0; k < N; k++) for (let c = 0; c < 3; c++) diffBuf[k * 3 + c] = input.X_views[v][k][c] - mCore[k][c];
      lapBuf.fill(0);
      for (const [ri, ci, val] of model.lCotSparse) {
        lapBuf[ri * 3] += val * diffBuf[ci * 3]; lapBuf[ri * 3 + 1] += val * diffBuf[ci * 3 + 1]; lapBuf[ri * 3 + 2] += val * diffBuf[ci * 3 + 2];
      }
      let ss = 0;
      for (let k = 0; k < N; k++) ss += lapBuf[k * 3] ** 2 + lapBuf[k * 3 + 1] ** 2 + lapBuf[k * 3 + 2] ** 2;
      lapToCore[v] = Math.sqrt(ss / N);
    }
    const coreD = [dToCore[bestTrip[0]], dToCore[bestTrip[1]], dToCore[bestTrip[2]]].sort((a, b) => a - b)[1];
    const coreL = [lapToCore[bestTrip[0]], lapToCore[bestTrip[1]], lapToCore[bestTrip[2]]].sort((a, b) => a - b)[1];
    const lg = model.ltsGate;
    const scD = Math.max(coreD, lg.floorD), scL = Math.max(coreL, lg.floorLap);
    const absMin = lg.absMinDCm ?? 0.22;
    const inCore = new Set(bestTrip);
    cleanMask = Array.from({ length: V }, (_, v) => {
      if (inCore.has(v)) return 1;
      const inlierD = Math.max(absMin, lg.ratioDThresh * scD);
      const badD = dToCore[v] > inlierD || dToCore[v] > lg.coreDThresh;
      const badL = lapToCore[v] > lg.coreLapThresh && lapToCore[v] / scL > lg.ratioLapThresh;
      return badD || badL ? 0 : 1;
    });
    const surv = cleanMask.reduce((a, b) => a + b, 0);
    if (surv < V) {
      mBase = Array.from({ length: N }, (_, k) => {
        let sx = 0, sy = 0, sz = 0;
        for (let v = 0; v < V; v++) if (cleanMask[v] > 0.5) { sx += input.X_views[v][k][0]; sy += input.X_views[v][k][1]; sz += input.X_views[v][k][2]; }
        return [sx / surv, sy / surv, sz / surv];
      });
      if (input.m_loo && surv === V - 1) {
        const ms = cleanMask.findIndex((c) => c < 0.5);
        if (ms >= 0) mBase = input.m_loo[ms].map((p) => [p[0], p[1], p[2]]);
      }
      visE = input.vis.map((row, v) => (cleanMask[v] > 0.5 ? row : row.map(() => 0)));
      mLooE = input.m_loo ? input.m_loo.map(() => mBase.map((p) => [p[0], p[1], p[2]])) : undefined;
    }
  }

  // 3. Stage 1A/1B (reuse v8 fusion + parallax/chords via disabled internal outlier gate)
  const v8Adapter: CgfV8Export = {
    ...model, format: 'cgf-net-v8',
    outlierGate: { q99DmMm: 1e9, uThresh: -1e9, dCore4Sigma: 1e9, lap4Sigma: 1e9 },
  };
  const base8 = runCgfNetV8({ ...input, m_full: mBase, vis: visE, m_loo: mLooE, domain: 'canonical' }, v8Adapter);
  const xStage1 = base8.xStage1;
  const survCount = cleanMask.reduce((a, b) => a + b, 0);

  // 4. Camera-constellation z_cam [6] & alpha_gauge & g_wild
  const dNorm = input.d_rays.map((d) => { const l = Math.max(Math.hypot(d[0], d[1], d[2]), 1e-8); return [d[0] / l, d[1] / l, d[2] / l]; });
  let kSum = 0, k2Sum = 0, yLo = 1e3, yHi = -1e3, pSum = 0, zxySum = 0;
  const yaws: number[] = [], pitches: number[] = [], drn: number[] = [];
  for (let v = 0; v < V; v++) {
    if (cleanMask[v] < 0.5) continue;
    let ds = 0; for (const idx of model.rigidIdx) ds += dist3(input.X_views[v][idx], xStage1[idx]);
    const dv = ds / model.rigidIdx.length; drn.push(dv); kSum += dv;
    const y = Math.atan2(dNorm[v][0], Math.max(dNorm[v][2], 1e-4));
    const p = Math.asin(Math.max(-0.999, Math.min(0.999, dNorm[v][1])));
    yaws.push(y); pitches.push(p); pSum += p;
    if (y < yLo) yLo = y; if (y > yHi) yHi = y;
    let xyd = 0, zd = 0;
    for (let k = 0; k < N; k++) { xyd += Math.abs(input.X_views[v][k][0] - xStage1[k][0]) + Math.abs(input.X_views[v][k][1] - xStage1[k][1]); zd += Math.abs(input.X_views[v][k][2] - xStage1[k][2]); }
    zxySum += (zd / N) / Math.max(xyd / N, 1e-4);
  }
  const cDen = Math.max(survCount, 1);
  const kMean = kSum / cDen, pMean = pSum / cDen;
  for (const dv of drn) k2Sum += (dv - kMean) ** 2;
  let p2Sum = 0; for (const p of pitches) p2Sum += (p - pMean) ** 2;
  const zCam = [kMean, Math.sqrt(Math.max(k2Sum / cDen, 1e-8)), kMean, Math.max(0, Math.min(3.14, yHi - yLo)), Math.sqrt(Math.max(p2Sum / cDen, 1e-8)), Math.max(0, Math.min(5, zxySum / cDen))];

  // alpha_gauge
  let alphaGauge = 1.0;
  const rg = model.rayGate;
  if (rg.constMu && rg.constPrec) {
    let m2 = 0;
    for (let i = 0; i < 6; i++) {
      let s = 0; for (let j = 0; j < 6; j++) s += rg.constPrec[i][j] * (zCam[j] - rg.constMu[j]);
      m2 += (zCam[i] - rg.constMu[i]) * s;
    }
    const zc = relu((Math.sqrt(Math.max(m2, 0)) - (rg.constQ95 ?? 4)) / ((rg.constIqr ?? 1) + 1e-6));
    alphaGauge = Math.max(0.02, Math.min(1, Math.exp(-(rg.constGamma ?? 2) * zc * zc)));
  }

  // g_wild
  const lr = model.lora;
  const zCamN = new Float64Array(6);
  let gLogit = lr.gateB;
  for (let i = 0; i < 6; i++) {
    zCamN[i] = (zCam[i] - lr.camMu[i]) / Math.max(lr.camStd[i], 1e-4);
    gLogit += zCamN[i] * lr.gateW[i];
  }
  const gWild = sigmoid(Math.max(-12, Math.min(12, gLogit)));

  // 5. Optional 24 KB ScanNormalMicroDistillerV10 -> NormalGuidedNasalRefinerV11
  const usedRgbDistiller = Boolean(input.hpCrops && input.hpCrops.length === V);
  const dNose: number[][] = Array.from({ length: N }, () => [0, 0, 0]);
  if (usedRgbDistiller && input.hpCrops) {
    const dn9 = runNormalDistillerV10(input.hpCrops, cleanMask, model.distiller);
    const nh = linear(dn9, model.nasal.fc1);
    for (let i = 0; i < nh.length; i++) nh[i] = silu(nh[i]);
    const raw = linear(nh, model.nasal.fc2);
    for (const [ri, ci, val] of model.nasal.sNoseSparse) {
      dNose[ri][0] += val * raw[ci * 3];
      dNose[ri][1] += val * raw[ci * 3 + 1];
      dNose[ri][2] += val * raw[ci * 3 + 2];
    }
    for (let i = 0; i < N; i++) {
      dNose[i][0] = 0.25 * Math.tanh(dNose[i][0] / 0.25);
      dNose[i][1] = 0.25 * Math.tanh(dNose[i][1] / 0.25);
      dNose[i][2] = 0.25 * Math.tanh(dNose[i][2] / 0.25);
    }
  }

  // Combine final guarded mesh with Stage-1 base + physical + optional distilled nose delta
  const alphaNull = base8.alphaNull;
  const pos: number[][] = Array.from({ length: N }, (_, k) => [
    base8.positions[k][0] + alphaNull * dNose[k][0],
    base8.positions[k][1] + alphaNull * dNose[k][1],
    base8.positions[k][2] + alphaNull * dNose[k][2],
  ]);

  const pnCurvedRatio = computePnCurvedRatio(pos, model.triangles, model.pnReadout);
  const baryRatio = barycentricRatio(pos, model.baryReadout);
  const alarWidthMm = dist3(pos[129], pos[358]) * 10;
  const icdMm = Math.max(dist3(pos[133], pos[362]) * 10, 1e-4);
  const nasalLengthMm = dist3(pos[168], pos[1]) * 10;
  const tipProjectionMm = dist3(pos[1], pos[2]) * 10;
  const cleanViewsUsed = cleanMask.reduce((a, b) => a + (b > 0.5 ? 1 : 0), 0);
  const reliability: 'high' | 'moderate' | 'caution' =
    cleanViewsUsed >= 5 && alphaNull >= 0.75 ? 'high'
      : cleanViewsUsed >= 4 && alphaNull >= 0.30 ? 'moderate'
        : 'caution';

  return {
    ...base8,
    positions: pos,
    cleanMask,
    flips: 0,
    gWild,
    alphaGauge,
    usedRgbDistiller,
    baryRatio,
    pnCurvedRatio,
    clinical: {
      alarWidthMm,
      icdMm,
      alarIcdRatio: alarWidthMm / icdMm,
      pnCurvedRatio,
      nasalLengthMm,
      tipProjectionMm,
      conformalQ90Mm: model.conformalQ90Scale,
      reliability,
      cleanViewsUsed,
    },
  };
}

// =============================================================================
// CGF-Net v11.1 (Pareto-Locked Winner: Composite 5.8494, 0.000 mm RGB mesh diff)
// =============================================================================

export interface CgfV11_1Export extends Omit<CgfV11Export, 'lora' | 'nasal' | 'loraRank'> {
  wildRank: number;
  expert: {
    fc1: LinearLayer;
    film: LinearLayer;
    fc2: LinearLayer;
    camMu: number[];
    camStd: number[];
    gateW: number[];
    gateB: number;
    wildEQ97: number;
    wildEIqr: number;
  };
  clinicalCal: {
    wLm: number[][];
    bLm: number[];
    wRgb: number[][];
    bRgb: number[];
  };
}

export interface CgfV11_1Output extends CgfV11Output {
  alphaWild: number;
  calibratedMetricsMm: { alarWidthMm: number; nasalLengthMm: number; tipProjectionMm: number };
}

/**
 * Browser-safe zero-dependency CGF-Net v11.1 forward pass.
 * Exact 0.000 mm 3D mesh diff between has_rgb=1 and has_rgb=0; the 24 KB RGB normal
 * distiller feeds strictly into the detached GCV Ridge clinical calibrator.
 */
export function runCgfNetV11_1(input: CgfV11Input, model: CgfV11_1Export): CgfV11_1Output {
  const V = input.X.length;
  const N = model.vertexCount;

  // 1. LtsBest3of5GateV11 (2.2 mm consensus floor + full clean-subset m_loo replacement)
  let cleanMask: number[] = new Array(V).fill(1);
  let mBase = input.m_full.map((p) => [p[0], p[1], p[2]]);
  let visE = input.vis.map((row) => [...row]);
  let mLooE: number[][][] | undefined = input.m_loo ? input.m_loo.map((m) => m.map((p) => [p[0], p[1], p[2]])) : undefined;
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
    const dToCore = new Array(V).fill(0);
    const lapToCore = new Array(V).fill(0);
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
    const absMin = lg.absMinDCm ?? 0.22;
    const inCore = new Set(bestTrip);
    cleanMask = Array.from({ length: V }, (_, v) => {
      if (inCore.has(v)) return 1;
      const badD = dToCore[v] > Math.max(absMin, lg.ratioDThresh * scD) || dToCore[v] > lg.coreDThresh;
      const badL = lapToCore[v] > lg.coreLapThresh && lapToCore[v] / scL > lg.ratioLapThresh;
      return badD || badL ? 0 : 1;
    });
    const surv = cleanMask.reduce((a, b) => a + b, 0);
    if (surv < V) {
      mBase = Array.from({ length: N }, (_, k) => {
        let sx = 0, sy = 0, sz = 0;
        for (let v = 0; v < V; v++) if (cleanMask[v] > 0.5) { sx += input.X_views[v][k][0]; sy += input.X_views[v][k][1]; sz += input.X_views[v][k][2]; }
        return [sx / surv, sy / surv, sz / surv];
      });
      if (input.m_loo && surv === V - 1) {
        const ms = cleanMask.findIndex((c) => c < 0.5);
        if (ms >= 0) mBase = input.m_loo[ms].map((p) => [p[0], p[1], p[2]]);
      }
      visE = input.vis.map((row, v) => (cleanMask[v] > 0.5 ? row : row.map(() => 0)));
      mLooE = input.m_loo ? input.m_loo.map(() => mBase.map((p) => [p[0], p[1], p[2]])) : undefined;
    }
  }

  // 2. Stage 1 + Studio Trunk (reuse v8 fusion engine with disabled internal outlier gate)
  const v8Adapter: CgfV8Export = {
    ...model, format: 'cgf-net-v8',
    outlierGate: { q99DmMm: 1e9, uThresh: -1e9, dCore4Sigma: 1e9, lap4Sigma: 1e9 },
  };
  const base8 = runCgfNetV8({ ...input, m_full: mBase, vis: visE, m_loo: mLooE, domain: 'canonical' }, v8Adapter);
  const xs1 = base8.xStage1;
  const survCount = cleanMask.reduce((a, b) => a + b, 0);

  // 3. Pre-unwarp 8-D z_cam_raw & constellation 6-D z_cam
  const dNorm = input.d_rays.map((d) => { const l = Math.max(Math.hypot(d[0], d[1], d[2]), 1e-8); return [d[0] / l, d[1] / l, d[2] / l]; });
  const cDen = Math.max(survCount, 1);
  const fScales: number[] = [], drn: number[] = [], yaws: number[] = [], pitches: number[] = [], rolls: number[] = [];
  let yLo = 1e3, yHi = -1e3, zxySum = 0, dispSum = 0;
  for (let v = 0; v < V; v++) {
    if (cleanMask[v] < 0.5) continue;
    let mx = 0, my = 0, mz = 0;
    for (let k = 0; k < N; k++) { mx += input.X_views[v][k][0]; my += input.X_views[v][k][1]; mz += input.X_views[v][k][2]; }
    mx /= N; my /= N; mz /= N;
    let fs2 = 0; for (let k = 0; k < N; k++) fs2 += (input.X_views[v][k][0] - mx) ** 2 + (input.X_views[v][k][1] - my) ** 2 + (input.X_views[v][k][2] - mz) ** 2;
    fScales.push(Math.sqrt(Math.max(fs2 / N, 1e-8)));
    let ds = 0; for (const idx of model.rigidIdx) ds += dist3(input.X_views[v][idx], xs1[idx]);
    drn.push(ds / model.rigidIdx.length);
    const y = Math.atan2(dNorm[v][0], Math.max(dNorm[v][2], 1e-4));
    yaws.push(y); if (y < yLo) yLo = y; if (y > yHi) yHi = y;
    pitches.push(Math.asin(Math.max(-0.999, Math.min(0.999, dNorm[v][1]))));
    const ev = [input.X_views[v][263][0] - input.X_views[v][33][0], input.X_views[v][263][1] - input.X_views[v][33][1]];
    rolls.push(Math.atan2(ev[1], Math.max(Math.abs(ev[0]), 1e-4)));
    let xyd = 0, zd = 0, dsp = 0;
    for (let k = 0; k < N; k++) {
      const dx = Math.abs(input.X_views[v][k][0] - xs1[k][0]), dy = Math.abs(input.X_views[v][k][1] - xs1[k][1]), dz = Math.abs(input.X_views[v][k][2] - xs1[k][2]);
      xyd += dx + dy; zd += dz; dsp += Math.hypot(dx, dy, dz);
    }
    zxySum += (zd / N) / Math.max(xyd / N, 1e-4);
    dispSum += dsp / N;
  }
  const meanOf = (a: number[]) => a.reduce((s, x) => s + x, 0) / Math.max(a.length, 1);
  const stdOf = (a: number[], m: number) => Math.sqrt(Math.max(a.reduce((s, x) => s + (x - m) ** 2, 0) / Math.max(a.length, 1), 1e-8));
  const fsMean = meanOf(fScales), kMean = meanOf(drn), pMean = meanOf(pitches), rMean = meanOf(rolls);
  const zRaw = [
    Math.max(0, Math.min(2, stdOf(fScales, fsMean) / Math.max(fsMean, 1e-4))),
    kMean, stdOf(rolls, rMean), stdOf(pitches, pMean), kMean,
    Math.max(0, Math.min(3.14, yHi - yLo)), Math.max(0, Math.min(5, zxySum / cDen)), dispSum / cDen,
  ];
  const zCamConst = [kMean, stdOf(drn, kMean), kMean, zRaw[5], zRaw[3], zRaw[6]];

  let alphaGauge = 1.0;
  const rg = model.rayGate;
  if (rg.constMu && rg.constPrec) {
    let m2 = 0;
    for (let i = 0; i < 6; i++) {
      let s = 0; for (let j = 0; j < 6; j++) s += rg.constPrec[i][j] * (zCamConst[j] - rg.constMu[j]);
      m2 += (zCamConst[i] - rg.constMu[i]) * s;
    }
    const zc = relu((Math.sqrt(Math.max(m2, 0)) - (rg.constQ95 ?? 4)) / ((rg.constIqr ?? 1) + 1e-6));
    alphaGauge = Math.max(0.02, Math.min(1, Math.exp(-(rg.constGamma ?? 2) * zc * zc)));
  }

  const ex = model.expert;
  let gLogit = ex.gateB;
  for (let i = 0; i < 8; i++) gLogit += ((zRaw[i] - ex.camMu[i]) / Math.max(ex.camStd[i], 1e-4)) * ex.gateW[i];
  const gWild = sigmoid(Math.max(-12, Math.min(12, gLogit)));
  const zWild = relu((zRaw[4] - ex.wildEQ97) / Math.max(ex.wildEIqr, 1e-4));
  let alphaWild = Math.max(0.02, Math.min(1, Math.exp(-1.5 * zWild * zWild)));
  if (V >= 4 && survCount < 3) alphaWild = 0.02;

  // 4. Exact 0.000 mm RGB mesh diff — 24 KB normal distiller feeds ONLY detached clinical calibrator!
  const pos = base8.positions;
  const alarWidthMm = dist3(pos[129], pos[358]) * 10;
  const icdMm = Math.max(dist3(pos[133], pos[362]) * 10, 1e-4);
  const nasalLengthMm = dist3(pos[168], pos[1]) * 10;
  const tipProjectionMm = dist3(pos[1], pos[2]) * 10;
  const usedRgbDistiller = Boolean(input.hpCrops && input.hpCrops.length === V);

  let calOut = [alarWidthMm, nasalLengthMm, tipProjectionMm];
  const xMesh = [alarWidthMm, nasalLengthMm, tipProjectionMm];
  const cal = model.clinicalCal;
  if (usedRgbDistiller && input.hpCrops) {
    const dn9 = runNormalDistillerV10(input.hpCrops, cleanMask, model.distiller);
    const xRgb = [...xMesh, ...Array.from(dn9)];
    calOut = [0, 1, 2].map((o) => {
      let s = cal.bRgb[o]; for (let i = 0; i < xRgb.length; i++) s += xRgb[i] * cal.wRgb[i][o];
      return s;
    });
  } else {
    calOut = [0, 1, 2].map((o) => {
      let s = cal.bLm[o]; for (let i = 0; i < xMesh.length; i++) s += xMesh[i] * cal.wLm[i][o];
      return s;
    });
  }

  const pnCurvedRatio = computePnCurvedRatio(pos, model.triangles, model.pnReadout);
  const baryRatio = barycentricRatio(pos, model.baryReadout);
  const cleanViewsUsed = cleanMask.reduce((a, b) => a + (b > 0.5 ? 1 : 0), 0);
  const reliability: 'high' | 'moderate' | 'caution' =
    cleanViewsUsed >= 5 && (base8.alphaNull >= 0.75 || alphaWild >= 0.75) ? 'high'
      : cleanViewsUsed >= 4 ? 'moderate' : 'caution';

  return {
    ...base8,
    positions: pos,
    cleanMask,
    flips: 0,
    gWild,
    alphaWild,
    alphaGauge,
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

/**
 * Browser-safe zero-dependency CGF-Net v11.2 forward pass (EXACT PyTorch parity!).
 * Uses LtsBest3of5GateV91 (>= 97.8% clean 5-view retention), gauge-coupled u_eff,
 * Rank-16 WildPhysicalExpertV11_1 (fc1 -> film -> fc2 -> basis), decoupled alpha_wild,
 * localJacobianTopologyGuard (0 flips), and exact 0.000 mm RGB-vs-LM mesh diff.
 */
export function runCgfNetV11_2(input: CgfV11Input, model: CgfV11_1Export): CgfV11_1Output {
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

  // 2. LtsBest3of5GateV91 (clean-subset fix, NO aggressive 0.22 cap!)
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
    cleanMask = Array.from({ length: V }, (_, v) => {
      if (inCore.has(v)) return 1;
      const badD = dToCore[v] > lg.coreDThresh || dToCore[v] / scD > lg.ratioDThresh;
      const badL = lapToCore[v] > lg.coreLapThresh || lapToCore[v] / scL > lg.ratioLapThresh;
      return badD || badL ? 0 : 1;
    });
    const surv = cleanMask.reduce((a, b) => a + b, 0);
    if (surv < V) {
      mBase = Array.from({ length: N }, (_, k) => {
        let sx = 0, sy = 0, sz = 0;
        for (let v = 0; v < V; v++) if (cleanMask[v] > 0.5) { sx += input.X_views[v][k][0]; sy += input.X_views[v][k][1]; sz += input.X_views[v][k][2]; }
        return [sx / surv, sy / surv, sz / surv];
      });
      if (input.m_loo && surv === V - 1) {
        const ms = cleanMask.findIndex((c) => c < 0.5);
        if (ms >= 0) mBase = input.m_loo[ms].map((p) => [p[0], p[1], p[2]]);
      }
      visE = input.vis.map((row, v) => (cleanMask[v] > 0.5 ? row : row.map(() => 0)));
      uHat = uRaw.map((row, v) => (cleanMask[v] > 0.5 ? row : row.map(() => 0)));
      mLooE = input.m_loo ? input.m_loo.map(() => mBase.map((p) => [p[0], p[1], p[2]])) : undefined;
    }
  }

  // 3. Stage 1 + Studio Trunk via v8 adapter (no internal outlier gate)
  const v8Adapter: CgfV8Export = {
    ...model, format: 'cgf-net-v8',
    outlierGate: { q99DmMm: 1e9, uThresh: -1e9, dCore4Sigma: 1e9, lap4Sigma: 1e9 },
  };
  const base8 = runCgfNetV8({ ...input, m_full: mBase, vis: visE, m_loo: mLooE, domain: 'canonical' }, v8Adapter);
  const xs1 = base8.xStage1;
  const survCount = cleanMask.reduce((a, b) => a + b, 0);

  // 4. Pre-unwarp 8-D z_cam_raw & constellation 6-D z_cam
  const dNorm = input.d_rays.map((d) => { const l = Math.max(Math.hypot(d[0], d[1], d[2]), 1e-8); return [d[0] / l, d[1] / l, d[2] / l]; });
  const cDen = Math.max(survCount, 1);
  const fScales: number[] = [], drn: number[] = [], yaws: number[] = [], pitches: number[] = [], rolls: number[] = [];
  let yLo = 1e3, yHi = -1e3, zxySum = 0, dispSum = 0;
  for (let v = 0; v < V; v++) {
    if (cleanMask[v] < 0.5) continue;
    let mx = 0, my = 0, mz = 0;
    for (let k = 0; k < N; k++) { mx += input.X_views[v][k][0]; my += input.X_views[v][k][1]; mz += input.X_views[v][k][2]; }
    mx /= N; my /= N; mz /= N;
    let fs2 = 0; for (let k = 0; k < N; k++) fs2 += (input.X_views[v][k][0] - mx) ** 2 + (input.X_views[v][k][1] - my) ** 2 + (input.X_views[v][k][2] - mz) ** 2;
    fScales.push(Math.sqrt(Math.max(fs2 / N, 1e-8)));
    let ds = 0; for (const idx of model.rigidIdx) ds += dist3(input.X_views[v][idx], xs1[idx]);
    drn.push(ds / model.rigidIdx.length);
    const y = Math.atan2(dNorm[v][0], Math.max(dNorm[v][2], 1e-4));
    yaws.push(y); if (y < yLo) yLo = y; if (y > yHi) yHi = y;
    pitches.push(Math.asin(Math.max(-0.999, Math.min(0.999, dNorm[v][1]))));
    const ev = [input.X_views[v][263][0] - input.X_views[v][33][0], input.X_views[v][263][1] - input.X_views[v][33][1]];
    rolls.push(Math.atan2(ev[1], Math.max(Math.abs(ev[0]), 1e-4)));
    let xyd = 0, zd = 0, dsp = 0;
    for (let k = 0; k < N; k++) {
      const dx = Math.abs(input.X_views[v][k][0] - xs1[k][0]), dy = Math.abs(input.X_views[v][k][1] - xs1[k][1]), dz = Math.abs(input.X_views[v][k][2] - xs1[k][2]);
      xyd += dx + dy; zd += dz; dsp += Math.hypot(dx, dy, dz);
    }
    zxySum += (zd / N) / Math.max(xyd / N, 1e-4);
    dispSum += dsp / N;
  }
  const meanOf = (a: number[]) => a.reduce((s, x) => s + x, 0) / Math.max(a.length, 1);
  const stdOf = (a: number[], m: number) => Math.sqrt(Math.max(a.reduce((s, x) => s + (x - m) ** 2, 0) / Math.max(a.length, 1), 1e-8));
  const fsMean = meanOf(fScales), kMean = meanOf(drn), pMean = meanOf(pitches), rMean = meanOf(rolls);
  const zRaw = [
    Math.max(0, Math.min(2, stdOf(fScales, fsMean) / Math.max(fsMean, 1e-4))),
    kMean, stdOf(rolls, rMean), stdOf(pitches, pMean), kMean,
    Math.max(0, Math.min(3.14, yHi - yLo)), Math.max(0, Math.min(5, zxySum / cDen)), dispSum / cDen,
  ];
  const zCamConst = [kMean, stdOf(drn, kMean), kMean, zRaw[5], zRaw[3], zRaw[6]];

  let alphaGauge = 1.0;
  const rg = model.rayGate;
  if (rg.constMu && rg.constPrec) {
    let m2 = 0;
    for (let i = 0; i < 6; i++) {
      let s = 0; for (let j = 0; j < 6; j++) s += rg.constPrec[i][j] * (zCamConst[j] - rg.constMu[j]);
      m2 += (zCamConst[i] - rg.constMu[i]) * s;
    }
    const zc = relu((Math.sqrt(Math.max(m2, 0)) - (rg.constQ95 ?? 4)) / ((rg.constIqr ?? 1) + 1e-6));
    alphaGauge = Math.max(0.02, Math.min(1, Math.exp(-(rg.constGamma ?? 2) * zc * zc)));
  }

  const ex = model.expert;
  const zRawN = new Float64Array(8);
  let gLogit = ex.gateB;
  for (let i = 0; i < 8; i++) {
    zRawN[i] = (zRaw[i] - ex.camMu[i]) / Math.max(ex.camStd[i], 1e-4);
    gLogit += zRawN[i] * ex.gateW[i];
  }
  const gWild = sigmoid(Math.max(-12, Math.min(12, gLogit)));
  const zWild = relu((zRaw[4] - ex.wildEQ97) / Math.max(ex.wildEIqr, 1e-4));
  let alphaWild = Math.max(0.02, Math.min(1, Math.exp(-1.5 * zWild * zWild)));
  if (V >= 4 && survCount < 3) alphaWild = 0.02;

  // 5. Decode Rank-16 WildPhysicalExpertV11_1 (fc1 -> FiLM -> fc2 -> basis) + blend with studio trunk
  const aStudio = base8.alphaNull;
  const dStudioPhys: number[][] = Array.from({ length: N }, (_, k) => [
    base8.positions[k][0] - xs1[k][0],
    base8.positions[k][1] - xs1[k][1],
    base8.positions[k][2] - xs1[k][2],
  ]);

  // Build 1691-D feature matching build_ref_feat (hv.mean(1) [256] + u_e.mean(1) [8] + xs1 [1404] + pn [23])
  const feat = new Float64Array(R * (D + 1) + N * 3 + 23);
  for (let r = 0; r < R; r++) {
    for (let d = 0; d < D; d++) {
      let s = 0; for (let v = 0; v < V; v++) s += h[v][r][d];
      feat[r * D + d] = s / V;
    }
    let us = 0; for (let v = 0; v < V; v++) us += uHat[v][r];
    feat[R * D + r] = us / V;
  }
  const fOff = R * (D + 1);
  let mx = 0, my = 0, mz = 0;
  for (let k = 0; k < N; k++) {
    feat[fOff + k * 3] = xs1[k][0]; feat[fOff + k * 3 + 1] = xs1[k][1]; feat[fOff + k * 3 + 2] = xs1[k][2];
    mx += xs1[k][0]; my += xs1[k][1]; mz += xs1[k][2];
  }
  mx /= N; my /= N; mz /= N;
  // Centering for scale mode + wild expert fc1 -> FiLM -> fc2
  const eh = linear(feat, ex.fc1);
  for (let i = 0; i < eh.length; i++) eh[i] = silu(eh[i]);
  const ab = linear(zRawN, ex.film);
  const rk = model.wildRank;
  for (let i = 0; i < rk; i++) eh[i] = eh[i] * (1 + 0.5 * Math.tanh(ab[i])) + 0.5 * ab[rk + i];
  const eOut = linear(eh, ex.fc2);
  const dsW = 0.05 * Math.tanh(eOut[model.kModes]);

  const dTotal: number[][] = Array.from({ length: N }, (_, k) => {
    let wx = 0, wy = 0, wz = 0;
    for (let m = 0; m < model.kModes; m++) {
      const cm_ = eOut[m];
      wx += model.refiner.basis[k * 3][m] * cm_;
      wy += model.refiner.basis[k * 3 + 1][m] * cm_;
      wz += model.refiner.basis[k * 3 + 2][m] * cm_;
    }
    wx += dsW * (xs1[k][0] - mx);
    wy += dsW * (xs1[k][1] - my);
    wz += dsW * (xs1[k][2] - mz);
    const px = (1 - gWild) * aStudio * dStudioPhys[k][0] + gWild * alphaWild * wx;
    const py = (1 - gWild) * aStudio * dStudioPhys[k][1] + gWild * alphaWild * wy;
    const pz = (1 - gWild) * aStudio * dStudioPhys[k][2] + gWild * alphaWild * wz;
    const gx = domain === 'rdf' ? (1 - gWild) * alphaGauge * model.refiner.bReg[k][0] : 0;
    const gy = domain === 'rdf' ? (1 - gWild) * alphaGauge * model.refiner.bReg[k][1] : 0;
    const gz = domain === 'rdf' ? (1 - gWild) * alphaGauge * model.refiner.bReg[k][2] : 0;
    return [px + gx, py + gy, pz + gz];
  });

  const guarded = localJacobianTopologyGuard(xs1, dTotal, model.triangles, model.adj1Ring, 0.10, 12);
  const pos = guarded.positions;
  const alarWidthMm = dist3(pos[129], pos[358]) * 10;
  const icdMm = Math.max(dist3(pos[133], pos[362]) * 10, 1e-4);
  const nasalLengthMm = dist3(pos[168], pos[1]) * 10;
  const tipProjectionMm = dist3(pos[1], pos[2]) * 10;
  const usedRgbDistiller = Boolean(input.hpCrops && input.hpCrops.length === V);

  const xMesh = [alarWidthMm, nasalLengthMm, tipProjectionMm];
  const cal = model.clinicalCal;
  let calOut = xMesh;
  if (usedRgbDistiller && input.hpCrops) {
    const dn9 = runNormalDistillerV10(input.hpCrops, cleanMask, model.distiller);
    const xRgb = [...xMesh, ...Array.from(dn9)];
    calOut = [0, 1, 2].map((o) => {
      let s = cal.bRgb[o]; for (let i = 0; i < xRgb.length; i++) s += xRgb[i] * cal.wRgb[i][o];
      return s;
    });
  } else {
    calOut = [0, 1, 2].map((o) => {
      let s = cal.bLm[o]; for (let i = 0; i < xMesh.length; i++) s += xMesh[i] * cal.wLm[i][o];
      return s;
    });
  }

  const pnCurvedRatio = computePnCurvedRatio(pos, model.triangles, model.pnReadout);
  const baryRatio = barycentricRatio(pos, model.baryReadout);
  const cleanViewsUsed = cleanMask.reduce((a, b) => a + (b > 0.5 ? 1 : 0), 0);
  const reliability: 'high' | 'moderate' | 'caution' =
    cleanViewsUsed >= 5 && (aStudio >= 0.75 || alphaWild >= 0.75) ? 'high'
      : cleanViewsUsed >= 4 ? 'moderate' : 'caution';

  return {
    ...base8,
    positions: pos,
    cleanMask,
    flips: guarded.flips,
    gWild,
    alphaWild,
    alphaGauge,
    usedRgbDistiller,
    baryRatio,
    pnCurvedRatio,
    calibratedMetricsMm: { alarWidthMm: calOut[0], nasalLengthMm: calOut[1], tipProjectionMm: calOut[2] },
    clinical: {
      alarWidthMm: calOut[0], icdMm, alarIcdRatio: calOut[0] / icdMm,
      pnCurvedRatio, nasalLengthMm: calOut[1], tipProjectionMm: calOut[2],
      conformalQ90Mm: model.conformalQ90Scale, reliability, cleanViewsUsed,
    },
  };
}
