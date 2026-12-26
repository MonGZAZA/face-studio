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
  const nVerts = xBase.length;
  const nTris = triangles.length;
  const n0Hat: [number, number, number][] = new Array(nTris);
  const area20 = new Float64Array(nTris);
  for (let t = 0; t < nTris; t++) {
    const [i, j, k] = triangles[t];
    const n = cross3(sub3(xBase[j], xBase[i]), sub3(xBase[k], xBase[i]));
    const a2 = Math.max(Math.hypot(n[0], n[1], n[2]), 1e-8);
    area20[t] = a2;
    n0Hat[t] = [n[0] / a2, n[1] / a2, n[2] / a2];
  }
  const ringLists: number[][] = adj1Ring.map((row) => {
    const list: number[] = [];
    for (let j = 0; j < row.length; j++) if (row[j] > 0) list.push(j);
    return list;
  });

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
