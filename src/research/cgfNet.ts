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
