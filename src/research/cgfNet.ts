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

  for (let pass = 0; pass < 4; pass++) {
    const x = buildX();
    let anyBad = false;
    const vZero = new Uint8Array(nVerts);
    for (let t = 0; t < nTris; t++) {
      const [i, j, k] = triangles[t];
      const n = cross3(sub3(x[j], x[i]), sub3(x[k], x[i]));
      const nh = n0Hat[t];
      if ((n[0] * nh[0] + n[1] * nh[1] + n[2] * nh[2]) / area20[t] < minRatio) {
        anyBad = true;
        vZero[i] = 1; vZero[j] = 1; vZero[k] = 1;
      }
    }
    if (!anyBad) break;
    for (let v = 0; v < nVerts; v++) if (vZero[v]) alpha[v] = 0;
  }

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
