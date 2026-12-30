/**
 * Production CGF-Net integration bridge for Face Studio.
 *
 * Lazy-loads compact Float16 binary weights (`public/models/cgf-net-v11.2.{meta.json,bin}`),
 * runs the lean zero-dependency `cgfNetProd.ts` runtime (Best-3-of-5 LTS + anisotropic
 * ray-space fusion + conformal OOD gate + Rank-16 wild expert) in `canonical` mode,
 * enforces exact 0 triangle flips, and falls back silently to baseline `fuseShape` (`B0`)
 * when disabled, missing weights, or < 5 views.
 */
import { publicUrl } from '../basePath';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import type { FaceModel } from '../core/types';
import { MESH_VERTEX_COUNT } from '../core/types';
import type { RGBAImage } from '../core/image';
import {
  parseCgfV12_1Sh9Head,
  type CgfV12_1BinaryMeta,
  type CgfV12_1Sh9Head,
} from '../research/cgfNet';
import {
  countTriangleFlips,
  dualReferenceJacobianGuard,
  parseCgfBinaryModel,
  runCgfNetProd,
  type CgfBinaryMetaDoc,
  type CgfProdExport,
  type CgfProdInput,
} from '../research/cgfNetProd';
import { applySim, hornSimilarity } from './align';
import { fuseShape, type FusionResult, type ViewObservation } from './fusion';
import { vertexNormals } from './mesh';

export type EngineMode = 'cgf-net-v10' | 'baseline';

const ENGINE_STORAGE_KEY = 'chom.engine';
const MODEL_META_PATH = 'models/cgf-net-v11.2.meta.json';
const MODEL_BIN_PATH = 'models/cgf-net-v11.2.bin';
const MODEL_V12_1_META_PATH = 'models/cgf-net-v12.1.meta.json';
const MODEL_V12_1_BIN_PATH = 'models/cgf-net-v12.1.bin';

export interface ConformalParams {
  beta0: number;
  betaOodShift: number;
  betaYawDeficit: number;
  betaLtsDrop: number;
  q90Mult: number;
  clipMinMm: number;
  clipMaxMm: number;
}

export interface CgfV12_1Overlay {
  meta: CgfV12_1BinaryMeta & {
    conformalParams?: {
      beta0: number;
      beta_ood_shift: number;
      beta_yaw_deficit: number;
      beta_lts_drop: number;
      q90_mult: number;
      clip_min_mm: number;
      clip_max_mm: number;
    };
  };
  sh9Head: CgfV12_1Sh9Head;
  conformalParams?: ConformalParams;
}

let cachedModel: CgfProdExport | null = null;
let loadPromise: Promise<CgfProdExport | null> | null = null;
let cachedV12_1: CgfV12_1Overlay | null = null;
let loadV12_1Promise: Promise<CgfV12_1Overlay | null> | null = null;
let cachedTriples: number[][] | null = null;
let cachedAdj: number[][] | null = null;
let cachedCanonTriples: number[][] | null = null;

function getCanonicalTopology(): { triangles: number[][]; adj: number[][]; canon: number[][] } {
  if (!cachedTriples || !cachedAdj || !cachedCanonTriples) {
    const F = Math.floor(CANONICAL_TRIANGLES.length / 3);
    const tris: number[][] = new Array(F);
    const adjSets: Set<number>[] = Array.from({ length: MESH_VERTEX_COUNT }, () => new Set<number>());
    for (let f = 0; f < F; f++) {
      const a = CANONICAL_TRIANGLES[f * 3];
      const b = CANONICAL_TRIANGLES[f * 3 + 1];
      const c = CANONICAL_TRIANGLES[f * 3 + 2];
      tris[f] = [a, b, c];
      adjSets[a].add(b); adjSets[a].add(c);
      adjSets[b].add(a); adjSets[b].add(c);
      adjSets[c].add(a); adjSets[c].add(b);
    }
    const canon: number[][] = new Array(MESH_VERTEX_COUNT);
    for (let i = 0; i < MESH_VERTEX_COUNT; i++) {
      canon[i] = [CANONICAL_POSITIONS[i * 3], CANONICAL_POSITIONS[i * 3 + 1], CANONICAL_POSITIONS[i * 3 + 2]];
    }
    cachedTriples = tris;
    cachedAdj = adjSets.map((s) => Array.from(s));
    cachedCanonTriples = canon;
  }
  return { triangles: cachedTriples, adj: cachedAdj, canon: cachedCanonTriples };
}

/** Read active engine preference (`?engine=baseline` URL override > localStorage > CGF-Net v10). */
export function getPreferredEngine(): EngineMode {
  try {
    if (typeof window !== 'undefined') {
      const param = new URLSearchParams(window.location.search).get('engine');
      if (param === 'baseline') return 'baseline';
      if (param === 'cgf' || param === 'cgf-net-v10') return 'cgf-net-v10';
    }
  } catch {
    /* window unavailable */
  }
  try {
    if (typeof window !== 'undefined' && window.localStorage.getItem(ENGINE_STORAGE_KEY) === 'baseline') {
      return 'baseline';
    }
  } catch {
    /* storage blocked */
  }
  return 'cgf-net-v10';
}

/** Persist user's engine preference (Baseline vs CGF-Net v10). */
export function setPreferredEngine(mode: EngineMode): void {
  try {
    if (typeof window !== 'undefined') {
      window.localStorage.setItem(ENGINE_STORAGE_KEY, mode);
    }
  } catch {
    /* storage blocked */
  }
}

/** Reset cached weights (used by unit tests). */
export function _resetCgfModelCacheForTest(
  model: CgfProdExport | null = null,
  v12_1: CgfV12_1Overlay | null = null,
): void {
  cachedModel = model;
  loadPromise = model ? Promise.resolve(model) : null;
  cachedV12_1 = v12_1;
  loadV12_1Promise = v12_1 ? Promise.resolve(v12_1) : null;
}

function isBrowserOrWorker(): boolean {
  return (
    typeof window !== 'undefined' ||
    typeof (globalThis as { WorkerGlobalScope?: unknown }).WorkerGlobalScope !== 'undefined'
  );
}

function resolveModelUrl(relPath: string): string {
  const url = publicUrl(relPath);
  if (typeof window === 'undefined' && typeof self !== 'undefined' && self.location?.href) {
    try {
      return new URL(url, self.location.href).href;
    } catch {
      return url;
    }
  }
  return url;
}

/** Lazy-fetch and cache production CGF-Net Float16 binary weights in parallel. Returns null cleanly if unavailable. */
export async function loadCgfProductionModel(): Promise<CgfProdExport | null> {
  if (cachedModel) return cachedModel;
  if (typeof fetch !== 'function' || !isBrowserOrWorker()) return null;
  if (!loadPromise) {
    loadPromise = (async () => {
      try {
        const [metaRes, binRes] = await Promise.all([
          fetch(resolveModelUrl(MODEL_META_PATH), { cache: 'force-cache' }),
          fetch(resolveModelUrl(MODEL_BIN_PATH), { cache: 'force-cache' }),
        ]);
        if (!metaRes.ok || !binRes.ok) return null;
        const [meta, binBuf] = await Promise.all([
          metaRes.json() as Promise<CgfBinaryMetaDoc>,
          binRes.arrayBuffer(),
        ]);
        if (!meta || meta.binaryFormat !== 'cgf-bin-v1' || !meta.tensors || !meta.model) {
          return null;
        }
        const model = parseCgfBinaryModel(meta, binBuf);
        if (!model || typeof model.vertexCount !== 'number' || !model.enc || !model.refiner) {
          return null;
        }
        cachedModel = model;
        return model;
      } catch {
        return null;
      }
    })();
  }
  return loadPromise;
}

/** Lazy-fetch and cache the compact `CGF-Net v12.1` overlay (`0.841 MB`, SH9 + conformal + dual-ref guard). */
export async function loadCgfV12_1Overlay(): Promise<CgfV12_1Overlay | null> {
  if (cachedV12_1) return cachedV12_1;
  if (typeof fetch !== 'function' || !isBrowserOrWorker()) return null;
  if (!loadV12_1Promise) {
    loadV12_1Promise = (async () => {
      try {
        const [metaRes, binRes] = await Promise.all([
          fetch(resolveModelUrl(MODEL_V12_1_META_PATH), { cache: 'force-cache' }),
          fetch(resolveModelUrl(MODEL_V12_1_BIN_PATH), { cache: 'force-cache' }),
        ]);
        if (!metaRes.ok || !binRes.ok) return null;
        const [meta, binBuf] = await Promise.all([
          metaRes.json() as Promise<CgfV12_1Overlay['meta']>,
          binRes.arrayBuffer(),
        ]);
        if (!meta || meta.binaryFormat !== 'cgf-v12.1-bin-v1' || !meta.sh9Head || !meta.tensors) {
          return null;
        }
        const sh9Head = parseCgfV12_1Sh9Head(meta, binBuf);
        const rawCp = meta.conformalParams;
        const conformalParams: ConformalParams | undefined = rawCp
          ? {
              beta0: rawCp.beta0,
              betaOodShift: rawCp.beta_ood_shift,
              betaYawDeficit: rawCp.beta_yaw_deficit,
              betaLtsDrop: rawCp.beta_lts_drop,
              q90Mult: rawCp.q90_mult,
              clipMinMm: rawCp.clip_min_mm,
              clipMaxMm: rawCp.clip_max_mm,
            }
          : undefined;
        cachedV12_1 = { meta, sh9Head, conformalParams };
        return cachedV12_1;
      } catch {
        return null;
      }
    })();
  }
  return loadV12_1Promise;
}

/** Warm the browser/SW cache for production CGF-Net weights (base + v12.1 overlay) during idle time. */
export function prefetchCgfProductionModel(): void {
  loadCgfProductionModel().catch(() => {});
  loadCgfV12_1Overlay().catch(() => {});
}

/** Convert flat Float32Array [N*3] to number[][3]. */
function flatToTriples(arr: Float32Array, n = MESH_VERTEX_COUNT): number[][] {
  const out: number[][] = new Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = [arr[i * 3], arr[i * 3 + 1], arr[i * 3 + 2]];
  }
  return out;
}

/** Convert number[][3] to flat Float32Array [N*3]. */
function triplesToFlat(pts: number[][]): Float32Array {
  const out = new Float32Array(pts.length * 3);
  for (let i = 0; i < pts.length; i++) {
    out[i * 3] = pts[i][0];
    out[i * 3 + 1] = pts[i][1];
    out[i * 3 + 2] = pts[i][2];
  }
  return out;
}

/** Select 5 pose-diverse views (starting with `refIndex`). */
export function selectFivePoseDiverseViews(
  alignments: ReadonlyArray<{ yawDeg: number; pitchDeg: number }>,
  refIndex: number,
): number[] {
  const n = alignments.length;
  if (n <= 5) return alignments.map((_, i) => i);
  const chosen = [Math.max(0, Math.min(n - 1, refIndex))];
  while (chosen.length < 5) {
    let best = -1;
    let bestDist = -1;
    for (let i = 0; i < n; i++) {
      if (chosen.includes(i)) continue;
      let dMin = Infinity;
      for (const c of chosen) {
        const dy = alignments[i].yawDeg - alignments[c].yawDeg;
        const dp = alignments[i].pitchDeg - alignments[c].pitchDeg;
        const d = Math.hypot(dy, 1.2 * dp);
        if (d < dMin) dMin = d;
      }
      if (dMin > bestDist) {
        bestDist = dMin;
        best = i;
      }
    }
    if (best < 0) break;
    chosen.push(best);
  }
  return chosen;
}

/**
 * Rigid upper-face anchors matching `research/build_cgf_geometric_cache.py`
 * (excluding deformable jaw, mouth, and alar flare).
 */
export const RIGID_UPPER_FACE = [168, 6, 197, 195, 9, 151, 10, 33, 133, 263, 362, 234, 454, 127, 356] as const;

/**
 * Zero-leakage physical millimeter readout factors calibrated strictly on RDF-232
 * training scan landmarks (`anchorIds = [129, 358, 133, 362]` vs mapped-468 FLAME
 * `targetPositionsCm`, n = 232; RDF-11 validation never touched).
 */
export const PHYSICAL_ICD_SCALE = 0.781856;
export const PHYSICAL_ALAR_SCALE = 0.731608;
export const PHYSICAL_NASAL_SCALE = 0.781856;

/**
 * Zero-leakage heteroscedastic conformal Q90 parameters calibrated strictly on
 * out-of-fold RDF-232 + synthetic RDF-232 OOD environments (zero external peeking;
 * `artifacts/p3_raw_sota_showdown/conformal_recalibration.json`).
 */
export const CONFORMAL_V12_1_PARAMS = {
  beta0: 1.741946,
  betaOodShift: 0.70705,
  betaYawDeficit: 0.150521,
  betaLtsDrop: 0.062377,
  q90Mult: 1.320013,
  clipMinMm: 4.0,
  clipMaxMm: 20.0,
} as const;

/** Compute adaptive heteroscedastic 90% conformal error bound (mm) from 5-view diagnostics. */
export function computeConformalQ90Mm(
  alphaNull: number,
  yawSpanDeg: number,
  cleanViewsUsed: number,
  params: ConformalParams = CONFORMAL_V12_1_PARAMS,
): number {
  const p = params;
  const oodShift = Math.max(0, Math.min(1, 1 - alphaNull));
  const yawDeficit = Math.max(0, Math.min(1, 1 - yawSpanDeg / 60));
  const ltsDrop = Math.max(0, Math.min(1, (5 - cleanViewsUsed) / 5));
  const logSigma = p.beta0 + p.betaOodShift * oodShift + p.betaYawDeficit * yawDeficit + p.betaLtsDrop * ltsDrop;
  const raw = p.q90Mult * Math.exp(logSigma);
  return Math.round(Math.max(p.clipMinMm, Math.min(p.clipMaxMm, raw)) * 1000) / 1000;
}

const ZSCORE_IDX = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19] as const;

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(edge1 - edge0, 1e-8)));
  return t * t * (3 - 2 * t);
}

/**
 * Convert normalized MediaPipe landmarks to canonical-handed 3D points (x*W, -y*H, -z*W),
 * preserving exact W×H aspect ratio (matching `build_cgf_geometric_cache.py`).
 */
function landmarksToCanonicalHanded(obs: ViewObservation, nVerts = MESH_VERTEX_COUNT): Float64Array {
  const out = new Float64Array(nVerts * 3);
  const lm = obs.landmarks;
  const W = obs.width;
  const H = obs.height;
  for (let i = 0; i < nVerts; i++) {
    out[i * 3] = lm[i * 3] * W;
    out[i * 3 + 1] = -lm[i * 3 + 1] * H;
    out[i * 3 + 2] = -lm[i * 3 + 2] * W;
  }
  return out;
}

/**
 * Rigid-upper-face Umeyama similarity aligning a view onto `mFull` (matching
 * `align_similarity_to_target` in `build_cgf_geometric_cache.py`).
 *
 * Returns aligned canonical-frame coordinates `X_view` and the camera's +Z
 * viewing ray expressed in the `mFull` frame: `d_ray = normalize(R[:, 2])`.
 */
function alignViewRigidUpperFace(
  obs: ViewObservation,
  mFullFlat: Float32Array,
  nVerts = MESH_VERTEX_COUNT,
): { aligned: number[][]; dRay: [number, number, number] } {
  const src = landmarksToCanonicalHanded(obs, nVerts);
  const w = new Float64Array(nVerts);
  for (const idx of RIGID_UPPER_FACE) {
    if (idx < nVerts) w[idx] = 1;
  }
  const sim = hornSimilarity(src, mFullFlat, w);
  const aligned: number[][] = new Array(nVerts);
  for (let i = 0; i < nVerts; i++) {
    const p = applySim(sim, src, i);
    aligned[i] = [p[0], p[1], p[2]];
  }
  // Row-major R column 2 is R[:, 2] = [R[2], R[5], R[8]]
  const rx = sim.R[2];
  const ry = sim.R[5];
  const rz = sim.R[8];
  const rl = Math.max(Math.hypot(rx, ry, rz), 1e-8);
  return { aligned, dRay: [rx / rl, ry / rl, rz / rl] };
}

/** Build a CgfProdInput from 5 selected observations and their fused baseline + LOO meshes. */
export function buildCgfV10Input(
  obs5: ViewObservation[],
  fused5: FusionResult,
  mLoo5: number[][][],
  model: CgfProdExport,
): CgfProdInput {
  const V = obs5.length;
  const N = model.vertexCount;
  const R_cnt = model.nRegions;
  const mFull = flatToTriples(fused5.positions, N);
  const normals = vertexNormals(fused5.positions, CANONICAL_TRIANGLES, N);
  const xViews: number[][][] = new Array(V);
  const dRays: number[][] = new Array(V);
  const vis: number[][] = new Array(V);

  for (let v = 0; v < V; v++) {
    const { aligned, dRay } = alignViewRigidUpperFace(obs5[v], fused5.positions, N);
    xViews[v] = aligned;
    dRays[v] = dRay;
    const row = new Array(N);
    for (let k = 0; k < N; k++) {
      const nz = normals[k * 3] * dRay[0] + normals[k * 3 + 1] * dRay[1] + normals[k * 3 + 2] * dRay[2];
      row[k] = 0.03 + 0.97 * smoothstep(-0.05, 0.4, nz);
    }
    vis[v] = row;
  }

  // Exact cache-parity 20-D per-(view, region) descriptor:
  // channels [0..3]: pose sin/cos (yaw, pitch)
  // channel [16]: raw visibility
  // channels [17..19]: cross-view geometric disagreement (looDisp, tanRes, rayNovelty)
  // within-5-view z-score normalization applied per region on ZSCORE_IDX clamped to [-4, 4]
  const X: number[][][] = new Array(V);
  for (let v = 0; v < V; v++) {
    const d = dRays[v];
    const yawRad = Math.atan2(d[0], Math.max(d[2], 1e-4));
    const pitchRad = Math.asin(Math.max(-0.999, Math.min(0.999, d[1])));
    const sYaw = Math.sin(yawRad);
    const cYaw = Math.cos(yawRad);
    const sPitch = Math.sin(pitchRad);
    const cPitch = Math.cos(pitchRad);

    let maxDot = -1;
    for (let j = 0; j < V; j++) {
      if (j === v) continue;
      const dot = d[0] * dRays[j][0] + d[1] * dRays[j][1] + d[2] * dRays[j][2];
      if (dot > maxDot) maxDot = dot;
    }
    const novelty = V > 1 ? 1 - maxDot : 0;

    const regs: number[][] = new Array(R_cnt);
    for (let r = 0; r < R_cnt; r++) {
      let wSum = 0;
      let resSum = 0;
      let looSum2 = 0;
      let tanSum2 = 0;
      let visSum = 0;
      for (let k = 0; k < N; k++) {
        const a = model.regionAlpha[k][r];
        if (a < 1e-3) continue;
        wSum += a;
        const dx = xViews[v][k][0] - mFull[k][0];
        const dy = xViews[v][k][1] - mFull[k][1];
        const dz = xViews[v][k][2] - mFull[k][2];
        resSum += a * Math.hypot(dx, dy, dz);
        const lx = mLoo5[v][k][0] - mFull[k][0];
        const ly = mLoo5[v][k][1] - mFull[k][1];
        const lz = mLoo5[v][k][2] - mFull[k][2];
        looSum2 += a * (lx * lx + ly * ly + lz * lz);
        const rdx = xViews[v][k][0] - mLoo5[v][k][0];
        const rdy = xViews[v][k][1] - mLoo5[v][k][1];
        const rdz = xViews[v][k][2] - mLoo5[v][k][2];
        const proj = rdx * d[0] + rdy * d[1] + rdz * d[2];
        const tx = rdx - proj * d[0];
        const ty = rdy - proj * d[1];
        const tz = rdz - proj * d[2];
        tanSum2 += a * (tx * tx + ty * ty + tz * tz);
        visSum += a * vis[v][k];
      }
      const invW = wSum > 1e-6 ? 1 / wSum : 1;
      const meanRes = resSum * invW;
      const looDisp = Math.sqrt(Math.max(looSum2 * invW, 0));
      const tanRes = Math.sqrt(Math.max(tanSum2 * invW, 0));
      const meanVis = visSum * invW;
      const wView = Math.max(0.05, Math.min(1, obs5[v].weight ?? 1));
      regs[r] = [
        sYaw,
        cYaw,
        sPitch,
        cPitch,
        Math.abs(yawRad) / (Math.PI / 2),
        Math.abs(pitchRad) / (Math.PI / 3),
        Math.abs(sYaw),
        meanRes,
        meanRes * meanVis,
        meanVis * Math.abs(cYaw),
        wView,
        meanVis * wView,
        Math.min(1, meanRes / 1.5),
        Math.min(1, looDisp / 0.5),
        v / Math.max(V - 1, 1),
        r / Math.max(R_cnt - 1, 1),
        meanVis,
        looDisp,
        tanRes,
        novelty,
      ];
    }
    X[v] = regs;
  }

  // Within-5-view z-score normalization per region on continuous channels (matching build_cgf_geometric_cache.py)
  for (const ch of ZSCORE_IDX) {
    for (let r = 0; r < R_cnt; r++) {
      let sum = 0;
      for (let v = 0; v < V; v++) sum += X[v][r][ch];
      const mu = sum / V;
      let varSum = 0;
      for (let v = 0; v < V; v++) {
        const diff = X[v][r][ch] - mu;
        varSum += diff * diff;
      }
      const sd = Math.max(Math.sqrt(varSum / V), 1e-4);
      for (let v = 0; v < V; v++) {
        X[v][r][ch] = Math.max(-4, Math.min(4, (X[v][r][ch] - mu) / sd));
      }
    }
  }

  return {
    X,
    X_views: xViews,
    d_rays: dRays,
    vis,
    m_full: mFull,
    m_loo: mLoo5,
    domain: 'canonical',
  };
}

/**
 * Select 5 view indices for coalition execution, supporting N >= 2 views gracefully.
 * For N >= 5, selects 5 pose-diverse views starting with `refIndex`.
 * For 2 <= N < 5, pads to 5 slots by repeating the highest-weight / frontal views.
 */
export function selectFiveCoalitionSlots(
  observations: ReadonlyArray<ViewObservation>,
  alignments: ReadonlyArray<{ yawDeg: number; pitchDeg: number }>,
  refIndex: number,
): { slots: number[]; uniqueCount: number } {
  const n = observations.length;
  if (n >= 5) {
    return { slots: selectFivePoseDiverseViews(alignments, refIndex), uniqueCount: 5 };
  }
  const ref = Math.max(0, Math.min(n - 1, refIndex));
  const slots: number[] = [];
  for (let i = 0; i < n; i++) slots.push(i);
  const ranked = [...slots].sort((a, b) => {
    if (a === ref) return -1;
    if (b === ref) return 1;
    const wa = observations[a].weight ?? 1;
    const wb = observations[b].weight ?? 1;
    if (wb !== wa) return wb - wa;
    const pa = Math.hypot(alignments[a].yawDeg, alignments[a].pitchDeg);
    const pb = Math.hypot(alignments[b].yawDeg, alignments[b].pitchDeg);
    return pa - pb;
  });
  let cursor = 0;
  while (slots.length < 5) {
    slots.push(ranked[cursor % ranked.length]);
    cursor++;
  }
  return { slots, uniqueCount: n };
}

export interface CgfProductionResult {
  positions: Float32Array;
  engine: EngineMode;
  statsPatch: Pick<FaceModel['stats'], 'engine' | 'conformalQ90Mm' | 'reliability' | 'clinicalMetrics'>;
}

/**
 * Attempt CGF-Net v10 refinement on a completed `fuseShape` baseline result.
 * Guaranteed safe: returns `fused.positions` unchanged on any fallback condition.
 */
/**
 * Pure zero-dependency 48x48 local-contrast-normalized high-pass nasal crop extractor.
 * Works identically in Browser, Web Worker, and Node (< 0.5 ms per view).
 */
export function extractHighPassNasalCrop(image: RGBAImage, landmarks: Float32Array, outSz = 48): number[][] | null {
  if (!image || image.width < 16 || image.height < 16 || !landmarks || landmarks.length < MESH_VERTEX_COUNT * 3) {
    return null;
  }
  const w = image.width, h = image.height;
  const cx = landmarks[1 * 3] * w;
  const cy = 0.5 * (landmarks[1 * 3 + 1] + landmarks[168 * 3 + 1]) * h;
  const noseH = Math.hypot((landmarks[1 * 3] - landmarks[168 * 3]) * w, (landmarks[1 * 3 + 1] - landmarks[168 * 3 + 1]) * h);
  const rad = Math.max(Math.round(noseH * 1.15), 16);
  const x0 = cx - rad, y0 = cy - rad;
  const step = (2 * rad) / outSz;
  const gray = new Float32Array(outSz * outSz);
  for (let r = 0; r < outSz; r++) {
    const sy = Math.max(0, Math.min(h - 1, Math.round(y0 + (r + 0.5) * step)));
    for (let c = 0; c < outSz; c++) {
      const sx = Math.max(0, Math.min(w - 1, Math.round(x0 + (c + 0.5) * step)));
      const o = (sy * w + sx) * 4;
      gray[r * outSz + c] = (0.299 * image.data[o] + 0.587 * image.data[o + 1] + 0.114 * image.data[o + 2]) / 255;
    }
  }
  // Separable 5x5 box-approx high-pass Weber normalization (lighting-invariant)
  const hp = new Float32Array(outSz * outSz);
  let mean = 0;
  for (let r = 0; r < outSz; r++) {
    for (let c = 0; c < outSz; c++) {
      let acc = 0, cnt = 0;
      for (let dr = -2; dr <= 2; dr++) {
        const rr = r + dr; if (rr < 0 || rr >= outSz) continue;
        for (let dc = -2; dc <= 2; dc++) {
          const cc = c + dc; if (cc < 0 || cc >= outSz) continue;
          acc += gray[rr * outSz + cc]; cnt++;
        }
      }
      const val = gray[r * outSz + c] - acc / Math.max(cnt, 1);
      hp[r * outSz + c] = val; mean += val;
    }
  }
  mean /= outSz * outSz;
  let vSum = 0;
  for (let i = 0; i < hp.length; i++) vSum += (hp[i] - mean) ** 2;
  const std = Math.sqrt(vSum / hp.length);
  const inv = std > 1e-4 ? 1 / (std * 2.5) : 1;
  const out: number[][] = new Array(outSz);
  for (let r = 0; r < outSz; r++) {
    const row = new Array(outSz);
    for (let c = 0; c < outSz; c++) row[c] = Math.max(-1.5, Math.min(1.5, hp[r * outSz + c] * inv));
    out[r] = row;
  }
  return out;
}

export async function maybeApplyCgfNetV10(
  observations: ViewObservation[],
  fusedAll: FusionResult,
  refIndex: number,
  perspective: boolean,
  explicitModel?: CgfProdExport | null,
  viewImages?: ReadonlyArray<RGBAImage>,
  engineOverride?: EngineMode,
  explicitV12_1?: CgfV12_1Overlay | null,
): Promise<CgfProductionResult> {
  const baseline: CgfProductionResult = {
    positions: fusedAll.positions,
    engine: 'baseline',
    statsPatch: { engine: 'baseline' },
  };

  if ((engineOverride ?? getPreferredEngine()) === 'baseline') return baseline;
  if (observations.length < 2) return baseline;

  let model: CgfProdExport | null;
  let v12_1: CgfV12_1Overlay | null;
  if (explicitModel !== undefined) {
    model = explicitModel;
    v12_1 = explicitV12_1 !== undefined ? explicitV12_1 : cachedV12_1;
  } else {
    [model, v12_1] = await Promise.all([loadCgfProductionModel(), loadCgfV12_1Overlay()]);
  }
  if (!model) return baseline;

  try {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const { slots: pick, uniqueCount } = selectFiveCoalitionSlots(observations, fusedAll.alignments, refIndex);
    if (pick.length !== 5) return baseline;

    const obs5 = pick.map((i) => observations[i]);
    // For full 5+ unique views, run exact 5-view fuseShape; for N in {2,3,4}, keep fusedAll
    // (or fuse the unique set) so repeated padding slots don't skew view weights unnecessarily.
    const fused5 = uniqueCount === 5 ? fuseShape(obs5, { perspective }) : fusedAll;
    const mFullTriples = flatToTriples(fused5.positions, model.vertexCount);
    const mLoo5: number[][][] = new Array(5);
    for (let k = 0; k < 5; k++) {
      const slotId = pick[k];
      const uniqueOthers: ViewObservation[] = [];
      const seen = new Set<number>();
      for (let j = 0; j < 5; j++) {
        if (j === k || pick[j] === slotId || seen.has(pick[j])) continue;
        seen.add(pick[j]);
        uniqueOthers.push(observations[pick[j]]);
      }
      if (uniqueCount === 5) {
        const sub = obs5.filter((_, j) => j !== k);
        const res = fuseShape(sub, { perspective });
        mLoo5[k] = flatToTriples(res.positions, model.vertexCount);
      } else if (uniqueOthers.length >= 2) {
        const res = fuseShape(uniqueOthers, { perspective });
        mLoo5[k] = flatToTriples(res.positions, model.vertexCount);
      } else {
        mLoo5[k] = mFullTriples;
      }
    }

    const input = buildCgfV10Input(obs5, fused5, mLoo5, model);
    let hpCrops: number[][][] | undefined;
    if (viewImages) {
      const extracted = pick.map((i) => (viewImages[i] ? extractHighPassNasalCrop(viewImages[i], observations[i].landmarks, 48) : null));
      if (extracted.every((x): x is number[][] => x !== null)) hpCrops = extracted;
    }
    const out = runCgfNetProd({ ...input, hpCrops }, model);
    if (!out || out.flips !== 0) return baseline;

    // Enforce dual-reference zero-flip topology guard against Canonical + B0
    // (guarantees exact 0/0/0 triangle flips in production).
    const { triangles, adj, canon } = getCanonicalTopology();
    const guarded = dualReferenceJacobianGuard(
      out.positions,
      mFullTriples,
      canon,
      triangles,
      adj,
      mFullTriples,
      0.0,
    );
    const finalTriples = guarded.positions;
    if (
      countTriangleFlips(finalTriples, canon, triangles) !== 0 ||
      countTriangleFlips(finalTriples, mFullTriples, triangles) !== 0
    ) {
      return baseline;
    }

    const flat = triplesToFlat(finalTriples);
    for (let i = 0; i < flat.length; i++) {
      if (!Number.isFinite(flat[i])) return baseline;
    }

    // Apply zero-leakage RDF-232 train-only physical millimeter readout calibration
    const icdMm = out.clinical.icdMm * PHYSICAL_ICD_SCALE;
    const alarWidthMm = out.clinical.alarWidthMm * PHYSICAL_ALAR_SCALE;
    const alarIcdRatio = icdMm > 1e-4 ? alarWidthMm / icdMm : out.clinical.alarIcdRatio;
    const nasalLengthMm = out.clinical.nasalLengthMm * PHYSICAL_NASAL_SCALE;
    const tipProjectionMm = out.clinical.tipProjectionMm * PHYSICAL_NASAL_SCALE;

    const cleanViews = uniqueCount < 5 ? Math.min(uniqueCount, out.clinical.cleanViewsUsed) : out.clinical.cleanViewsUsed;
    const yaws = input.d_rays.map((d) => (Math.atan2(d[0], Math.max(d[2], 1e-4)) * 180) / Math.PI);
    const yawSpanDeg = Math.max(...yaws) - Math.min(...yaws);
    const adaptiveQ90Mm = computeConformalQ90Mm(
      out.alphaNull,
      yawSpanDeg,
      cleanViews,
      v12_1?.conformalParams ?? CONFORMAL_V12_1_PARAMS,
    );

    const latencyMs = Math.round(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) * 10) / 10;
    return {
      positions: flat,
      engine: 'cgf-net-v10',
      statsPatch: {
        engine: 'cgf-net-v10',
        conformalQ90Mm: adaptiveQ90Mm,
        reliability: out.clinical.reliability,
        clinicalMetrics: {
          alarWidthMm,
          icdMm,
          alarIcdRatio,
          baryRatio: out.baryRatio,
          pnCurvedRatio: out.clinical.pnCurvedRatio,
          nasalLengthMm,
          tipProjectionMm,
          conformalQ90Mm: adaptiveQ90Mm,
          cleanViewsUsed: cleanViews,
          usedRgbDistiller: out.usedRgbDistiller,
          alphaNull: out.alphaNull,
          latencyMs,
        },
      },
    };
  } catch {
    return baseline;
  }
}
