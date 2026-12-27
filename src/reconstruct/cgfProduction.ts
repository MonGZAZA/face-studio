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
import type { FaceModel } from '../core/types';
import { MESH_VERTEX_COUNT } from '../core/types';
import type { RGBAImage } from '../core/image';
import {
  parseCgfBinaryModel,
  runCgfNetProd,
  type CgfBinaryMetaDoc,
  type CgfProdExport,
  type CgfProdInput,
} from '../research/cgfNetProd';
import { fuseShape, type FusionResult, type ViewObservation } from './fusion';

export type EngineMode = 'cgf-net-v10' | 'baseline';

const ENGINE_STORAGE_KEY = 'chom.engine';
const MODEL_META_PATH = 'models/cgf-net-v11.2.meta.json';
const MODEL_BIN_PATH = 'models/cgf-net-v11.2.bin';

let cachedModel: CgfProdExport | null = null;
let loadPromise: Promise<CgfProdExport | null> | null = null;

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
export function _resetCgfModelCacheForTest(model: CgfProdExport | null = null): void {
  cachedModel = model;
  loadPromise = model ? Promise.resolve(model) : null;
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

/** Warm the browser/SW cache for production CGF-Net weights during idle time. */
export function prefetchCgfProductionModel(): void {
  loadCgfProductionModel().catch(() => {});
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
 * Compute per-view aligned 3D mesh in canonical cm by inverting similarity (s, R, t):
 *   p_canon = R^T * ((x*W, -y*H, -z*W) - t) / s
 */
function alignViewLandmarksToCanon(
  obs: ViewObservation,
  sim: { s: number; R: ArrayLike<number>; t: ArrayLike<number> },
): number[][] {
  const s = Math.max(sim.s, 1e-8);
  const R = sim.R;
  const t0 = sim.t[0], t1 = sim.t[1], t2 = sim.t[2];
  const W = obs.width, H = obs.height;
  const lm = obs.landmarks;
  const out: number[][] = new Array(MESH_VERTEX_COUNT);
  for (let i = 0; i < MESH_VERTEX_COUNT; i++) {
    const q0 = lm[i * 3] * W - t0;
    const q1 = -lm[i * 3 + 1] * H - t1;
    const q2 = -lm[i * 3 + 2] * W - t2;
    // R is row-major 3x3; R^T * q:
    out[i] = [
      (R[0] * q0 + R[3] * q1 + R[6] * q2) / s,
      (R[1] * q0 + R[4] * q1 + R[7] * q2) / s,
      (R[2] * q0 + R[5] * q1 + R[8] * q2) / s,
    ];
  }
  return out;
}

/** Build a CgfProdInput from 5 selected observations and their fused baseline + LOO meshes. */
function buildCgfV10Input(
  obs5: ViewObservation[],
  fused5: FusionResult,
  mLoo5: number[][][],
  model: CgfProdExport,
): CgfProdInput {
  const V = obs5.length;
  const N = model.vertexCount;
  const R_cnt = model.nRegions;
  const mFull = flatToTriples(fused5.positions, N);
  const xViews: number[][][] = new Array(V);
  const dRays: number[][] = new Array(V);
  const vis: number[][] = new Array(V);

  for (let v = 0; v < V; v++) {
    const al = fused5.alignments[v];
    xViews[v] = alignViewLandmarksToCanon(obs5[v], al.sim);
    const yaw = (al.yawDeg * Math.PI) / 180;
    const pitch = (al.pitchDeg * Math.PI) / 180;
    const dx = Math.sin(yaw) * Math.cos(pitch);
    const dy = Math.sin(pitch);
    const dz = Math.cos(yaw) * Math.cos(pitch);
    const dl = Math.max(Math.hypot(dx, dy, dz), 1e-8);
    dRays[v] = [dx / dl, dy / dl, dz / dl];

    const row = new Array(N);
    const vw = al.vertexWeights;
    for (let k = 0; k < N; k++) {
      row[k] = vw && k < vw.length && Number.isFinite(vw[k]) ? Math.max(0.05, Math.min(1, vw[k])) : 0.85;
    }
    vis[v] = row;
  }

  // Lightweight 20-D per-(view, region) descriptor matching training scale conventions
  const X: number[][][] = new Array(V);
  for (let v = 0; v < V; v++) {
    const yawRad = (fused5.alignments[v].yawDeg * Math.PI) / 180;
    const pitchRad = (fused5.alignments[v].pitchDeg * Math.PI) / 180;
    const cYaw = Math.cos(yawRad);
    const sYaw = Math.sin(yawRad);
    const cPitch = Math.cos(pitchRad);
    const sPitch = Math.sin(pitchRad);
    const regs: number[][] = new Array(R_cnt);
    for (let r = 0; r < R_cnt; r++) {
      let wSum = 0;
      let resSum = 0;
      let looSum = 0;
      let zSum = 0;
      for (let k = 0; k < N; k++) {
        const a = model.regionAlpha[k][r];
        if (a < 1e-3) continue;
        wSum += a;
        const dx = xViews[v][k][0] - mFull[k][0];
        const dy = xViews[v][k][1] - mFull[k][1];
        const dz = xViews[v][k][2] - mFull[k][2];
        resSum += a * Math.hypot(dx, dy, dz);
        const lx = mFull[k][0] - mLoo5[v][k][0];
        const ly = mFull[k][1] - mLoo5[v][k][1];
        const lz = mFull[k][2] - mLoo5[v][k][2];
        looSum += a * Math.hypot(lx, ly, lz);
        zSum += a * vis[v][k];
      }
      const invW = wSum > 1e-6 ? 1 / wSum : 1;
      const meanRes = resSum * invW;
      const meanLoo = looSum * invW;
      const meanVis = zSum * invW;
      const wView = Math.max(0.05, Math.min(1, obs5[v].weight ?? 1));
      regs[r] = [
        meanVis,
        Math.abs(cYaw),
        sYaw,
        cYaw,
        Math.abs(sYaw),
        sPitch,
        cPitch,
        meanRes,
        meanLoo,
        wView,
        meanVis * Math.abs(cYaw),
        meanRes * meanVis,
        v / Math.max(V - 1, 1),
        r / Math.max(R_cnt - 1, 1),
        fused5.alignments[v].yawDeg / 60,
        fused5.alignments[v].pitchDeg / 45,
        Math.min(1, Math.abs(fused5.alignments[v].yawDeg) / 45),
        Math.min(1, meanRes / 1.5),
        Math.min(1, meanLoo / 0.5),
        meanVis * wView,
      ];
    }
    X[v] = regs;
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
): Promise<CgfProductionResult> {
  const baseline: CgfProductionResult = {
    positions: fusedAll.positions,
    engine: 'baseline',
    statsPatch: { engine: 'baseline' },
  };

  if ((engineOverride ?? getPreferredEngine()) === 'baseline') return baseline;
  if (observations.length < 5) return baseline;

  const model = explicitModel !== undefined ? explicitModel : await loadCgfProductionModel();
  if (!model) return baseline;

  try {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const pick = selectFivePoseDiverseViews(fusedAll.alignments, refIndex);
    if (pick.length !== 5) return baseline;

    const obs5 = pick.map((i) => observations[i]);
    const fused5 = fuseShape(obs5, { perspective });
    const mLoo5: number[][][] = new Array(5);
    for (let k = 0; k < 5; k++) {
      const sub = obs5.filter((_, j) => j !== k);
      const res = fuseShape(sub, { perspective });
      mLoo5[k] = flatToTriples(res.positions, model.vertexCount);
    }

    const input = buildCgfV10Input(obs5, fused5, mLoo5, model);
    let hpCrops: number[][][] | undefined;
    if (viewImages) {
      const extracted = pick.map((i) => (viewImages[i] ? extractHighPassNasalCrop(viewImages[i], observations[i].landmarks, 48) : null));
      if (extracted.every((x): x is number[][] => x !== null)) hpCrops = extracted;
    }
    const out = runCgfNetProd({ ...input, hpCrops }, model);
    if (!out || out.flips !== 0) return baseline;

    const flat = triplesToFlat(out.positions);
    for (let i = 0; i < flat.length; i++) {
      if (!Number.isFinite(flat[i])) return baseline;
    }

    const latencyMs = Math.round(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) * 10) / 10;
    return {
      positions: flat,
      engine: 'cgf-net-v10',
      statsPatch: {
        engine: 'cgf-net-v10',
        conformalQ90Mm: out.clinical.conformalQ90Mm,
        reliability: out.clinical.reliability,
        clinicalMetrics: {
          alarWidthMm: out.clinical.alarWidthMm,
          icdMm: out.clinical.icdMm,
          alarIcdRatio: out.clinical.alarIcdRatio,
          baryRatio: out.baryRatio,
          pnCurvedRatio: out.clinical.pnCurvedRatio,
          nasalLengthMm: out.clinical.nasalLengthMm,
          tipProjectionMm: out.clinical.tipProjectionMm,
          conformalQ90Mm: out.clinical.conformalQ90Mm,
          cleanViewsUsed: out.clinical.cleanViewsUsed,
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
