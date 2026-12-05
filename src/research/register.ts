/**
 * RESEARCH BRANCH ONLY. Registers the 468-vertex canonical face onto a dense scan so that the scan gives
 * per-vertex ground truth in the app's own topology (nose, lips, chin depth) for validation and for fitting a
 * learned correction.
 *
 * Method: similarity pre-alignment (landmark correspondences when available, else centroid / PCA-free
 * bounding box), then non-rigid ICP: closest scan point per vertex (grid hash), normal-compatibility and distance
 * gates, Laplacian-smoothed displacement with a stiffness that is relaxed over the iterations.
 */
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES, VERTEX_COUNT } from '../data/canonicalFace';
import { vertexAdjacency, vertexNormals } from '../reconstruct/mesh';
import { applySim, hornSimilarity } from '../reconstruct/align';
import type { ScanMesh } from './meshIo';

const N = VERTEX_COUNT;

/** Uniform samples (points + normals) on the surface of a triangle mesh, deterministic. */
export function sampleSurface(mesh: ScanMesh, count: number, seed = 1): { points: Float64Array; normals: Float64Array } {
  const { positions: P, triangles: T } = mesh;
  const nt = T.length / 3;
  const cum = new Float64Array(nt);
  let tot = 0;
  for (let t = 0; t < nt; t++) {
    const a = T[t * 3], b = T[t * 3 + 1], c = T[t * 3 + 2];
    const ux = P[b * 3] - P[a * 3], uy = P[b * 3 + 1] - P[a * 3 + 1], uz = P[b * 3 + 2] - P[a * 3 + 2];
    const vx = P[c * 3] - P[a * 3], vy = P[c * 3 + 1] - P[a * 3 + 1], vz = P[c * 3 + 2] - P[a * 3 + 2];
    tot += 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
    cum[t] = tot;
  }
  let s = seed >>> 0;
  const rnd = (): number => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  const points = new Float64Array(count * 3), normals = new Float64Array(count * 3);
  for (let i = 0; i < count; i++) {
    const target = rnd() * tot;
    let lo = 0, hi = nt - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; if (cum[m] < target) lo = m + 1; else hi = m; }
    const a = T[lo * 3], b = T[lo * 3 + 1], c = T[lo * 3 + 2];
    let u = rnd(), v = rnd();
    if (u + v > 1) { u = 1 - u; v = 1 - v; }
    const w = 1 - u - v;
    for (let k = 0; k < 3; k++) points[i * 3 + k] = w * P[a * 3 + k] + u * P[b * 3 + k] + v * P[c * 3 + k];
    const ux = P[b * 3] - P[a * 3], uy = P[b * 3 + 1] - P[a * 3 + 1], uz = P[b * 3 + 2] - P[a * 3 + 2];
    const vx = P[c * 3] - P[a * 3], vy = P[c * 3 + 1] - P[a * 3 + 1], vz = P[c * 3 + 2] - P[a * 3 + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, l = Math.hypot(nx, ny, nz) || 1;
    normals[i * 3] = nx / l; normals[i * 3 + 1] = ny / l; normals[i * 3 + 2] = nz / l;
  }
  return { points, normals };
}

class Grid {
  private cells = new Map<number, number[]>();
  constructor(private pts: Float64Array, private h: number) {
    for (let i = 0; i < pts.length / 3; i++) {
      const k = this.key(Math.floor(pts[i * 3] / h), Math.floor(pts[i * 3 + 1] / h), Math.floor(pts[i * 3 + 2] / h));
      const a = this.cells.get(k); if (a) a.push(i); else this.cells.set(k, [i]);
    }
  }
  private key(x: number, y: number, z: number): number { return ((x + 512) * 1024 + (y + 512)) * 1024 + (z + 512); }
  /** Nearest sample within `maxR` whose normal agrees with `n` (dot >= minDot); -1 if none. */
  nearest(x: number, y: number, z: number, n: Float64Array | null, nx: number, ny: number, nz: number, maxR: number, minDot: number): number {
    const r = Math.ceil(maxR / this.h);
    const cx = Math.floor(x / this.h), cy = Math.floor(y / this.h), cz = Math.floor(z / this.h);
    let best = -1, bd = maxR * maxR;
    for (let i = -r; i <= r; i++) for (let j = -r; j <= r; j++) for (let k = -r; k <= r; k++) {
      const a = this.cells.get(this.key(cx + i, cy + j, cz + k));
      if (!a) continue;
      for (const q of a) {
        const dx = this.pts[q * 3] - x, dy = this.pts[q * 3 + 1] - y, dz = this.pts[q * 3 + 2] - z;
        const d = dx * dx + dy * dy + dz * dz;
        if (d >= bd) continue;
        if (n && n[q * 3] * nx + n[q * 3 + 1] * ny + n[q * 3 + 2] * nz < minDot) continue;
        bd = d; best = q;
      }
    }
    return best;
  }
}

export interface RegisterOptions {
  iterations?: number;
  /** Starting search radius, cm, shrinking to `minRadiusCm`. */
  radiusCm?: number;
  minRadiusCm?: number;
  /** Laplacian smoothing passes of the displacement field at the start / end. */
  stiffStart?: number;
  stiffEnd?: number;
  samples?: number;
  /** Optional landmark correspondences: scan-space xyz for vertex indices (e.g. from a detector). */
  landmarkIdx?: number[];
  landmarkXYZ?: ArrayLike<number>;
}

export interface Registration { positions: Float64Array; meanDistanceCm: number; matched: number }

/** Registers the canonical face (cm) onto `scan` (cm). Returns the canonical topology in scan coordinates. */
export function registerCanonical(scan: ScanMesh, opts: RegisterOptions = {}): Registration {
  const iterations = opts.iterations ?? 30;
  const { points, normals } = sampleSurface(scan, opts.samples ?? 40000);
  const grid = new Grid(points, 0.4);
  const canon = Float64Array.from(CANONICAL_POSITIONS);
  const adj = vertexAdjacency(CANONICAL_TRIANGLES, N);
  let cur = Float64Array.from(canon);

  // Pre-alignment.
  if (opts.landmarkIdx && opts.landmarkXYZ && opts.landmarkIdx.length >= 4) {
    const src = new Float64Array(opts.landmarkIdx.length * 3), w = new Float64Array(opts.landmarkIdx.length).fill(1);
    opts.landmarkIdx.forEach((v, k) => { for (let c = 0; c < 3; c++) src[k * 3 + c] = canon[v * 3 + c]; });
    const sim = hornSimilarity(src, opts.landmarkXYZ, w);
    for (let i = 0; i < N; i++) { const p = applySim(sim, canon, i); cur.set(p, i * 3); }
  } else {
    // Centroid and size match (bounding box height of scan points above the median depth is unreliable): centroid only.
    const cc = [0, 0, 0], sc = [0, 0, 0];
    for (let i = 0; i < N; i++) for (let k = 0; k < 3; k++) cc[k] += canon[i * 3 + k] / N;
    const ns = points.length / 3;
    for (let i = 0; i < ns; i++) for (let k = 0; k < 3; k++) sc[k] += points[i * 3 + k] / ns;
    for (let i = 0; i < N; i++) for (let k = 0; k < 3; k++) cur[i * 3 + k] = canon[i * 3 + k] - cc[k] + sc[k];
  }

  let meanD = 0, matched = 0;
  for (let it = 0; it < iterations; it++) {
    const f = it / Math.max(1, iterations - 1);
    const radius = (opts.radiusCm ?? 3) * (1 - f) + (opts.minRadiusCm ?? 0.4) * f;
    const stiff = Math.round((opts.stiffStart ?? 12) * (1 - f) + (opts.stiffEnd ?? 1) * f);
    const vn = vertexNormals(cur, CANONICAL_TRIANGLES, N);
    const disp = new Float64Array(N * 3), has = new Uint8Array(N);
    let sum = 0; matched = 0;
    for (let i = 0; i < N; i++) {
      const q = grid.nearest(cur[i * 3], cur[i * 3 + 1], cur[i * 3 + 2], normals, vn[i * 3], vn[i * 3 + 1], vn[i * 3 + 2], radius, 0.3);
      if (q < 0) continue;
      has[i] = 1; matched++;
      for (let k = 0; k < 3; k++) disp[i * 3 + k] = points[q * 3 + k] - cur[i * 3 + k];
      sum += Math.hypot(disp[i * 3], disp[i * 3 + 1], disp[i * 3 + 2]);
    }
    meanD = matched ? sum / matched : 0;
    // Fill vertices without a match from their neighbours, then smooth the displacement field.
    for (let pass = 0; pass < stiff + 3; pass++) {
      const nd = Float64Array.from(disp), nh = Uint8Array.from(has);
      for (let i = 0; i < N; i++) {
        let cnt = 0; const m = [0, 0, 0];
        for (let q = adj.offsets[i]; q < adj.offsets[i + 1]; q++) { const j = adj.neighbors[q]; if (has[j]) { cnt++; for (let k = 0; k < 3; k++) m[k] += disp[j * 3 + k]; } }
        if (!cnt) continue;
        if (!has[i]) { for (let k = 0; k < 3; k++) nd[i * 3 + k] = m[k] / cnt; nh[i] = 1; }
        else if (pass < stiff) for (let k = 0; k < 3; k++) nd[i * 3 + k] = 0.5 * disp[i * 3 + k] + 0.5 * (m[k] / cnt);
      }
      disp.set(nd); has.set(nh);
    }
    if (it < Math.round(iterations * 0.4)) {
      // Early rounds: fit a similarity to the matches (rigid ICP with scale), so a turned or shifted scan converges.
      const tgt = new Float64Array(N * 3), w = new Float64Array(N);
      for (let i = 0; i < N; i++) { for (let k = 0; k < 3; k++) tgt[i * 3 + k] = cur[i * 3 + k] + disp[i * 3 + k]; w[i] = 1; }
      const sim = hornSimilarity(cur, tgt, w);
      const nx = new Float64Array(N * 3);
      for (let i = 0; i < N; i++) { const p = applySim(sim, cur, i); nx.set(p, i * 3); }
      cur = nx;
      continue;
    }
    for (let j = 0; j < N * 3; j++) cur[j] += 0.8 * disp[j];
  }
  return { positions: cur, meanDistanceCm: meanD, matched };
}

/** Distance (cm) from each point to the nearest sampled point of the scan surface (any normal). */
export function distanceToScan(positions: ArrayLike<number>, scan: ScanMesh, samples = 60000): Float64Array {
  const { points } = sampleSurface(scan, samples);
  const grid = new Grid(points, 0.4);
  const n = positions.length / 3;
  const out = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n; i++) {
    for (const r of [0.4, 1, 3, 8]) {
      const q = grid.nearest(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2], null, 0, 0, 0, r, -2);
      if (q >= 0) { out[i] = Math.hypot(points[q * 3] - positions[i * 3], points[q * 3 + 1] - positions[i * 3 + 1], points[q * 3 + 2] - positions[i * 3 + 2]); break; }
    }
  }
  return out;
}
