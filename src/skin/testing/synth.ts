/**
 * Synthetic skin texture generator for the skin tests: seeded, realistic-ish frequency content
 * (shading, blotches, pores, noise) on the canonical UV layout, plus helpers to inject spots,
 * hairs and moles and to measure band energies. Test-only (not imported by the app).
 */
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES, CANONICAL_UVS } from '../../data/canonicalFace';
import { createImage, type RGBAImage } from '../../core/image';
import type { FaceModel } from '../../core/types';
import { gaussianBlur } from '../filters';

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rng: () => number): number {
  const u = Math.max(1e-9, rng()), v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function noisePlane(rng: () => number, w: number, h: number, sigma: number, std: number): Float32Array {
  const p = new Float32Array(w * h);
  for (let i = 0; i < p.length; i++) p[i] = gauss(rng);
  const b = gaussianBlur(p, w, h, sigma);
  let s = 0;
  for (let i = 0; i < b.length; i++) s += b[i] * b[i];
  const k = std / Math.sqrt(s / b.length);
  for (let i = 0; i < b.length; i++) b[i] *= k;
  return b;
}

export interface SkinFields { r: Float32Array; g: Float32Array; b: Float32Array; size: number }

/** Clean synthetic skin: shading + mid blotches (luma & redness) + pores + fine noise. */
export function makeSkin(size = 1024, seed = 7): SkinFields {
  const rng = mulberry32(seed);
  const n = size * size;
  const r = new Float32Array(n), g = new Float32Array(n), b = new Float32Array(n);
  const blotchY = noisePlane(rng, size, size, 7, 2.5);
  const blotchRed = noisePlane(rng, size, size, 9, 1.8);
  const fine = noisePlane(rng, size, size, 0.6, 2.5);
  // Pores: sparse small dark dots.
  const pores = new Float32Array(n);
  for (let k = 0; k < n / 14; k++) {
    const i = Math.floor(rng() * n);
    pores[i] -= 10 + 6 * rng();
  }
  const poreB = gaussianBlur(pores, size, size, 0.7);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = y * size + x;
      const shade = 8 * Math.sin(x / 170) + 6 * Math.cos(y / 210);
      const lum = shade + blotchY[i] + fine[i] + poreB[i] * 2.2;
      const red = blotchRed[i];
      r[i] = 200 + lum + red * 0.67;
      g[i] = 152 + lum - red * 0.33;
      b[i] = 132 + lum - red * 0.33;
    }
  }
  return { r, g, b, size };
}

export function toImage(f: SkinFields): RGBAImage {
  const img = createImage(f.size, f.size);
  for (let i = 0; i < f.size * f.size; i++) {
    img.data[i * 4] = f.r[i]; img.data[i * 4 + 1] = f.g[i]; img.data[i * 4 + 2] = f.b[i]; img.data[i * 4 + 3] = 255;
  }
  return img;
}

export interface Spot { x: number; y: number; r: number }

/** Inflamed spot: red and slightly darker, smooth Gaussian-like profile reaching ~13% at radius r. */
export function addRedSpot(f: SkinFields, s: Spot, strength = 1): void {
  stamp(f, s, (w) => [24 * w * strength, -14 * w * strength, -9 * w * strength]);
}

/** Mole / beauty mark: dark brown, compact. */
export function addMole(f: SkinFields, s: Spot): void {
  stamp(f, s, (w) => [-85 * w, -90 * w, -85 * w]);
}

function stamp(f: SkinFields, s: Spot, fn: (w: number) => [number, number, number]): void {
  const R = Math.ceil(s.r * 2.5);
  for (let y = Math.max(0, Math.floor(s.y - R)); y <= Math.min(f.size - 1, Math.ceil(s.y + R)); y++) {
    for (let x = Math.max(0, Math.floor(s.x - R)); x <= Math.min(f.size - 1, Math.ceil(s.x + R)); x++) {
      const d2 = ((x - s.x) ** 2 + (y - s.y) ** 2) / (s.r * s.r);
      const w = Math.exp(-2 * d2);
      if (w < 1e-3) continue;
      const [dr, dg, db] = fn(w);
      const i = y * f.size + x;
      f.r[i] += dr; f.g[i] += dg; f.b[i] += db;
    }
  }
}

/** Thin dark line (hair / wrinkle), anti-aliased, `width` px. */
export function addLine(f: SkinFields, x0: number, y0: number, x1: number, y1: number, width: number, depth: number): void {
  const minX = Math.max(0, Math.floor(Math.min(x0, x1) - 3)), maxX = Math.min(f.size - 1, Math.ceil(Math.max(x0, x1) + 3));
  const minY = Math.max(0, Math.floor(Math.min(y0, y1) - 3)), maxY = Math.min(f.size - 1, Math.ceil(Math.max(y0, y1) + 3));
  const dx = x1 - x0, dy = y1 - y0, l2 = dx * dx + dy * dy;
  for (let y = minY; y <= maxY; y++) {
    for (let x = minX; x <= maxX; x++) {
      const t = Math.max(0, Math.min(1, ((x - x0) * dx + (y - y0) * dy) / l2));
      const d = Math.hypot(x0 + t * dx - x, y0 + t * dy - y);
      const w = Math.max(0, Math.min(1, width / 2 + 0.5 - d));
      if (w <= 0) continue;
      const i = y * f.size + x;
      f.r[i] -= depth * w; f.g[i] -= depth * w * 1.05; f.b[i] -= depth * w * 1.05;
    }
  }
}

export function makeModel(texture: RGBAImage, coverage?: Uint8Array): FaceModel {
  return {
    positions: new Float32Array(CANONICAL_POSITIONS),
    uvs: new Float32Array(CANONICAL_UVS),
    triangles: new Uint16Array(CANONICAL_TRIANGLES),
    texture,
    coverage: coverage ?? new Uint8Array(texture.width * texture.height).fill(255),
    source: 'sample',
    stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 },
  };
}

/** Planes Y and redness of an RGBA image. */
export function lumaRed(img: RGBAImage): { Y: Float32Array; A: Float32Array } {
  const n = img.width * img.height;
  const Y = new Float32Array(n), A = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = img.data[i * 4], g = img.data[i * 4 + 1], b = img.data[i * 4 + 2];
    Y[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    A[i] = r - 0.5 * (g + b);
  }
  return { Y, A };
}

/** Mean of `plane` over the annulus [r0, r1] around (cx, cy) (r0 = 0 for a disk). */
export function ringMean(plane: Float32Array, size: number, cx: number, cy: number, r0: number, r1: number): number {
  let s = 0, n = 0;
  forRing(size, cx, cy, r0, r1, (i) => { s += plane[i]; n++; });
  return n ? s / n : 0;
}

/** RMS of `plane` over the annulus. */
export function ringRms(plane: Float32Array, size: number, cx: number, cy: number, r0: number, r1: number): number {
  let s = 0, n = 0;
  forRing(size, cx, cy, r0, r1, (i) => { s += plane[i] * plane[i]; n++; });
  return n ? Math.sqrt(s / n) : 0;
}

export function forRing(size: number, cx: number, cy: number, r0: number, r1: number, fn: (i: number) => void): void {
  for (let y = Math.max(0, Math.floor(cy - r1)); y <= Math.min(size - 1, Math.ceil(cy + r1)); y++) {
    for (let x = Math.max(0, Math.floor(cx - r1)); x <= Math.min(size - 1, Math.ceil(cx + r1)); x++) {
      const d = Math.hypot(x - cx, y - cy);
      if (d >= r0 && d <= r1) fn(y * size + x);
    }
  }
}

/** High-pass (plane - G_sigma(plane)). */
export function highPass(plane: Float32Array, size: number, sigma: number): Float32Array {
  const lo = gaussianBlur(plane, size, size, sigma);
  const out = new Float32Array(plane.length);
  for (let i = 0; i < plane.length; i++) out[i] = plane[i] - lo[i];
  return out;
}

/** Band-pass G_s1 - G_s2. */
export function bandPass(plane: Float32Array, size: number, s1: number, s2: number): Float32Array {
  const a = gaussianBlur(plane, size, size, s1), b = gaussianBlur(plane, size, size, s2);
  for (let i = 0; i < a.length; i++) a[i] -= b[i];
  return a;
}

/**
 * Pick `count` spot centres on solid skin (mask weight 1 over a disk of `clearance`),
 * at least `minDist` apart and away from `exclude` points.
 */
export function pickSkinPoints(
  weight: Float32Array, size: number, count: number, rng: () => number,
  clearance = 30, minDist = 60, exclude: { x: number; y: number; d: number }[] = [],
): { x: number; y: number }[] {
  const pts: { x: number; y: number }[] = [];
  let guard = 0;
  while (pts.length < count && guard++ < 200000) {
    const x = Math.floor(rng() * size), y = Math.floor(rng() * size);
    let ok = weight[y * size + x] >= 0.999;
    for (let a = 0; a < 8 && ok; a++) {
      const xx = Math.round(x + Math.cos((a * Math.PI) / 4) * clearance), yy = Math.round(y + Math.sin((a * Math.PI) / 4) * clearance);
      if (xx < 0 || yy < 0 || xx >= size || yy >= size || weight[yy * size + xx] < 0.999) ok = false;
    }
    for (const p of pts) if (ok && Math.hypot(p.x - x, p.y - y) < minDist) ok = false;
    for (const e of exclude) if (ok && Math.hypot(e.x - x, e.y - y) < e.d) ok = false;
    if (ok) pts.push({ x, y });
  }
  return pts;
}
