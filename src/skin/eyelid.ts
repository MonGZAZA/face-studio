/**
 * Double-eyelid crease (ตาสองชั้น), drawn into the skin texture.
 *
 * The supratarsal fold is far below the resolution of the 468-vertex mesh, so instead of moving
 * geometry we paint what the eye reads as a crease: a thin soft shadow line following the upper
 * lid margin at a set height, a slightly brighter lid "platform" below it, and a faint overhang
 * shadow above it. The crease is tapered (lower at the inner corner, higher toward the outer
 * corner), the most common natural and surgical shape in Asian blepharoplasty.
 *
 * Pure: operates on an RGBA buffer + the model's UVs, so it runs in Node tests and the worker.
 */
import type { RGBAImage } from '../core/image';
import { uvToTexel } from './uv';

/** Upper-lid landmark chains, inner corner -> outer corner (subject left / right). */
const UPPER_LID_LEFT = [362, 398, 384, 385, 386, 387, 388, 466, 263];
const UPPER_LID_RIGHT = [133, 173, 157, 158, 159, 160, 161, 246, 33];

interface Lid { pts: [number, number][]; normals: [number, number][]; t: number[]; eyeW: number }

export interface EyelidCrease {
  /** Applies the crease in place. `strength` 0..1 (0 = no change). */
  apply(img: RGBAImage, strength: number): void;
}

export function createEyelidCrease(uvs: Float32Array, width: number, height: number): EyelidCrease {
  const lids = [UPPER_LID_LEFT, UPPER_LID_RIGHT].map((ids) => buildLid(ids, uvs, width, height));

  function apply(img: RGBAImage, strength: number): void {
    const s = Math.min(1, Math.max(0, strength));
    if (s <= 0.001) return;
    for (const lid of lids) paintLid(img, lid, s);
  }
  return { apply };
}

function buildLid(ids: number[], uvs: Float32Array, W: number, H: number): Lid {
  const raw = ids.map((i) => { const p = uvToTexel(uvs[i * 2], uvs[i * 2 + 1], W, H); return [p.x, p.y] as [number, number]; });
  // Densify with Catmull-Rom so the crease is a smooth curve, not a polyline of 9 points.
  const pts: [number, number][] = [];
  for (let i = 0; i < raw.length - 1; i++) {
    const p0 = raw[Math.max(0, i - 1)], p1 = raw[i], p2 = raw[i + 1], p3 = raw[Math.min(raw.length - 1, i + 2)];
    for (let k = 0; k < 8; k++) {
      const t = k / 8, t2 = t * t, t3 = t2 * t;
      const f = (a: number, b: number, c: number, d: number) =>
        0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (-a + 3 * b - 3 * c + d) * t3);
      pts.push([f(p0[0], p1[0], p2[0], p3[0]), f(p0[1], p1[1], p2[1], p3[1])]);
    }
  }
  pts.push(raw[raw.length - 1]);
  // Arc-length parameter 0 (inner) .. 1 (outer) and upward normals (texture y grows downward).
  const t: number[] = [0];
  for (let i = 1; i < pts.length; i++) t.push(t[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
  const len = t[t.length - 1] || 1;
  for (let i = 0; i < t.length; i++) t[i] /= len;
  const normals = pts.map((_, i) => {
    const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)];
    let nx = -(b[1] - a[1]), ny = b[0] - a[0];
    const l = Math.hypot(nx, ny) || 1;
    nx /= l; ny /= l;
    if (ny > 0) { nx = -nx; ny = -ny; } // point up (toward the brow)
    return [nx, ny] as [number, number];
  });
  const eyeW = Math.hypot(raw[raw.length - 1][0] - raw[0][0], raw[raw.length - 1][1] - raw[0][1]);
  return { pts, normals, t, eyeW };
}

const smooth = (x: number) => { const c = Math.min(1, Math.max(0, x)); return c * c * (3 - 2 * c); };

function paintLid(img: RGBAImage, lid: Lid, s: number): void {
  const { width: W, height: H, data } = img;
  const { pts, normals, t, eyeW } = lid;
  // Crease height above the lash line: ~1.5 mm at low strength up to ~3 mm (eye width ~28 mm).
  const Hmax = eyeW * (0.04 + 0.045 * s);
  const height = (u: number) => Hmax * (0.45 + 0.55 * smooth(u * 1.4));
  const ends = (u: number) => smooth(u / 0.22) * smooth((1 - u) / 0.16);
  const sigmaLine = Math.max(1.1, eyeW * 0.018);
  const crease = pts.map((p, i) => {
    const h = height(t[i]);
    return [p[0] + normals[i][0] * h, p[1] + normals[i][1] * h] as [number, number];
  });

  // Bounding box of the band between the lash line and a little above the crease.
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const p of [...pts, ...crease]) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); }
  const pad = Math.ceil(sigmaLine * 6 + Hmax * 0.5);
  const bx0 = Math.max(0, Math.floor(x0 - pad)), bx1 = Math.min(W - 1, Math.ceil(x1 + pad));
  const by0 = Math.max(0, Math.floor(y0 - pad)), by1 = Math.min(H - 1, Math.ceil(y1 + pad));

  for (let y = by0; y <= by1; y++) {
    for (let x = bx0; x <= bx1; x++) {
      // Nearest point on the crease polyline: signed distance (+ = above the crease) and its parameter.
      let best = Infinity, sd = 0, u = 0, hAt = 0;
      for (let i = 0; i < crease.length - 1; i++) {
        const a = crease[i], b = crease[i + 1];
        const ex = b[0] - a[0], ey = b[1] - a[1];
        const l2 = ex * ex + ey * ey || 1;
        const k = Math.min(1, Math.max(0, ((x - a[0]) * ex + (y - a[1]) * ey) / l2));
        const px = a[0] + k * ex, py = a[1] + k * ey;
        const d = Math.hypot(x - px, y - py);
        if (d < best) {
          best = d;
          const n = normals[i];
          sd = (x - px) * n[0] + (y - py) * n[1];
          u = t[i] + k * (t[i + 1] - t[i]);
          hAt = height(u);
        }
      }
      if (best > pad) continue;
      const e = ends(u) * s;
      if (e <= 0) continue;
      // Thin shadow on the fold line, faint overhang shadow above, brighter lid platform below.
      const line = Math.exp(-(sd * sd) / (2 * sigmaLine * sigmaLine));
      const over = sd > 0 ? Math.exp(-(sd * sd) / (2 * (3 * sigmaLine) ** 2)) : 0;
      const platform = sd < 0 && -sd < hAt ? smooth(-sd / (2 * sigmaLine)) * smooth((hAt + sd) / (2 * sigmaLine)) : 0;
      const f = 1 - e * (0.18 * line + 0.05 * over) + e * 0.02 * platform;
      if (Math.abs(f - 1) < 1e-3) continue;
      const p = (y * W + x) * 4;
      data[p] = data[p] * f;
      data[p + 1] = data[p + 1] * f;
      data[p + 2] = data[p + 2] * f;
    }
  }
}
