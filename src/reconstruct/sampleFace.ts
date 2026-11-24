/**
 * Procedural demo face (no photo): a slightly personalised canonical shape plus a hand-tuned, painted UV
 * texture -- warm medium Southeast-Asian skin with low-frequency colour variation, pores, rosy cheeks,
 * soft lips, brushed brows, gentle shading and natural eyes -- and ~10 small blemishes for the skin tools.
 * Fully deterministic (seeded hash noise), pure (Node-testable). The texture is cached; each call returns
 * fresh copies so callers may mutate their FaceModel freely.
 */
import type { FaceModel } from '../core/types';
import { TEXTURE_SIZE } from '../core/types';
import type { RGBAImage } from '../core/image';
import { LM } from '../core/landmarks';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES, CANONICAL_UVS, MIRROR_MAP, VERTEX_COUNT } from '../data/canonicalFace';
import { clamp, mulberry32, smoothstep } from './math';
import { getTexelRaster } from './raster';

// ---------------------------------------------------------------------------------------------
// Noise
// ---------------------------------------------------------------------------------------------

function hash2(x: number, y: number, seed: number): number {
  let h = Math.imul(x | 0, 0x27d4eb2d) ^ Math.imul(y | 0, 0x165667b1) ^ Math.imul(seed | 0, 0x9e3779b1);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

/** Smooth value noise in [0, 1] (quintic interpolation of lattice hashes). */
function valueNoise(x: number, y: number, seed: number): number {
  const ix = Math.floor(x), iy = Math.floor(y);
  const fx = x - ix, fy = y - iy;
  const ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10), uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10);
  const a = hash2(ix, iy, seed), b = hash2(ix + 1, iy, seed), c = hash2(ix, iy + 1, seed), d = hash2(ix + 1, iy + 1, seed);
  return (a + (b - a) * ux) * (1 - uy) + (c + (d - c) * ux) * uy;
}

/** Fractal noise centred on 0, roughly in [-0.5, 0.5]. */
function fbm(x: number, y: number, octaves: number, seed: number): number {
  let sum = 0, amp = 0.5, norm = 0, f = 1;
  for (let o = 0; o < octaves; o++) {
    sum += amp * (valueNoise(x * f, y * f, seed + o * 101) - 0.5);
    norm += amp; amp *= 0.5; f *= 2.03;
  }
  return sum / norm;
}

// ---------------------------------------------------------------------------------------------
// Geometry helpers in texel space
// ---------------------------------------------------------------------------------------------

type P2 = [number, number];

/** Texel-space position of a landmark's UV (row 0 = v 1). */
function texPt(i: number, S: number): P2 {
  return [CANONICAL_UVS[i * 2] * S, (1 - CANONICAL_UVS[i * 2 + 1]) * S];
}

/** Signed distance to a closed polygon (negative inside). */
function sdPolygon(px: number, py: number, poly: P2[]): number {
  let d = Infinity, sign = 1;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [ax, ay] = poly[j], [bx, by] = poly[i];
    const ex = bx - ax, ey = by - ay, wx = px - ax, wy = py - ay;
    const t = clamp((wx * ex + wy * ey) / (ex * ex + ey * ey || 1), 0, 1);
    const dx = wx - ex * t, dy = wy - ey * t;
    d = Math.min(d, dx * dx + dy * dy);
    const c1 = py >= ay, c2 = py < by, c3 = ex * wy > ey * wx;
    if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) sign = -sign;
  }
  return sign * Math.sqrt(d);
}

/** Distance to an open polyline and the arc-length parameter (0..1) of the closest point. */
function polylineDist(px: number, py: number, line: P2[]): { d: number; t: number } {
  let best = Infinity, bestT = 0, acc = 0;
  const lens: number[] = [];
  let total = 0;
  for (let i = 0; i + 1 < line.length; i++) { const l = Math.hypot(line[i + 1][0] - line[i][0], line[i + 1][1] - line[i][1]); lens.push(l); total += l; }
  for (let i = 0; i + 1 < line.length; i++) {
    const [ax, ay] = line[i], [bx, by] = line[i + 1];
    const ex = bx - ax, ey = by - ay;
    const t = clamp(((px - ax) * ex + (py - ay) * ey) / (ex * ex + ey * ey || 1), 0, 1);
    const d = Math.hypot(px - ax - ex * t, py - ay - ey * t);
    if (d < best) { best = d; bestT = (acc + t * lens[i]) / (total || 1); }
    acc += lens[i];
  }
  return { d: best, t: bestT };
}

function bbox(pts: P2[], margin: number, S: number): [number, number, number, number] {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of pts) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  return [Math.max(0, Math.floor(x0 - margin)), Math.max(0, Math.floor(y0 - margin)), Math.min(S - 1, Math.ceil(x1 + margin)), Math.min(S - 1, Math.ceil(y1 + margin))];
}

// ---------------------------------------------------------------------------------------------
// Painter
// ---------------------------------------------------------------------------------------------

class Painter {
  readonly r: Float32Array; readonly g: Float32Array; readonly b: Float32Array;
  constructor(readonly S: number) {
    const n = S * S;
    this.r = new Float32Array(n); this.g = new Float32Array(n); this.b = new Float32Array(n);
  }
  blend(i: number, c: readonly number[], a: number): void {
    if (a <= 0) return;
    if (a > 1) a = 1;
    this.r[i] += (c[0] - this.r[i]) * a; this.g[i] += (c[1] - this.g[i]) * a; this.b[i] += (c[2] - this.b[i]) * a;
  }
  /** Multiply by (1 + a * (f - 1)) per channel. */
  tint(i: number, f: readonly number[], a: number): void {
    if (a <= 0) return;
    this.r[i] *= 1 + a * (f[0] - 1); this.g[i] *= 1 + a * (f[1] - 1); this.b[i] *= 1 + a * (f[2] - 1);
  }
  /** Calls fn(index, dx, dy) for texels within `radius` of (cx, cy). */
  around(cx: number, cy: number, radius: number, fn: (i: number, dx: number, dy: number) => void): void {
    const S = this.S;
    const x0 = Math.max(0, Math.floor(cx - radius)), x1 = Math.min(S - 1, Math.ceil(cx + radius));
    const y0 = Math.max(0, Math.floor(cy - radius)), y1 = Math.min(S - 1, Math.ceil(cy + radius));
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) fn(y * S + x, x + 0.5 - cx, y + 0.5 - cy);
  }
  /** Gaussian tint blob, optionally elliptical (sx, sy are 1-sigma radii). */
  blob(cx: number, cy: number, sx: number, sy: number, f: readonly number[], strength: number): void {
    this.around(cx, cy, 3 * Math.max(sx, sy), (i, dx, dy) => {
      const e = (dx * dx) / (sx * sx) + (dy * dy) / (sy * sy);
      if (e < 9) this.tint(i, f, strength * Math.exp(-0.5 * e));
    });
  }
  /** Gaussian tint band along a polyline. `profile(t)` scales strength along the line (0..1). */
  band(line: P2[], sigma: number, f: readonly number[], strength: number, profile: (t: number) => number = () => 1): void {
    const [x0, y0, x1, y1] = bbox(line, 3 * sigma, this.S);
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const { d, t } = polylineDist(x + 0.5, y + 0.5, line);
        if (d > 3 * sigma) continue;
        this.tint(y * this.S + x, f, strength * profile(t) * Math.exp(-0.5 * (d * d) / (sigma * sigma)));
      }
    }
  }
  /** Soft anti-aliased disc stamp. */
  stamp(cx: number, cy: number, radius: number, c: readonly number[], a: number): void {
    this.around(cx, cy, radius + 1, (i, dx, dy) => {
      const cov = clamp(radius + 0.5 - Math.hypot(dx, dy), 0, 1);
      if (cov > 0) this.blend(i, c, a * cov);
    });
  }
}

const pts = (idx: readonly number[], S: number): P2[] => idx.map((i) => texPt(i, S));

/** Chaikin corner cutting on a closed polygon: rounds the straight landmark segments into soft curves. */
function chaikin(poly: P2[], iterations: number): P2[] {
  let cur = poly;
  for (let it = 0; it < iterations; it++) {
    const next: P2[] = [];
    for (let i = 0; i < cur.length; i++) {
      const a = cur[i], b = cur[(i + 1) % cur.length];
      next.push(lerp2(a, b, 0.25), lerp2(a, b, 0.75));
    }
    cur = next;
  }
  return cur;
}
const lerp2 = (a: P2, b: P2, t: number): P2 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];

// Eye contour halves (inner corner -> outer corner).
const EYES = [
  { upper: [362, 398, 384, 385, 386, 387, 388, 466, 263], lower: [362, 382, 381, 380, 374, 373, 390, 249, 263], ring: LM.eyeLeft, top: 386, bottom: 374, side: 1 },
  { upper: [133, 173, 157, 158, 159, 160, 161, 246, 33], lower: [133, 155, 154, 153, 145, 144, 163, 7, 33], ring: LM.eyeRight, top: 159, bottom: 145, side: -1 },
];
// Brows: lower contour (outer -> inner) and upper contour (outer -> inner).
const BROWS = [
  { lower: [276, 283, 282, 295, 285], upper: [300, 293, 334, 296, 336], side: 1 },
  { lower: [46, 53, 52, 65, 55], upper: [70, 63, 105, 66, 107], side: -1 },
];

// Colour palette (sRGB 0..255).
const SKIN = [206, 160, 128];
const LIP = [178, 100, 92];
const BROW_HAIR = [52, 36, 28];
const LASH = [30, 22, 20];
const SCLERA = [216, 206, 197];
const IRIS_DARK = [52, 32, 21];
const IRIS_LIGHT = [112, 74, 46];

function paintSkinBase(p: Painter): void {
  const S = p.S;
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const i = y * S + x;
      const u = x / S, v = y / S;
      // Low-frequency mottling: luminance +-3%, and a separate warm/cool hue drift.
      const lum = 1 + 0.06 * fbm(u * 7, v * 7, 3, 11);
      const warm = 0.05 * fbm(u * 5 + 3.1, v * 5 + 7.7, 2, 23);
      // Forehead slightly lighter/yellower, lower face a touch deeper.
      const vertical = 0.015 * (0.5 - v);
      p.r[i] = SKIN[0] * (lum + vertical) * (1 + warm * 0.4);
      p.g[i] = SKIN[1] * (lum + vertical) * (1 - warm * 0.15);
      p.b[i] = SKIN[2] * (lum + vertical * 1.4) * (1 - warm * 0.5);
    }
  }
}

function paintRegions(p: Painter): void {
  const S = p.S;
  const ROSY = [1.07, 0.93, 0.93];
  const SHADE = [0.9, 0.88, 0.9];
  const COOL_SHADE = [0.91, 0.88, 0.94];
  // Cheeks: soft blush slightly outward and up from the cheek landmarks.
  for (const [cheek, cheekbone, s] of [[LM.cheekLeft, LM.cheekboneLeft, 1], [LM.cheekRight, LM.cheekboneRight, -1]] as const) {
    const c = lerp2(texPt(cheek, S), texPt(cheekbone, S), 0.3);
    p.blob(c[0] + s * 4, c[1] - 6, 0.085 * S, 0.06 * S, ROSY, 0.75);
  }
  // Nose tip and alae: a little rosier.
  const tip = texPt(LM.noseTip, S);
  p.blob(tip[0], tip[1] + 4, 0.035 * S, 0.03 * S, ROSY, 0.45);
  for (const a of [LM.alaLeft, LM.alaRight]) { const q = texPt(a, S); p.blob(q[0], q[1], 0.018 * S, 0.016 * S, ROSY, 0.5); }
  // Chin: faint warmth.
  const chin = texPt(LM.chinFront[1], S);
  p.blob(chin[0], chin[1], 0.05 * S, 0.035 * S, ROSY, 0.25);

  // Under-eye: a soft cool shadow band just below the lower lid.
  for (const e of EYES) {
    const line = pts(e.lower, S).map(([x, y]) => [x, y + 0.016 * S] as P2);
    p.band(line, 0.011 * S, COOL_SHADE, 0.65, (t) => Math.sin(Math.PI * clamp(t, 0, 1)) * 0.8 + 0.2);
    // Upper lid: slightly deeper, pinker skin, and a soft crease above the lid.
    const lid = pts(e.upper, S).map(([x, y]) => [x, y - 0.012 * S] as P2);
    p.band(lid, 0.009 * S, [0.96, 0.9, 0.9], 0.6, (t) => Math.sin(Math.PI * clamp(t, 0, 1)));
    const crease = pts(e.upper, S).map(([x, y]) => [x, y - 0.024 * S] as P2);
    p.band(crease, 0.004 * S, SHADE, 0.45, (t) => smoothstep(0.05, 0.4, t) * (1 - smoothstep(0.85, 1, t)));
  }
  // Nasolabial folds: from beside the nostril wing to beyond the mouth corner.
  for (const [ala, corner, s] of [[LM.alaLeft, LM.mouthCornerLeft, 1], [LM.alaRight, LM.mouthCornerRight, -1]] as const) {
    const a = texPt(ala, S), c = texPt(corner, S);
    const line: P2[] = [[a[0] + s * 0.012 * S, a[1] + 0.004 * S], [lerp2(a, c, 0.55)[0] + s * 0.03 * S, lerp2(a, c, 0.55)[1]], [c[0] + s * 0.022 * S, c[1] + 0.012 * S]];
    p.band(line, 0.011 * S, SHADE, 0.32, (t) => 1 - 0.7 * smoothstep(0.5, 1, t));
  }
  // Nose: soft side shading with a faint highlight along the bridge.
  const dorsum = pts(LM.noseDorsum.slice(0, 6), S);
  for (const s of [1, -1]) p.band(dorsum.map(([x, y]) => [x + s * 0.026 * S, y] as P2), 0.013 * S, SHADE, 0.18);
  p.band(dorsum, 0.008 * S, [1.04, 1.035, 1.03], 0.45);
  // Corners of the mouth: tiny shadow.
  for (const c of [LM.mouthCornerLeft, LM.mouthCornerRight]) { const q = texPt(c, S); p.blob(q[0], q[1], 0.006 * S, 0.006 * S, SHADE, 0.6); }
  // Philtrum: subtle shadow groove either side of the midline above the upper lip.
  const sub = texPt(LM.subnasale, S), lipTop = texPt(LM.upperLipTop, S);
  for (const s of [1, -1]) p.band([[sub[0] + s * 0.006 * S, sub[1]], [lipTop[0] + s * 0.009 * S, lipTop[1]]], 0.004 * S, SHADE, 0.18);
}

function paintLips(p: Painter): void {
  const S = p.S;
  const outer = chaikin(pts(LM.lipsOuter, S), 2);
  const inner = chaikin(pts(LM.lipsInner, S), 3);
  const cornerL = texPt(LM.mouthCornerLeft, S), cornerR = texPt(LM.mouthCornerRight, S);
  const top = texPt(LM.upperLipTop, S), bottom = texPt(LM.lowerLipBottom, S);
  const midY = (texPt(LM.upperLipInner, S)[1] + texPt(LM.lowerLipInner, S)[1]) / 2;
  const [x0, y0, x1, y1] = bbox(outer, 8, S);
  const feather = 0.0032 * S;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const px = x + 0.5, py = y + 0.5;
      const sd = sdPolygon(px, py, outer);
      const m = 1 - smoothstep(-feather, feather, sd);
      if (m <= 0) continue;
      const i = y * S + x;
      const upper = py < midY;
      // Vertical lip lines and a soft highlight on the centre of the lower lip.
      const lines = 0.05 * (valueNoise(px * 0.45, py * 0.06, 71) - 0.5);
      const hx = (px - bottom[0]) / (0.06 * S), hy = (py - (midY * 0.45 + bottom[1] * 0.55)) / (0.012 * S);
      const highlight = upper ? 0 : 0.09 * Math.exp(-0.5 * (hx * hx + hy * hy));
      const shade = upper ? 0.93 - 0.04 * smoothstep(top[1], midY, py) : 1;
      const k = shade * (1 + lines + highlight);
      p.blend(i, [LIP[0] * k, LIP[1] * k, LIP[2] * k], 0.78 * m);
      // Line between the lips (the mesh is closed over the mouth): a thin soft seam along the inner contour,
      // fading out toward the corners.
      const sdi = sdPolygon(px, py, inner);
      const across = Math.min(Math.abs(sdi), Math.abs(py - midY));
      const alongT = clamp((px - cornerR[0]) / (cornerL[0] - cornerR[0] || 1), 0, 1);
      const fade = Math.sin(Math.PI * alongT) ** 0.6;
      const seam = Math.exp(-0.5 * (across / (0.0014 * S)) ** 2) * (sdi < 0.003 * S ? 1 : 0) * fade;
      p.blend(i, [112, 56, 52], 0.55 * seam * m);
    }
  }
}

function paintBrows(p: Painter, rand: () => number): void {
  const S = p.S;
  for (const brow of BROWS) {
    const lower = pts(brow.lower, S), upper = pts(brow.upper, S);
    // Slightly slimmer than the landmark contour, which tends to include the brow ridge.
    const shrink = (a: P2, b: P2, f: number): P2 => lerp2(a, b, f);
    const lo = lower.map((q, k) => shrink(q, upper[k], 0.12));
    const up = upper.map((q, k) => shrink(q, lower[k], 0.18));
    const poly: P2[] = [...lo, ...up.slice().reverse()];
    const centre = lo.map((q, k) => lerp2(q, up[k], 0.5)); // outer -> inner
    const [x0, y0, x1, y1] = bbox(poly, 6, S);
    // Soft base tone so the brow reads as a whole; denser in the body, airy at the head, thin tail.
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const sd = sdPolygon(x + 0.5, y + 0.5, poly);
        const m = 1 - smoothstep(-3, 3.5, sd);
        if (m <= 0) continue;
        const { t } = polylineDist(x + 0.5, y + 0.5, centre); // 0 = tail, 1 = head
        const density = 0.42 * smoothstep(0, 0.22, t) * (1 - 0.5 * smoothstep(0.78, 1, t));
        p.blend(y * S + x, BROW_HAIR, density * m);
      }
    }
    // Individual hairs: short strokes growing up at the head and sweeping outward along the body.
    const ys = poly.map((q) => q[1]), xs = poly.map((q) => q[0]);
    const bx0 = Math.min(...xs), bx1 = Math.max(...xs), by0 = Math.min(...ys), by1 = Math.max(...ys);
    let placed = 0;
    for (let tries = 0; placed < 650 && tries < 9000; tries++) {
      const sx = bx0 + rand() * (bx1 - bx0), sy = by0 + rand() * (by1 - by0);
      if (sdPolygon(sx, sy, poly) > -1) continue;
      const { t } = polylineDist(sx, sy, centre);
      // Direction: toward the tail (outward = brow.side in +x), lifting upward more near the head.
      const tailDir = [centre[0][0] - centre[centre.length - 1][0], centre[0][1] - centre[centre.length - 1][1]];
      const tl = Math.hypot(tailDir[0], tailDir[1]) || 1;
      const lift = 0.25 + 0.9 * smoothstep(0.65, 1, t);
      let dx = tailDir[0] / tl, dy = tailDir[1] / tl - lift;
      dx += (rand() - 0.5) * 0.35; dy += (rand() - 0.5) * 0.25;
      const dl = Math.hypot(dx, dy) || 1;
      dx /= dl; dy /= dl;
      const len = (0.011 + 0.008 * rand()) * S * (t > 0.85 ? 0.7 : 1);
      const alpha = 0.2 + 0.22 * rand();
      const steps = Math.ceil(len / 0.6);
      for (let k = 0; k <= steps; k++) {
        const f = k / steps;
        // Hairs taper toward their tips.
        p.stamp(sx + dx * len * f, sy + dy * len * f, 0.55 * (1 - 0.5 * f), BROW_HAIR, alpha * (1 - 0.4 * f));
      }
      placed++;
    }
  }
}

function paintEyes(p: Painter): void {
  const S = p.S;
  for (const e of EYES) {
    const ring = pts(e.ring, S);
    const upper = pts(e.upper, S), lower = pts(e.lower, S);
    const top = texPt(e.top, S), bottom = texPt(e.bottom, S);
    const inner = upper[0], outer = upper[upper.length - 1];
    const c: P2 = [(top[0] + bottom[0]) / 2, (top[1] + bottom[1]) / 2 + 0.002 * S];
    const R = 0.0285 * S; // ~1.17 cm iris diameter
    const [x0, y0, x1, y1] = bbox(ring, 4, S);
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const px = x + 0.5, py = y + 0.5;
        const sd = sdPolygon(px, py, ring);
        const m = 1 - smoothstep(-1.2, 1.2, sd);
        if (m <= 0) continue;
        const i = y * S + x;
        // Sclera: warm off-white, pinker and darker toward the corners.
        const toCorner = Math.min(Math.hypot(px - inner[0], py - inner[1]), Math.hypot(px - outer[0], py - outer[1])) / (0.03 * S);
        const cornerness = 1 - smoothstep(0.2, 1.2, toCorner);
        let col = [
          SCLERA[0] - 18 * cornerness, SCLERA[1] - 50 * cornerness, SCLERA[2] - 48 * cornerness,
        ];
        // Iris with radial fibres, a darker limbal ring and the pupil.
        const dx = px - c[0], dy = py - c[1];
        const r = Math.hypot(dx, dy) / R;
        if (r < 1.08) {
          const ang = Math.atan2(dy, dx);
          const fib = 0.6 * valueNoise(ang * 9, r * 2.5, 5 + e.side) + 0.4 * valueNoise(ang * 23, r * 6, 9 + e.side);
          const t = clamp(0.35 + 0.5 * fib - 0.25 * smoothstep(0.75, 1, r), 0, 1);
          let ic = [IRIS_DARK[0] + (IRIS_LIGHT[0] - IRIS_DARK[0]) * t, IRIS_DARK[1] + (IRIS_LIGHT[1] - IRIS_DARK[1]) * t, IRIS_DARK[2] + (IRIS_LIGHT[2] - IRIS_DARK[2]) * t];
          const limbal = smoothstep(0.82, 1.0, r) * 0.55;
          ic = ic.map((v) => v * (1 - limbal));
          const pupil = 1 - smoothstep(0.36, 0.42, r);
          ic = ic.map((v, k) => v * (1 - pupil) + [14, 10, 10][k] * pupil);
          const a = 1 - smoothstep(0.98, 1.08, r);
          col = col.map((v, k) => v * (1 - a) + ic[k] * a);
        }
        // Shadow cast by the upper lid and lashes onto the eyeball.
        const { d: du } = polylineDist(px, py, upper);
        const lidShadow = 1 - 0.45 * Math.exp(-du / (0.007 * S));
        col = col.map((v) => v * lidShadow);
        p.blend(i, col, m);
        // Specular highlight (light from the viewer's upper left).
        const hx = px - (c[0] - 0.34 * R), hy = py - (c[1] - 0.36 * R);
        const hl = 1 - smoothstep(0.1 * R, 0.17 * R, Math.hypot(hx, hy));
        if (hl > 0) p.blend(i, [252, 250, 246], 0.9 * hl * m);
      }
    }
    // Upper lash line: tapering dark stroke just above the upper contour, thicker toward the outer corner.
    const [lx0, ly0, lx1, ly1] = bbox(upper, 10, S);
    for (let y = ly0; y <= ly1; y++) {
      for (let x = lx0; x <= lx1; x++) {
        const px = x + 0.5, py = y + 0.5;
        const { d, t } = polylineDist(px, py, upper);
        const w = (0.0012 + 0.0032 * smoothstep(0.1, 0.9, t)) * S;
        const above = sdPolygon(px, py, ring) > -0.8;
        if (!above) continue;
        const a = (1 - smoothstep(w * 0.6, w, d)) * (0.55 + 0.4 * smoothstep(0, 0.4, t)) * (1 - smoothstep(0.96, 1.0, t) * 0.6);
        p.blend(y * S + x, LASH, a);
      }
    }
    // Lower lash line: faint and thin.
    const [bx0, by0, bx1, by1] = bbox(lower, 6, S);
    for (let y = by0; y <= by1; y++) {
      for (let x = bx0; x <= bx1; x++) {
        const px = x + 0.5, py = y + 0.5;
        const { d, t } = polylineDist(px, py, lower);
        const a = (1 - smoothstep(0.6, 1.6, d)) * 0.3 * smoothstep(0.15, 0.6, t);
        p.blend(y * S + x, [70, 48, 42], a);
      }
    }
  }
}

function paintPores(p: Painter): void {
  const S = p.S;
  const tip = texPt(LM.noseTip, S);
  const cheeks = [texPt(LM.cheekLeft, S), texPt(LM.cheekRight, S)];
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const i = y * S + x;
      // Pore density higher on the nose and central cheeks.
      const dn = Math.hypot(x - tip[0], y - tip[1]) / (0.06 * S);
      const dc = Math.min(Math.hypot(x - cheeks[0][0], y - cheeks[0][1]), Math.hypot(x - cheeks[1][0], y - cheeks[1][1])) / (0.1 * S);
      const amount = 0.55 + 0.6 * Math.exp(-dn * dn) + 0.3 * Math.exp(-dc * dc);
      const fine = valueNoise(x * 0.55, y * 0.55, 31) - 0.5;   // ~2 px grain (skin texture)
      const pore = hash2(x, y, 47) < 0.012 * amount ? -1 : 0;  // sparse tiny pits
      const f = 1 + 0.035 * fine * amount + 0.04 * pore * amount;
      p.r[i] *= f; p.g[i] *= f; p.b[i] *= f * 0.995;
    }
  }
}

interface SpotDef { at: P2; r: number; kind: 'papule' | 'pustule' | 'mark' }

function blemishSpots(S: number): SpotDef[] {
  const off = (i: number, dx: number, dy: number): P2 => { const q = texPt(i, S); return [q[0] + dx * S, q[1] + dy * S]; };
  const spots: SpotDef[] = [
    { at: off(LM.cheekLeft, 0.035, 0.03), r: 0.0099, kind: 'papule' },
    { at: off(LM.cheekLeft, -0.01, 0.065), r: 0.0080, kind: 'pustule' },
    { at: off(LM.cheekboneLeft, 0.01, 0.045), r: 0.0088, kind: 'mark' },
    { at: off(LM.cheekRight, -0.03, 0.045), r: 0.0109, kind: 'papule' },
    { at: off(LM.cheekRight, 0.02, -0.02), r: 0.0072, kind: 'papule' },
    { at: off(LM.cheekboneRight, 0.015, 0.06), r: 0.0096, kind: 'mark' },
    { at: off(LM.chinFront[1], 0.025, 0.004), r: 0.0096, kind: 'pustule' },
    { at: off(LM.chinFront[0], -0.03, -0.01), r: 0.0077, kind: 'papule' },
    { at: off(LM.forehead, 0.05, 0.012), r: 0.0083, kind: 'papule' },
    { at: off(LM.forehead, -0.065, -0.02), r: 0.0072, kind: 'mark' },
    { at: off(LM.glabella, 0.012, -0.02), r: 0.0067, kind: 'papule' },
  ];
  return spots.map((s) => ({ ...s, r: s.r * S }));
}

function paintBlemishes(p: Painter): void {
  for (const { at: [cx, cy], r, kind } of blemishSpots(p.S)) {
    if (kind === 'mark') {
      // Flat post-inflammatory mark: soft brownish patch.
      p.blob(cx, cy, r * 0.9, r * 0.8, [0.9, 0.84, 0.82], 0.8);
      continue;
    }
    // Inflamed halo, then a raised pink-red core with soft self-shading (lit from above), optional whitish head.
    p.blob(cx, cy, r * 1.5, r * 1.4, [1.02, 0.9, 0.9], 0.75);
    p.blob(cx, cy, r * 0.75, r * 0.72, [0.97, 0.8, 0.79], 0.85);
    p.blob(cx + r * 0.15, cy + r * 0.45, r * 0.55, r * 0.35, [0.92, 0.88, 0.88], 0.55);
    p.blob(cx - r * 0.15, cy - r * 0.3, r * 0.3, r * 0.25, [1.05, 1.04, 1.04], 0.5);
    if (kind === 'pustule') p.blob(cx, cy - r * 0.05, r * 0.22, r * 0.2, [1.2, 1.3, 1.38], 0.55);
  }
}

// ---------------------------------------------------------------------------------------------
// Shape
// ---------------------------------------------------------------------------------------------

/** Canonical face with gentle, symmetric personalisation (slimmer nose, softer V-line jaw, fuller lips). */
export function sampleFacePositions(): Float32Array {
  const N = VERTEX_COUNT;
  const p = Float32Array.from(CANONICAL_POSITIONS);
  for (let i = 0; i < N; i++) {
    const x = CANONICAL_POSITIONS[i * 3], y = CANONICAL_POSITIONS[i * 3 + 1], z = CANONICAL_POSITIONS[i * 3 + 2];
    const dn = Math.hypot(x / 2.4, (y + 0.8) / 2.6);
    const nose = Math.exp(-dn * dn * 1.5);
    const dl = Math.hypot(x / 2.6, (y + 4.4) / 1.1);
    const lips = Math.exp(-dl * dl);
    const lower = smoothstep(-2.5, -8.5, y);
    p[i * 3] = x * (1 - 0.05 * nose) * (1 - 0.035 * lower);
    p[i * 3 + 1] = y * 0.99;
    p[i * 3 + 2] = z + 0.09 * lips;
  }
  // Enforce exact bilateral symmetry using the mirror map.
  const out = new Float32Array(p);
  for (let i = 0; i < N; i++) {
    const m = MIRROR_MAP[i];
    out[i * 3] = 0.5 * (p[i * 3] - p[m * 3]);
    out[i * 3 + 1] = 0.5 * (p[i * 3 + 1] + p[m * 3 + 1]);
    out[i * 3 + 2] = 0.5 * (p[i * 3 + 2] + p[m * 3 + 2]);
  }
  const cx = out[LM.noseBridgeTop * 3];
  for (let i = 0; i < N; i++) out[i * 3] -= cx;
  return out;
}

// ---------------------------------------------------------------------------------------------
// Texture
// ---------------------------------------------------------------------------------------------

let cached: { texture: RGBAImage; coverage: Uint8Array } | null = null;

/** Paints the sample UV texture (deterministic). Exposed for tests; `createSampleFace` caches it. */
export function paintSampleTexture(size = TEXTURE_SIZE): { texture: RGBAImage; coverage: Uint8Array } {
  const p = new Painter(size);
  const n = size * size;
  const rand = mulberry32(20241119);
  paintSkinBase(p);
  paintRegions(p);
  paintPores(p); // before the features, so lips/brows/eyes sit on top of the skin grain
  paintLips(p);
  paintBrows(p, rand);
  paintEyes(p);
  paintBlemishes(p);

  const raster = getTexelRaster(CANONICAL_UVS, CANONICAL_TRIANGLES, size);
  const texture: RGBAImage = { width: size, height: size, data: new Uint8ClampedArray(n * 4) };
  const coverage = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    texture.data[i * 4] = p.r[i]; texture.data[i * 4 + 1] = p.g[i]; texture.data[i * 4 + 2] = p.b[i]; texture.data[i * 4 + 3] = 255;
    coverage[i] = raster.kind[i] ? 255 : 0;
  }
  return { texture, coverage };
}

/** Texture-pixel locations of the painted blemishes (row 0 = top), for tests and demos. */
export function sampleBlemishLocations(size = TEXTURE_SIZE): { x: number; y: number; radius: number }[] {
  return blemishSpots(size).filter((s) => s.kind !== 'mark').map((s) => ({ x: s.at[0], y: s.at[1], radius: s.r }));
}

export function createSampleFace(): FaceModel {
  if (!cached) cached = paintSampleTexture(TEXTURE_SIZE);
  return {
    positions: sampleFacePositions(),
    uvs: Float32Array.from(CANONICAL_UVS),
    triangles: Uint16Array.from(CANONICAL_TRIANGLES),
    texture: { width: cached.texture.width, height: cached.texture.height, data: new Uint8ClampedArray(cached.texture.data) },
    coverage: new Uint8Array(cached.coverage),
    source: 'sample',
    stats: { viewsUsed: 0, yawRangeDeg: [0, 0], meanResidualCm: 0 },
  };
}
