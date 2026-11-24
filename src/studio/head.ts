/**
 * Procedural head around the scanned face: skull shell with merged neck, hair cap and ears.
 *
 * Pure geometry (no three.js), so it is unit-testable. The shell is a lat-long sphere around a head
 * centre derived from face landmarks, with average adult proportions (head length ≈ 1.27 × width,
 * crown above the hairline, occiput behind). Every shell vertex whose ray from the centre hits the
 * face is pulled to just BEHIND the face surface, and the offset is diffused into the rest of the
 * shell, so the face's faded silhouette blends into skin instead of floating in space. Positions
 * are recomputed from stored hit barycentrics whenever the face is edited.
 *
 * Frame: canonical face frame, cm, +X = subject's left, +Y up, +Z out of the face.
 */
import { LM } from '../core/landmarks';
import type { HairFit } from './hairFit';

export const N_LON = 96;
export const N_LAT = 72;
/** Gap between the face surface and the skin shell behind it (cm). */
const GAP = 0.2;
/** Per-ring decay of the face offset diffused into the shell (lower = tighter blend). */
const DECAY = 0.9;
const DIFFUSE_ITERS = 48;
const SMOOTH_ITERS = 14;

export interface HeadFrame {
  center: [number, number, number];
  /** Semi-axes: half width, up, down, front, back (cm). */
  a: number; bUp: number; bDown: number; cFront: number; cBack: number;
  faceWidth: number;
}

/** Hairstyles: scan (fitted to the person's hair from the scan frames), short (cropped, short back and sides), bob (chin length), long, tied back (bun), none. */
export type HairStyle = 'scan' | 'short' | 'bob' | 'long' | 'tied' | 'none';
export const HAIR_STYLES: readonly HairStyle[] = ['short', 'bob', 'long', 'tied', 'none'];

export interface EarGeometry { positions: Float32Array; index: Uint32Array; shade: Float32Array }

export interface HeadRig {
  frame: HeadFrame;
  /** (N_LAT+1)*(N_LON+1) vertices; row 0 = crown pole, column N_LON duplicates column 0. */
  shell: Float32Array;
  shellIndex: Uint32Array;
  /** Ambient-occlusion-ish shade per shell vertex (0..1). */
  shellShade: Float32Array;
  /** Opacity per shell vertex: 1 on the head, fading out at the bottom of the neck. */
  shellAlpha: Float32Array;
  hair: Float32Array;
  /** Scalp surface under the hair (shell + gap), for layered short-hair rendering. */
  scalp: Float32Array;
  /** Unit direction from the head centre per grid vertex (static). */
  dirs: Float32Array;
  /** Per-vertex unit comb direction (hair flow: down the head and slightly back), static. */
  comb: Float32Array;
  hairIndex: Uint32Array;
  hairUV: Float32Array;
  hairAlpha: Float32Array;
  ears: [EarGeometry, EarGeometry];
  /** Whether the ears are visible with this hairstyle (bob / long cover them). */
  earsVisible: boolean;
  /** Bun for the tied-back style (static), else null. Uses the hair material. */
  bun: { positions: Float32Array; index: Uint32Array; uv: Float32Array } | null;
  style: HairStyle;
  /** Lowest y of the hair (for camera framing) and crown height. */
  crownY: number;
  backZ: number;
  /** Recompute shell + hair from edited face positions (468*3). */
  update(current: Float32Array): void;
}

const vtx = (p: ArrayLike<number>, i: number): [number, number, number] => [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]];
const smooth = (e0: number, e1: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
};
/** Deterministic 1D value noise in [-1, 1], period 2π. */
function noise1(theta: number, freq: number, seed: number): number {
  const x = ((theta / (2 * Math.PI)) % 1 + 1) % 1 * freq;
  const i = Math.floor(x), f = x - i;
  const h = (n: number) => { const s = Math.sin(((n % freq) + seed * 17.13) * 127.1) * 43758.5453; return (s - Math.floor(s)) * 2 - 1; };
  const u = f * f * (3 - 2 * f);
  return h(i) * (1 - u) + h(i + 1) * u;
}

export function headFrame(p: Float32Array): HeadFrame {
  const top = vtx(p, LM.foreheadTop), chin = vtx(p, LM.chin), glab = vtx(p, LM.glabella);
  const faceWidth = Math.abs(p[454 * 3] - p[234 * 3]);
  const faceH = top[1] - chin[1];
  // Landmarks 234 / 454 sit near the tragi, so their distance is already ~ the head breadth (euryon).
  // Head length ≈ 1.2 × breadth (cephalic index ~0.83, typical of East / Southeast Asian heads).
  const a = 0.5 * faceWidth;
  const length = 1.2 * 2 * a;
  return {
    center: [(p[454 * 3] + p[234 * 3]) / 2, top[1] - 0.33 * faceH, glab[2] - 0.5 * length],
    a, bUp: 0.5 * faceH, bDown: 0.42 * faceH, cFront: 0.47 * length, cBack: 0.53 * length, faceWidth,
  };
}

/** Unit direction for grid row j (0 = crown), column i (θ = 0 front, +π/2 subject's left, seam at back). */
function gridDir(i: number, j: number): [number, number, number, number] {
  const phi = (j / N_LAT) * Math.PI;
  const theta = (i / N_LON) * 2 * Math.PI - Math.PI; // -π..π, seam at the back
  return [Math.sin(phi) * Math.sin(theta), Math.cos(phi), Math.sin(phi) * Math.cos(theta), theta];
}

function ellipsoidRadius(f: HeadFrame, d: [number, number, number, number]): number {
  // Slightly narrower forehead than parietal width, fuller back.
  // Forehead no wider than the cheekbones: narrow toward the front-top; widest over the ears.
  const a = f.a * (1 - 0.12 * Math.max(0, d[2]) * (0.4 + 0.6 * Math.max(0, d[1])));
  const b = d[1] >= 0 ? f.bUp : f.bDown;
  const c = d[2] >= 0 ? f.cFront : f.cBack;
  // Upper half as a superellipsoid (n > 2): a broad, rounded crown instead of a pointed "bullet" top.
  const n = d[1] >= 0 ? 2 + 0.5 * Math.min(1, d[1] * 1.5) : 2;
  return 1 / Math.pow(Math.abs(d[0] / a) ** n + Math.abs(d[1] / b) ** n + Math.abs(d[2] / c) ** n, 1 / n);
}

interface Hit { tri: number; u: number; v: number }

/** Nearest ray-triangle hit (Möller–Trumbore) from origin o along unit d; null if none. */
function raycastFace(o: number[], d: number[], p: Float32Array, tris: Uint16Array): Hit | null {
  let best: Hit | null = null, bestT = Infinity;
  for (let t = 0; t < tris.length; t += 3) {
    const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3;
    const e1x = p[b] - p[a], e1y = p[b + 1] - p[a + 1], e1z = p[b + 2] - p[a + 2];
    const e2x = p[c] - p[a], e2y = p[c + 1] - p[a + 1], e2z = p[c + 2] - p[a + 2];
    const px = d[1] * e2z - d[2] * e2y, py = d[2] * e2x - d[0] * e2z, pz = d[0] * e2y - d[1] * e2x;
    const det = e1x * px + e1y * py + e1z * pz;
    if (Math.abs(det) < 1e-9) continue;
    const inv = 1 / det;
    const sx = o[0] - p[a], sy = o[1] - p[a + 1], sz = o[2] - p[a + 2];
    const u = (sx * px + sy * py + sz * pz) * inv;
    if (u < -1e-6 || u > 1 + 1e-6) continue;
    const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
    const v = (d[0] * qx + d[1] * qy + d[2] * qz) * inv;
    if (v < -1e-6 || u + v > 1 + 1e-6) continue;
    const dist = (e2x * qx + e2y * qy + e2z * qz) * inv;
    if (dist > 0 && dist < bestT) { bestT = dist; best = { tri: t, u, v }; }
  }
  return best;
}

function hitDistance(h: Hit, o: number[], d: number[], p: Float32Array, tris: Uint16Array): number {
  const a = tris[h.tri] * 3, b = tris[h.tri + 1] * 3, c = tris[h.tri + 2] * 3, w = 1 - h.u - h.v;
  let t = 0;
  for (let k = 0; k < 3; k++) t += (p[a + k] * w + p[b + k] * h.u + p[c + k] * h.v - o[k]) * d[k];
  return t;
}

function buildEar(frame: HeadFrame, at: [number, number, number], outward: [number, number, number]): EarGeometry {
  const NU = 28, NV = 18;
  const H = 0.205 * frame.faceWidth * 1.45; // ~6.2 cm tall for a 14.4 cm face
  const D = H * 0.56, T = H * 0.2;
  const positions = new Float32Array((NU + 1) * (NV + 1) * 3);
  const shade = new Float32Array((NU + 1) * (NV + 1));
  // Ear basis: n = outward (flared 22° backward), up tilted back 14°, f = forward.
  const flare = 22 * Math.PI / 180, tilt = 14 * Math.PI / 180;
  // Outward, turned backward (toward -z) by the flare angle.
  const nx = outward[0] * Math.cos(flare), nz = outward[2] * Math.cos(flare) - Math.sin(flare);
  const nl = Math.hypot(nx, nz);
  const n = [nx / nl, 0, nz / nl];
  const up = [0, Math.cos(tilt), -Math.sin(tilt)];
  const f = [up[1] * n[2] - up[2] * n[1], up[2] * n[0] - up[0] * n[2], up[0] * n[1] - up[1] * n[0]];
  const fs = f[2] < 0 ? -1 : 1; // forward points toward +z (face side)
  for (let j = 0; j <= NV; j++) {
    const vth = (j / NV) * Math.PI; // 0 = outer side, π = inner side
    for (let i = 0; i <= NU; i++) {
      const uth = (i / NU) * 2 * Math.PI;
      const cy = Math.cos(uth), cx = Math.sin(uth);   // cy: up/down, cx: front/back
      const lobe = cy < 0 ? 0.72 + 0.28 * (1 + cy) : 1;   // narrower lobe at the bottom
      const helix = cy > 0 ? 1 + 0.08 * cy : 1;
      const rv = Math.sin(vth), sv = Math.cos(vth);
      let y = cy * H * 0.5 * rv;
      let x = cx * D * 0.5 * rv * lobe * helix;
      let z = sv * T * 0.5;                             // along n
      // Concha: a dish on the outer face, keeping a rim (helix).
      const radial = Math.min(1, rv);
      if (sv > 0) {
        const dish = smooth(0.25, 0.9, 1 - radial) * (cx > -0.35 ? 1 : 0.6);
        z -= dish * T * 0.95;
        shade[j * (NU + 1) + i] = 1 - 0.38 * dish;
      } else shade[j * (NU + 1) + i] = 0.92;
      x -= D * 0.06; // set slightly behind the attachment point
      const k = (j * (NU + 1) + i) * 3;
      positions[k] = at[0] + n[0] * (z + T * 0.15) + f[0] * fs * x + up[0] * y;
      positions[k + 1] = at[1] + n[1] * (z + T * 0.15) + f[1] * fs * x + up[1] * y;
      positions[k + 2] = at[2] + n[2] * (z + T * 0.15) + f[2] * fs * x + up[2] * y;
    }
  }
  const index: number[] = [];
  for (let j = 0; j < NV; j++) for (let i = 0; i < NU; i++) {
    const a = j * (NU + 1) + i, b = a + 1, c = a + NU + 1, d = c + 1;
    index.push(a, c, b, b, c, d);
  }
  // Winding must face outward; flip if the first triangle points inward.
  const idx = new Uint32Array(index);
  const t0 = Math.floor(NV / 4) * NU * 6;
  const [A, B, C] = [idx[t0], idx[t0 + 1], idx[t0 + 2]].map((q) => vtx(positions, q));
  const e1 = [B[0] - A[0], B[1] - A[1], B[2] - A[2]], e2 = [C[0] - A[0], C[1] - A[1], C[2] - A[2]];
  const nrm = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  const ctr = [0, 0, 0];
  for (let q = 0; q < positions.length; q += 3) { ctr[0] += positions[q]; ctr[1] += positions[q + 1]; ctr[2] += positions[q + 2]; }
  const m = positions.length / 3;
  const out = (A[0] - ctr[0] / m) * nrm[0] + (A[1] - ctr[1] / m) * nrm[1] + (A[2] - ctr[2] / m) * nrm[2];
  if (out < 0) for (let q = 0; q < idx.length; q += 3) { const s = idx[q + 1]; idx[q + 1] = idx[q + 2]; idx[q + 2] = s; }
  return { positions, index: idx, shade };
}

export function buildHead(original: Float32Array, triangles: Uint16Array, style: HairStyle = 'short', fit?: HairFit | null): HeadRig {
  if (style === 'scan' && !fit) style = 'short';
  const frame = headFrame(original);
  const C = frame.center;
  const W = N_LON + 1, NV = (N_LAT + 1) * W;
  const chinP = vtx(original, LM.chin);
  const jawY = (original[LM.jawAngleLeft * 3 + 1] + original[LM.jawAngleRight * 3 + 1]) / 2;
  const jawZ = (original[LM.jawAngleLeft * 3 + 2] + original[LM.jawAngleRight * 3 + 2]) / 2;
  const floorY = (z: number): number => {
    const t = Math.min(1, Math.max(0, (chinP[2] - z) / Math.max(0.5, chinP[2] - jawZ)));
    return chinP[1] + 0.5 + (jawY + 0.2 - chinP[1] - 0.5) * t * (2 - t);
  };
  // Neck: an elliptical tube merged into the shell (union with a soft max), so there is no seam.
  const neck = {
    x: C[0], z: C[2] + 0.25 * frame.cFront,
    rx: 0.36 * frame.faceWidth, rz: 0.35 * frame.faceWidth,
    bottomY: C[1] - frame.bDown - 0.75 * frame.faceWidth,
  };
  const neckRadius = (d: number[]): number => {
    if (d[1] >= -0.05) return 0;
    const ox = C[0] - neck.x, oz = C[2] - neck.z;
    const A = (d[0] / neck.rx) ** 2 + (d[2] / neck.rz) ** 2;
    const B = 2 * (ox * d[0] / neck.rx ** 2 + oz * d[2] / neck.rz ** 2);
    const K = (ox / neck.rx) ** 2 + (oz / neck.rz) ** 2 - 1;
    let r = A < 1e-9 ? Infinity : (-B + Math.sqrt(Math.max(0, B * B - 4 * A * K))) / (2 * A);
    const capR = (neck.bottomY - C[1]) / d[1];
    if (r > capR) r = capR;
    return r;
  };
  const smax = (a: number, b: number, k: number) => {
    const m = Math.max(a, b);
    return m + k * Math.log(Math.exp((a - m) / k) + Math.exp((b - m) / k));
  };
  const dirs = new Float32Array(NV * 3), theta = new Float32Array(NV), rEll = new Float32Array(NV);
  const hitO: (Hit | null)[] = new Array(NV).fill(null);
  for (let j = 0; j <= N_LAT; j++) for (let i = 0; i <= N_LON; i++) {
    const k = j * W + i;
    const d = gridDir(i, j);
    dirs[k * 3] = d[0]; dirs[k * 3 + 1] = d[1]; dirs[k * 3 + 2] = d[2];
    theta[k] = d[3];
    rEll[k] = ellipsoidRadius(frame, d);
    // Jaw floor: under the face the head ends in a surface rising from below the chin to the jaw
    // angles (then flat), from which the neck emerges, instead of a round ellipsoid bottom.
    if (d[1] < 0) {
      for (let it = 0; it < 3; it++) {
        const z = C[2] + d[2] * rEll[k];
        const fy = floorY(z);
        const y = C[1] + d[1] * rEll[k];
        if (y >= fy - 1e-4) break;
        rEll[k] = Math.max(0.5, (fy - C[1]) / d[1]);
      }
      const rn = neckRadius(d);
      if (rn > 0) rEll[k] = smax(rEll[k], rn, 0.7);
    }
    // Only rays toward the front half can meet the face.
    if (i < N_LON && d[2] > -0.35) hitO[k] = raycastFace(C, [d[0], d[1], d[2]], original, triangles);
  }
  for (let j = 0; j <= N_LAT; j++) hitO[j * W + N_LON] = hitO[j * W];

  // ---- hair mask (static) ----------------------------------------------------------------
  const top = vtx(original, LM.foreheadTop);
  const browY = (original[LM.browLeft[0] * 3 + 1] + original[LM.browRight[0] * 3 + 1]) / 2;
  const subY = original[LM.subnasale * 3 + 1];
  const earC = (browY + subY) / 2;
  const earH = 0.205 * frame.faceWidth * 1.45;
  const earTop = earC + earH * 0.5;
  const frontLine = top[1] - 0.4;
  const napeY = C[1] - 0.8 * frame.bDown;
  const sideburnY = earC + 0.5, archY = earTop + 0.55;
  /**
   * Hairline height by azimuth (t: 0 front .. 1 back): slight temple recess, sideburn in front of the
   * ear, a clean arch over the ear (ear at ±98°), then down to the nape. Little noise near the ears.
   */
  const hairlineY = (th: number): number => {
    const t = Math.abs(th) / Math.PI;
    let y: number;
    if (t <= 0.2) y = frontLine + 0.45 * smooth(0.07, 0.2, t);
    else if (t <= 0.42) y = frontLine + 0.45 + (sideburnY - frontLine - 0.45) * smooth(0.22, 0.42, t);
    else if (t <= 0.48) y = sideburnY + (archY - sideburnY) * smooth(0.42, 0.48, t);
    else if (t <= 0.63) y = archY + 0.35 * Math.sin((Math.PI * (t - 0.48)) / 0.15);
    else y = archY + (napeY - archY) * smooth(0.63, 0.78, t);
    const nearEar = smooth(0.36, 0.45, t) * (1 - smooth(0.62, 0.7, t));
    return y + (1 - 0.75 * nearEar) * (0.25 * noise1(th, 48, 1) + 0.15 * noise1(th, 130, 2) + 0.08 * noise1(th, 300, 3));
  };
  // "My hair" hangs down too when the scan shows hair below the ears beside the face.
  const scanHang = style === 'scan' && fit?.hangY != null && fit.hangY < earC - 1.5 ? fit.hangY : null;
  const curtain = style === 'bob' || style === 'long' || scanHang != null;
  const chinY = original[LM.chin * 3 + 1];
  const yEnd = scanHang ?? (style === 'bob' ? chinY + 1.5 : C[1] - frame.bDown - 0.9 * frame.faceWidth);
  // Row where the hanging part starts (just below the widest point of the head).
  let jW = 0;
  for (let j = 0; j <= N_LAT; j++) if (Math.cos((j / N_LAT) * Math.PI) > -0.1) jW = j;
  const colCurtain = new Float32Array(W), colEnd = new Float32Array(W);
  for (let i = 0; i <= N_LON; i++) {
    const th = (i / N_LON) * 2 * Math.PI - Math.PI;
    const t = Math.abs(th) / Math.PI;
    colCurtain[i] = curtain ? smooth(0.36, 0.45, t) : 0;
    // Long hair falls in a soft U: longest at the centre of the back, shorter toward the face.
    const backC = Math.max(0, -Math.cos(th));
    colEnd[i] = yEnd - 1.6 * backC * backC + 1.0 * noise1(th, 60, 4) + 0.5 * noise1(th, 200, 5);
  }
  const curtainY = (i: number, j: number, yW: number) => yW + (colEnd[i] - yW) * ((j - jW) / Math.max(1, N_LAT - jW));

  const hairW = new Float32Array(NV), hairThick = new Float32Array(NV);
  if (style !== 'none') for (let j = 0; j <= N_LAT; j++) for (let i = 0; i <= N_LON; i++) {
    const k = j * W + i;
    const dy = dirs[k * 3 + 1];
    const y = C[1] + dy * rEll[k];
    const yb = hairlineY(theta[k]);
    const back = Math.max(0, -Math.cos(theta[k]));
    // Short: a crisp clipper edge; longer styles a softer, wispier edge.
    const soft = style === 'short' ? 0.45 + 0.35 * back : 0.8 + 0.6 * back;
    const grow = smooth(yb - 0.2, yb + 3.5, y);
    let w = smooth(yb - soft, yb + soft, y);
    let thick: number;
    if (style === 'short' || style === 'scan') thick = 0.05 + grow * (0.2 + 0.7 * smooth(0.1, 0.85, dy));       // ~1 cm on top, ~3 mm on the sides
    else if (style === 'tied') thick = 0.05 + grow * (0.18 + 0.35 * smooth(0.1, 0.85, dy)); // sleek, pulled back
    else thick = 0.08 + grow * (0.45 + 0.6 * smooth(0, 0.8, dy));
    const cw = colCurtain[i];
    let curtainW = 0;
    if (cw > 0) {
      // Hanging hair covers the sides (and ears) down to its length, with uneven ends.
      const yC = j > jW ? curtainY(i, j, C[1] + dirs[(jW * W + i) * 3 + 1] * rEll[jW * W + i]) : y;
      const tip = j > jW ? smooth(colEnd[i] - 0.3, colEnd[i] + 2.2, yC) : 1;
      w = Math.max(w, cw * tip);
      curtainW = cw * tip;
      thick = Math.max(thick, cw * 1.0);
    }
    if (style === 'scan' && fit) {
      // Blend the measured hair (where the scan saw it) over the short-hair default.
      const pc = fit.presenceConf[k], tc = fit.thicknessConf[k];
      // Coverage follows the measured hair density softly: thin / faded areas let the scalp show through.
      const wm = smooth(0.12, 0.8, fit.presence[k]);
      // Hair thins toward its edge: look a few rows down (toward the face / neck) for the hairline.
      let edgeP = 1;
      for (let q = 1; q <= 8 && j + q <= N_LAT; q++) edgeP = Math.min(edgeP, fit.presence[(j + q) * W + i] + 0.04 * (q - 1));
      // Taper toward every hairline edge (front, nape, around the ears), so the hair never ends in a
      // thick ledge; the ~5 mm minimum below keeps short sides reading as hair.
      const taper = 1 - 0.8 * (1 - smooth(0.25, 0.95, edgeP));
      // Real hair: at least a few mm where present (short sides), at most ~3.5 cm of volume.
      const measured = Math.min(3.5, Math.max(0.5, fit.thickness[k]));
      const tm = Math.max(0.45 * smooth(0.4, 0.7, fit.presence[k]), measured * taper * (0.5 + 0.5 * smooth(0.35, 0.9, fit.presence[k])));
      w = w + (wm - w) * pc;
      thick = thick + (tm - thick) * tc;
      thick *= 0.45 + 0.55 * smooth(0.05, 0.6, w); // thinner right at the hairline
      // Hanging hair (long styles) is not limited by the scalp coverage measurement.
      if (curtainW > 0) { w = Math.max(w, curtainW); thick = Math.max(thick, curtainW); }
    }
    hairW[k] = w;
    hairThick[k] = thick;
  }

  // Taper the volume toward the hairline that is actually drawn (final coverage), front, back and
  // around the ears, so hair never ends in a thick ledge.
  if (style !== 'none') {
    const t2 = new Float32Array(hairThick);
    for (let j = 0; j <= N_LAT; j++) for (let i = 0; i <= N_LON; i++) {
      const k = j * W + i;
      if (colCurtain[i] > 0.5 && j > jW) continue; // hanging hair keeps its body
      let edge = 1;
      for (let q = 1; q <= 8 && j + q <= N_LAT; q++) edge = Math.min(edge, hairW[(j + q) * W + i] + 0.05 * (q - 1));
      t2[k] = Math.max(0.04, hairThick[k] * (0.15 + 0.85 * smooth(0.15, 0.95, edge)));
    }
    hairThick.set(t2);
  }

  // Shade: darker underneath (under the jaw / behind the ears) and slightly at the back.
  const shellShade = new Float32Array(NV);
  for (let k = 0; k < NV; k++) {
    const dy = dirs[k * 3 + 1], dz = dirs[k * 3 + 2];
    shellShade[k] = 1 - 0.16 * smooth(-0.1, -0.85, dy) - 0.05 * smooth(0, -1, dz);
  }

  // Neck fades out toward the shoulders.
  const shellAlpha = new Float32Array(NV);
  for (let k = 0; k < NV; k++) {
    const y = C[1] + dirs[k * 3 + 1] * rEll[k];
    shellAlpha[k] = smooth(neck.bottomY + 0.5, neck.bottomY + 0.45 * frame.faceWidth, y);
  }

  // ---- topology ----------------------------------------------------------------------------
  const shellIdx: number[] = [], hairIdx: number[] = [];
  for (let j = 0; j < N_LAT; j++) for (let i = 0; i < N_LON; i++) {
    const a = j * W + i, b = a + 1, c = a + W, d = c + 1;
    // Outward winding (row 0 = top, θ increasing toward +x from the front).
    const tris = j === 0 ? [[a, c, d]] : j === N_LAT - 1 ? [[a, c, b]] : [[a, c, b], [b, c, d]];
    for (const t of tris) {
      shellIdx.push(t[0], t[1], t[2]);
      if (style !== 'none' && Math.max(hairW[t[0]], hairW[t[1]], hairW[t[2]]) > 0.01) hairIdx.push(t[0], t[1], t[2]);
    }
  }
  const hairUV = new Float32Array(NV * 2), hairAlpha = new Float32Array(NV);
  for (let j = 0; j <= N_LAT; j++) for (let i = 0; i <= N_LON; i++) {
    const k = j * W + i;
    hairUV[k * 2] = (i / N_LON) * 8;
    hairUV[k * 2 + 1] = (j / N_LAT) * 2.5;
    hairAlpha[k] = hairW[k];
  }

  // ---- neighbours on the grid (welded across the seam and at the poles) ---------------------
  const col = (i: number) => ((i % N_LON) + N_LON) % N_LON;
  const shell = new Float32Array(NV * 3), hair = new Float32Array(NV * 3), scalp = new Float32Array(NV * 3);
  const comb = new Float32Array(NV * 3);
  for (let k = 0; k < NV; k++) {
    // Flow = "down" projected onto the tangent plane, plus a little toward the back; near the crown it
    // radiates from the whorl.
    const nx = dirs[k * 3], ny = dirs[k * 3 + 1], nz = dirs[k * 3 + 2];
    let gx = 0, gy = -1, gz = -0.35;
    const dn = gx * nx + gy * ny + gz * nz;
    gx -= dn * nx; gy -= dn * ny; gz -= dn * nz;
    const gl = Math.hypot(gx, gy, gz) || 1;
    comb[k * 3] = gx / gl; comb[k * 3 + 1] = gy / gl; comb[k * 3 + 2] = gz / gl;
  }
  const delta = new Float32Array(NV), fixed = new Uint8Array(NV), next = new Float32Array(NV);
  const R = new Float32Array(NV), cap = new Float32Array(NV);

  const rig: HeadRig = {
    frame, shell, shellIndex: new Uint32Array(shellIdx), shellShade, shellAlpha,
    hair, scalp, dirs, comb, hairIndex: new Uint32Array(hairIdx), hairUV, hairAlpha,
    ears: [null!, null!] as unknown as [EarGeometry, EarGeometry],
    earsVisible: !curtain,
    bun: null,
    style,
    crownY: C[1] + frame.bUp + 1.2,
    backZ: C[2] - frame.cBack - 1.2,
    update(current: Float32Array) {
      for (let k = 0; k < NV; k++) {
        fixed[k] = 0; delta[k] = 0;
        const h = hitO[k];
        if (!h) continue;
        const d = [dirs[k * 3], dirs[k * 3 + 1], dirs[k * 3 + 2]];
        const t = Math.min(hitDistance(h, C, d, current, triangles), hitDistance(h, C, d, original, triangles));
        delta[k] = t - GAP - rEll[k];
        fixed[k] = 1;
      }
      // Erode the hit radii by one ring so triangles spanning a crease (nose side, mouth corner)
      // stay behind the shallower side instead of cutting through it.
      next.set(delta);
      for (let j = 1; j < N_LAT; j++) for (let i = 0; i < N_LON; i++) {
        const k = j * W + i;
        if (!fixed[k]) continue;
        let r = rEll[k] + delta[k];
        for (const q of [(j - 1) * W + i, (j + 1) * W + i, j * W + col(i - 1), j * W + col(i + 1),
          (j - 1) * W + col(i - 1), (j - 1) * W + col(i + 1), (j + 1) * W + col(i - 1), (j + 1) * W + col(i + 1)]) {
          if (fixed[q]) r = Math.min(r, rEll[q] + delta[q] + 0.15);
        }
        next[k] = r - rEll[k];
      }
      delta.set(next);
      for (let it = 0; it < DIFFUSE_ITERS; it++) {
        for (let j = 0; j <= N_LAT; j++) for (let i = 0; i < N_LON; i++) {
          const k = j * W + i;
          if (fixed[k]) { next[k] = delta[k]; continue; }
          let s = 0, n = 0;
          if (j > 0) { s += delta[(j - 1) * W + i]; n++; }
          if (j < N_LAT) { s += delta[(j + 1) * W + i]; n++; }
          if (j > 0 && j < N_LAT) { s += delta[j * W + col(i - 1)] + delta[j * W + col(i + 1)]; n += 2; }
          next[k] = DECAY * (s / n);
        }
        // Poles collapse to one point: average the ring.
        for (const j of [0, N_LAT]) {
          let s = 0;
          for (let i = 0; i < N_LON; i++) s += next[j * W + i];
          for (let i = 0; i < N_LON; i++) if (!fixed[j * W + i]) next[j * W + i] = s / N_LON;
        }
        for (let j = 0; j <= N_LAT; j++) next[j * W + N_LON] = next[j * W];
        delta.set(next);
      }
      // Smooth the whole radius field so the face-fitted front blends into the skull without a ridge,
      // while every vertex under the face stays behind it (cap = its fitted radius).
      for (let k = 0; k < NV; k++) { R[k] = Math.max(rEll[k] * 0.45, rEll[k] + delta[k]); cap[k] = fixed[k] ? R[k] : Infinity; }
      for (let it = 0; it < SMOOTH_ITERS; it++) {
        for (let j = 0; j <= N_LAT; j++) for (let i = 0; i < N_LON; i++) {
          const k = j * W + i;
          let sum = 0, n = 0;
          if (j > 0) { sum += R[(j - 1) * W + i]; n++; }
          if (j < N_LAT) { sum += R[(j + 1) * W + i]; n++; }
          if (j > 0 && j < N_LAT) { sum += R[j * W + col(i - 1)] + R[j * W + col(i + 1)]; n += 2; }
          next[k] = Math.min(cap[k], 0.4 * R[k] + 0.6 * (sum / n));
        }
        for (const j of [0, N_LAT]) {
          let sum = 0;
          for (let i = 0; i < N_LON; i++) sum += next[j * W + i];
          for (let i = 0; i < N_LON; i++) next[j * W + i] = Math.min(cap[j * W + i], sum / N_LON);
        }
        for (let j = 0; j <= N_LAT; j++) next[j * W + N_LON] = next[j * W];
        R.set(next);
      }
      for (let k = 0; k < NV; k++) {
        const r = R[k];
        const rh = r + GAP + hairThick[k];
        for (let q = 0; q < 3; q++) {
          shell[k * 3 + q] = C[q] + dirs[k * 3 + q] * r;
          hair[k * 3 + q] = C[q] + dirs[k * 3 + q] * rh;
          scalp[k * 3 + q] = C[q] + dirs[k * 3 + q] * (r + GAP * 0.6);
        }
      }
      if (curtain) {
        for (let i = 0; i <= N_LON; i++) {
          const cw = colCurtain[i];
          if (cw <= 0) continue;
          const kw = jW * W + i;
          const wx = hair[kw * 3] - C[0], wz = hair[kw * 3 + 2] - C[2], yW = hair[kw * 3 + 1];
          for (let j = jW + 1; j <= N_LAT; j++) {
            const k = j * W + i;
            const sN = (j - jW) / Math.max(1, N_LAT - jW);
            // Slight body, narrowing toward the ends, and curving in toward the face at the front.
            const front = Math.max(0, Math.cos((i / N_LON) * 2 * Math.PI - Math.PI));
            const backness = Math.max(0, -Math.cos((i / N_LON) * 2 * Math.PI - Math.PI));
            const hs = 1 + 0.05 * Math.sin(Math.PI * sN) - (0.16 + 0.12 * backness) * sN * sN - 0.12 * sN * front;
            const cx = C[0] + wx * hs, cy = curtainY(i, j, yW), cz = C[2] + wz * hs;
            hair[k * 3] += (cx - hair[k * 3]) * cw;
            hair[k * 3 + 1] += (cy - hair[k * 3 + 1]) * cw;
            hair[k * 3 + 2] += (cz - hair[k * 3 + 2]) * cw;
          }
        }
      }
    },
  };
  rig.update(original);

  // ---- ears, glued to the shell at ear height ------------------------------------------------
  const earAt = (side: 1 | -1): EarGeometry => {
    // Find the shell point at θ ≈ ±98°, y ≈ earC.
    const th = side * 98 * Math.PI / 180;
    const i = Math.round(((th + Math.PI) / (2 * Math.PI)) * N_LON);
    let best = 0, bestD = Infinity;
    for (let j = 1; j < N_LAT; j++) {
      const k = j * W + i;
      const dyv = Math.abs(shell[k * 3 + 1] - earC);
      if (dyv < bestD) { bestD = dyv; best = k; }
    }
    const P = vtx(shell, best);
    const ox = P[0] - C[0], oz = P[2] - C[2], ol = Math.hypot(ox, oz);
    return buildEar(frame, [P[0], earC, P[2]], [ox / ol, 0, oz / ol]);
  };
  rig.ears = [earAt(1), earAt(-1)];
  if (style === 'tied') {
    // Bun high on the back of the head.
    const dir = [0, 0.5, -Math.sqrt(1 - 0.25)];
    let r = 0;
    { // shell radius in that direction (nearest grid vertex)
      let best = -1, bd = -Infinity;
      for (let k = 0; k < NV; k++) {
        const d = dirs[k * 3] * dir[0] + dirs[k * 3 + 1] * dir[1] + dirs[k * 3 + 2] * dir[2];
        if (d > bd) { bd = d; best = k; }
      }
      r = Math.hypot(shell[best * 3] - C[0], shell[best * 3 + 1] - C[1], shell[best * 3 + 2] - C[2]);
    }
    const R = 0.17 * frame.faceWidth;
    const c0 = [C[0] + dir[0] * (r + R * 0.75), C[1] + dir[1] * (r + R * 0.75), C[2] + dir[2] * (r + R * 0.75)];
    const NU = 24, NVb = 16;
    const positions = new Float32Array((NU + 1) * (NVb + 1) * 3), uv = new Float32Array((NU + 1) * (NVb + 1) * 2);
    for (let j = 0; j <= NVb; j++) for (let i = 0; i <= NU; i++) {
      const ph = (j / NVb) * Math.PI, th = (i / NU) * 2 * Math.PI, q = j * (NU + 1) + i;
      const rr = R * (1 + 0.06 * Math.sin(th * 5 + ph * 3)); // a little twist / lumpiness
      positions[q * 3] = c0[0] + rr * Math.sin(ph) * Math.cos(th);
      positions[q * 3 + 1] = c0[1] + rr * 0.85 * Math.cos(ph);
      positions[q * 3 + 2] = c0[2] + rr * Math.sin(ph) * Math.sin(th);
      uv[q * 2] = (i / NU) * 3; uv[q * 2 + 1] = j / NVb;
    }
    const idx: number[] = [];
    for (let j = 0; j < NVb; j++) for (let i = 0; i < NU; i++) {
      const a = j * (NU + 1) + i, b = a + 1, c = a + NU + 1, d = c + 1;
      idx.push(a, b, c, b, d, c);
    }
    rig.bun = { positions, index: new Uint32Array(idx), uv };
  }
  return rig;
}
