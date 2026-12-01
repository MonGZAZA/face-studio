/**
 * Virtual accessories for the live mirror (glasses, sunglasses, a beanie, a face mask), drawn on a transparent 2D canvas above the picture.
 *
 * Glasses and the beanie are real 3D shapes in the HEAD's frame (centimetres, canonical face axes: x to the subject's left, y up, z out of
 * the face). Each frame the canonical face is fitted to the tracked landmarks with a 3D similarity (Horn's quaternion method on the rigid
 * points), the shape is placed on THIS person's landmarks (eye centres, nose bridge, temples, forehead) carried into the head frame, and
 * projected back. So the pieces foreshorten when the head turns or nods, the far temple disappears behind the head, the frame thickness
 * scales with distance, and the lenses sit on the eyes at every angle. The mask follows the tracked jaw and nose directly (it is fabric:
 * it moves with the mouth). Pure drawing code; the geometry functions are unit-tested.
 */
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { hornSimilarity, type Similarity } from '../reconstruct/align';

export type AccessoryKind = 'none' | 'glasses' | 'sunglasses' | 'cap' | 'mask';
export const ACCESSORIES: readonly AccessoryKind[] = ['none', 'glasses', 'sunglasses', 'cap', 'mask'];

type P = [number, number];
type V = [number, number, number];

/** Rigid points used for the head fit (no lips, no lids, no jaw). */
const FIT = LM.rigid;
const FIT_WEIGHTS = new Float64Array(FIT.length).fill(1);
const FIT_SRC = (() => { const s = new Float64Array(FIT.length * 3); FIT.forEach((v, j) => { for (let c = 0; c < 3; c++) s[j * 3 + c] = CANONICAL_POSITIONS[v * 3 + c]; }); return s; })();

/** Head pose for one frame: canonical-frame point (cm) -> image pixels and depth (larger = nearer the camera), and the inverse for landmarks. */
export interface HeadFrame {
  sim: Similarity;
  /** px per cm at the head. */
  pxPerCm: number;
  project(p: V): { x: number; y: number; depth: number };
  /** Landmark i carried into the head frame (cm). */
  local(i: number): V;
  /** Direction (head frame) -> its z in camera space; > 0 faces the camera. */
  facing(n: V): number;
}

/** Fits the head frame to tracked landmarks (normalised x, y, z triples); null if the landmarks are unusable. */
export function headFrame(lm: ArrayLike<number>, w: number, h: number): HeadFrame | null {
  if (!lm || lm.length < 468 * 3 || !(w > 0) || !(h > 0)) return null;
  // Canonical-handed pixels: (x W, -y H, -z W) (see scan/pose.ts).
  const dst = new Float64Array(FIT.length * 3);
  for (let j = 0; j < FIT.length; j++) {
    const i = FIT[j];
    dst[j * 3] = lm[i * 3] * w; dst[j * 3 + 1] = -lm[i * 3 + 1] * h; dst[j * 3 + 2] = -lm[i * 3 + 2] * w;
  }
  for (const v of dst) if (!Number.isFinite(v)) return null;
  const sim = hornSimilarity(FIT_SRC, dst, FIT_WEIGHTS);
  const { s, R, t } = sim;
  if (!(s > 0)) return null;
  return {
    sim, pxPerCm: s,
    project: (p) => {
      const qx = s * (R[0] * p[0] + R[1] * p[1] + R[2] * p[2]) + t[0];
      const qy = s * (R[3] * p[0] + R[4] * p[1] + R[5] * p[2]) + t[1];
      const qz = s * (R[6] * p[0] + R[7] * p[1] + R[8] * p[2]) + t[2];
      return { x: qx, y: -qy, depth: qz };
    },
    local: (i) => {
      const x = lm[i * 3] * w - t[0], y = -lm[i * 3 + 1] * h - t[1], z = -lm[i * 3 + 2] * w - t[2];
      return [(R[0] * x + R[3] * y + R[6] * z) / s, (R[1] * x + R[4] * y + R[7] * z) / s, (R[2] * x + R[5] * y + R[8] * z) / s];
    },
    facing: (n) => R[6] * n[0] + R[7] * n[1] + R[8] * n[2],
  };
}

const avg = (...ps: V[]): V => [ps.reduce((a, p) => a + p[0], 0) / ps.length, ps.reduce((a, p) => a + p[1], 0) / ps.length, ps.reduce((a, p) => a + p[2], 0) / ps.length];

/** Rounded rectangle outline (centre, width, height, corner radius) as points, counter-clockwise from the outer-middle. */
function roundRect2(cx: number, cy: number, rw: number, rh: number, r: number, perCorner = 8): P[] {
  const out: P[] = [];
  const corners: [number, number, number][] = [[cx + rw / 2 - r, cy + rh / 2 - r, 0], [cx - rw / 2 + r, cy + rh / 2 - r, Math.PI / 2], [cx - rw / 2 + r, cy - rh / 2 + r, Math.PI], [cx + rw / 2 - r, cy - rh / 2 + r, 1.5 * Math.PI]];
  for (const [ox, oy, a0] of corners) for (let k = 0; k <= perCorner; k++) { const a = a0 + (k / perCorner) * (Math.PI / 2); out.push([ox + r * Math.cos(a), oy + r * Math.sin(a)]); }
  return out;
}

export interface GlassesGeometry {
  /** Lens outlines in image pixels: [subject right, subject left]. */
  lenses: [P[], P[]];
  /** Lens centres in image pixels. */
  centres: [P, P];
  /** Temple polylines (hinge -> ear) in image pixels, and whether each faces the camera enough to be seen. */
  temples: [P[], P[]];
  templeVisible: [boolean, boolean];
  bridge: P[];
  /** Frame thickness in pixels (3.5 mm at the head's distance). */
  frameWidth: number;
}

/**
 * The glasses on this face: lens plane just in front of the nose bridge with a slight wrap, lenses centred on the tracked eyes, temples
 * running back past the tracked temple points. Pure, unit-tested.
 */
export function glassesGeometry(hf: HeadFrame): GlassesGeometry {
  const eyeR = avg(hf.local(33), hf.local(133)), eyeL = avg(hf.local(362), hf.local(263));
  const eyeW = (Math.hypot(hf.local(33)[0] - hf.local(133)[0], hf.local(33)[1] - hf.local(133)[1]) + Math.hypot(hf.local(362)[0] - hf.local(263)[0], hf.local(362)[1] - hf.local(263)[1])) / 2;
  const bridge = hf.local(168);
  const midX = (eyeR[0] + eyeL[0]) / 2;
  const planeZ = bridge[2] + 0.25;
  const wrap = (x: number) => planeZ - 0.03 * (x - midX) * (x - midX);
  const lw = eyeW * 1.72, lh = lw * 0.74, rad = lh * 0.36;
  const lensY = (eyeR[1] + eyeL[1]) / 2 + 0.12;
  const toImg = (q: V): P => { const p = hf.project(q); return [p.x, p.y]; };
  const lens3 = (cx: number) => roundRect2(cx, lensY, lw, lh, rad).map(([x, y]) => [x, y, wrap(x)] as V);
  const lensR = lens3(eyeR[0]), lensL = lens3(eyeL[0]);
  // Hinges at the outer lens edges; the temples run back to just past the temple landmarks (towards the ears).
  const outerR = Math.min(...lensR.map((p) => p[0])), outerL = Math.max(...lensL.map((p) => p[0]));
  const hingeR: V = [outerR, lensY + lh * 0.18, wrap(outerR)], hingeL: V = [outerL, lensY + lh * 0.18, wrap(outerL)];
  const tR = hf.local(127), tL = hf.local(356);
  const templeR: V[] = [hingeR, [tR[0] - 0.35, hingeR[1] - 0.2, tR[2] - 0.6], [tR[0] - 0.45, hingeR[1] - 0.6, tR[2] - 4.5]];
  const templeL: V[] = [hingeL, [tL[0] + 0.35, hingeL[1] - 0.2, tL[2] - 0.6], [tL[0] + 0.45, hingeL[1] - 0.6, tL[2] - 4.5]];
  // A temple is seen from the side it lies on: its outward normal (+-x in the head frame) must face the camera.
  const templeVisible: [boolean, boolean] = [hf.facing([-1, 0, 0.15]) > -0.05, hf.facing([1, 0, 0.15]) > -0.05];
  const innerR = Math.max(...lensR.map((p) => p[0])), innerL = Math.min(...lensL.map((p) => p[0]));
  const bridgePts: V[] = [];
  for (let k = 0; k <= 8; k++) {
    const u = k / 8, x = innerR + (innerL - innerR) * u;
    bridgePts.push([x, lensY + lh * 0.12 + Math.sin(Math.PI * u) * 0.35, wrap(x) + 0.05]);
  }
  return {
    lenses: [lensR.map(toImg), lensL.map(toImg)],
    centres: [toImg([eyeR[0], lensY, wrap(eyeR[0])]), toImg([eyeL[0], lensY, wrap(eyeL[0])])],
    temples: [templeR.map(toImg), templeL.map(toImg)],
    templeVisible,
    bridge: bridgePts.map(toImg),
    frameWidth: Math.max(1.5, 0.35 * hf.pxPerCm),
  };
}

/** Convex hull (monotone chain). */
function hull(pts: P[]): P[] {
  const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o: P, a: P, b: P) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo: P[] = [], up: P[] = [];
  for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (let i = p.length - 1; i >= 0; i--) { const q = p[i]; while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

export interface CapGeometry {
  /** Outline of the crown (the visible part of the knitted dome) in image pixels. */
  crown: P[];
  /** Front-facing quads of the folded cuff, back to front. */
  cuff: P[][];
  /** Image point of the crown's top (for the highlight). */
  top: P;
  pxPerCm: number;
}

/**
 * A beanie: the upper part of an ellipsoid fitted around the skull (width from the temples, front just ahead of the forehead), cut by a
 * plane a little below the forehead top, with a 2.6 cm cuff. Pure, unit-tested.
 */
export function capGeometry(hf: HeadFrame): CapGeometry {
  const tR = hf.local(127), tL = hf.local(356), fore = hf.local(10);
  const cx = (tR[0] + tL[0]) / 2, cz = (tR[2] + tL[2]) / 2 - 2.2, cy = fore[1] - 3.2;
  const rx = Math.abs(tL[0] - tR[0]) / 2 * 1.17, ry = fore[1] - cy + 6.4, rz = Math.max(6, fore[2] - cz + 0.7);
  const yb = (z: number) => fore[1] - 1.0 + 0.12 * (z - fore[2]); // brim height: slightly lower towards the back of the head
  const at = (az: number, y: number, k = 1): V => {
    const yy = Math.max(-0.999, Math.min(0.999, (y - cy) / ry)), r = Math.sqrt(1 - yy * yy);
    return [cx + Math.sin(az) * rx * r * k, y, cz + Math.cos(az) * rz * r * k];
  };
  const toImg = (q: V): P => { const p = hf.project(q); return [p.x, p.y]; };
  const N = 48;
  const pts: P[] = [];
  for (let a = 0; a < N; a++) {
    const az = (a / N) * 2 * Math.PI;
    const base = at(az, 0).slice() as V;
    const y0 = yb(base[2]);
    // Only the part of the dome that faces the camera is seen: the back of it is behind the head (and with the chin up, its back rim would
    // otherwise drop below the eyes in the picture).
    for (let k = 0; k <= 8; k++) {
      const q = at(az, y0 + (cy + ry - y0) * (k / 8) * 0.999);
      if (hf.facing([(q[0] - cx) / (rx * rx), (q[1] - cy) / (ry * ry), (q[2] - cz) / (rz * rz)]) >= -1e-4) pts.push(toImg(q));
    }
  }
  const cuff: { quad: P[]; depth: number }[] = [];
  for (let a = 0; a < N; a++) {
    const a0 = (a / N) * 2 * Math.PI, a1 = ((a + 1) / N) * 2 * Math.PI, am = (a0 + a1) / 2;
    const n: V = [Math.sin(am) / rx, 0, Math.cos(am) / rz];
    if (hf.facing(n) <= 0) continue;
    const yb0 = yb(at(a0, 0)[2]), yb1 = yb(at(a1, 0)[2]);
    const q = [at(a0, yb0 - 0.2, 1.035), at(a1, yb1 - 0.2, 1.035), at(a1, yb1 + 2.6, 1.035), at(a0, yb0 + 2.6, 1.035)];
    cuff.push({ quad: q.map(toImg), depth: hf.project(at(am, yb0 + 1.2, 1.035)).depth });
  }
  cuff.sort((x, y) => x.depth - y.depth);
  return { crown: hull(pts), cuff: cuff.map((c) => c.quad), top: toImg([cx, cy + ry, cz]), pxPerCm: hf.pxPerCm };
}

const pt = (lm: ArrayLike<number>, i: number, w: number, h: number): P => [lm[i * 3] * w, lm[i * 3 + 1] * h];
const dist = (a: P, b: P) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const LOWER_JAW = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454];

function path(ctx: CanvasRenderingContext2D, pts: P[], close = true): void {
  ctx.beginPath();
  pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
  if (close) ctx.closePath();
}

function drawGlasses(ctx: CanvasRenderingContext2D, lm: ArrayLike<number>, w: number, h: number, hf: HeadFrame, tint: boolean): void {
  const g = glassesGeometry(hf);
  const frame = tint ? '#121318' : '#2b2420';
  ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  // Temples: only on the side that faces the camera, and only outside the face outline (the head hides the rest).
  ctx.save();
  ctx.beginPath(); ctx.rect(0, 0, w, h);
  LM.faceOval.forEach((i, k) => { const p = pt(lm, i, w, h); if (k) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); });
  ctx.closePath(); ctx.clip('evenodd');
  ctx.strokeStyle = frame; ctx.lineWidth = g.frameWidth * 0.8;
  g.temples.forEach((t, k) => { if (g.templeVisible[k]) { path(ctx, t, false); ctx.stroke(); } });
  ctx.restore();
  // Soft contact shadow of the frame on the skin, then the lenses, then the frame.
  ctx.save();
  ctx.shadowColor = 'rgba(0,0,0,0.35)'; ctx.shadowBlur = g.frameWidth * 2.2; ctx.shadowOffsetY = g.frameWidth * 1.2;
  ctx.strokeStyle = 'rgba(0,0,0,0.01)'; ctx.lineWidth = g.frameWidth;
  for (const l of g.lenses) { path(ctx, l); ctx.stroke(); }
  ctx.restore();
  for (const l of g.lenses) {
    path(ctx, l);
    if (tint) {
      const ys = l.map((p) => p[1]), y0 = Math.min(...ys), y1 = Math.max(...ys);
      const gr = ctx.createLinearGradient(0, y0, 0, y1);
      gr.addColorStop(0, 'rgba(14,16,22,0.9)'); gr.addColorStop(1, 'rgba(48,52,62,0.8)');
      ctx.fillStyle = gr;
    } else ctx.fillStyle = 'rgba(205,225,255,0.06)';
    ctx.fill();
    // A faint reflection band across the upper part of the lens.
    ctx.save(); path(ctx, l); ctx.clip();
    const xs = l.map((p) => p[0]), ys = l.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const rg = ctx.createLinearGradient(x0, y0, x1, y1);
    rg.addColorStop(0.15, 'rgba(255,255,255,0)'); rg.addColorStop(0.3, `rgba(255,255,255,${tint ? 0.14 : 0.1})`); rg.addColorStop(0.45, 'rgba(255,255,255,0)');
    ctx.fillStyle = rg; ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    ctx.restore();
  }
  ctx.strokeStyle = frame; ctx.lineWidth = g.frameWidth;
  for (const l of g.lenses) { path(ctx, l); ctx.stroke(); }
  ctx.lineWidth = g.frameWidth * 0.85; path(ctx, g.bridge, false); ctx.stroke();
  // A thin highlight along the top of the frame.
  ctx.strokeStyle = 'rgba(255,255,255,0.12)'; ctx.lineWidth = Math.max(0.8, g.frameWidth * 0.25);
  for (const l of g.lenses) { path(ctx, l.slice(Math.floor(l.length * 0.25), Math.ceil(l.length * 0.5)), false); ctx.stroke(); }
}

function drawCap(ctx: CanvasRenderingContext2D, hf: HeadFrame): void {
  const c = capGeometry(hf);
  const s = c.pxPerCm;
  path(ctx, c.crown);
  const ys = c.crown.map((p) => p[1]);
  const gr = ctx.createRadialGradient(c.top[0], c.top[1] + s * 3, s * 1, c.top[0], c.top[1] + s * 6, s * 14);
  gr.addColorStop(0, '#45577c'); gr.addColorStop(1, '#222b40');
  ctx.save();
  ctx.shadowColor = 'rgba(0,0,0,0.35)'; ctx.shadowBlur = s * 0.8; ctx.shadowOffsetY = s * 0.3;
  ctx.fillStyle = gr; ctx.fill();
  ctx.restore();
  // Knit ribs on the crown: faint vertical strokes clipped to it.
  ctx.save(); path(ctx, c.crown); ctx.clip();
  ctx.strokeStyle = 'rgba(255,255,255,0.05)'; ctx.lineWidth = Math.max(1, s * 0.12);
  const xs = c.crown.map((p) => p[0]); const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  for (let x = x0; x < x1; x += s * 0.6) { ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x + (c.top[0] - (x0 + x1) / 2) * 0.05, y1); ctx.stroke(); }
  ctx.restore();
  for (const q of c.cuff) {
    path(ctx, q); ctx.fillStyle = '#1b2336'; ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.06)'; ctx.lineWidth = Math.max(0.6, s * 0.08);
    ctx.beginPath(); ctx.moveTo(q[0][0], q[0][1]); ctx.lineTo(q[3][0], q[3][1]); ctx.stroke();
  }
}

function drawMask(ctx: CanvasRenderingContext2D, lm: ArrayLike<number>, w: number, h: number): void {
  const jaw = LOWER_JAW.map((i) => pt(lm, i, w, h));
  const first = jaw[0], last = jaw[jaw.length - 1];
  const bridge = pt(lm, 168, w, h), nR = pt(lm, 123, w, h), nL = pt(lm, 352, w, h), chin = pt(lm, 152, w, h);
  const top: P = [bridge[0], bridge[1] + dist(bridge, pt(lm, 1, w, h)) * 0.1];
  const fw = dist(first, last);
  const g = ctx.createLinearGradient(0, bridge[1], 0, chin[1]);
  g.addColorStop(0, '#d3e8f3'); g.addColorStop(1, '#adcde0');
  const startR: P = [first[0], first[1] - (first[1] - nR[1]) * 0.15], startL: P = [last[0], last[1] - (last[1] - nL[1]) * 0.15];
  const outline = () => {
    ctx.beginPath();
    ctx.moveTo(startR[0], startR[1]);
    ctx.quadraticCurveTo(nR[0], nR[1], top[0], top[1]);
    ctx.quadraticCurveTo(nL[0], nL[1], startL[0], startL[1]);
    for (let i = jaw.length - 1; i >= 0; i--) ctx.lineTo(jaw[i][0], jaw[i][1]);
    ctx.closePath();
  };
  ctx.save(); ctx.shadowColor = 'rgba(0,0,0,0.3)'; ctx.shadowBlur = fw * 0.03; ctx.shadowOffsetY = fw * 0.01;
  outline(); ctx.fillStyle = g; ctx.fill(); ctx.restore();
  outline(); ctx.lineWidth = Math.max(1.5, fw * 0.008); ctx.strokeStyle = 'rgba(90,130,160,0.8)'; ctx.stroke();
  ctx.save(); outline(); ctx.clip();
  // Pleats, and a soft shade along the nose ridge and the chin (the fabric curves away there).
  ctx.strokeStyle = 'rgba(110,150,180,0.5)'; ctx.lineWidth = Math.max(1, fw * 0.006);
  for (const k of [0.3, 0.5, 0.7]) {
    ctx.beginPath();
    ctx.moveTo(startR[0], startR[1] + (chin[1] - startR[1]) * k * 0.5);
    ctx.quadraticCurveTo(top[0], top[1] + (chin[1] - top[1]) * k * 1.1, startL[0], startL[1] + (chin[1] - startL[1]) * k * 0.5);
    ctx.stroke();
  }
  const sideShade = ctx.createLinearGradient(first[0], 0, last[0], 0);
  sideShade.addColorStop(0, 'rgba(40,70,95,0.22)'); sideShade.addColorStop(0.3, 'rgba(40,70,95,0)'); sideShade.addColorStop(0.7, 'rgba(40,70,95,0)'); sideShade.addColorStop(1, 'rgba(40,70,95,0.22)');
  ctx.fillStyle = sideShade; ctx.fillRect(Math.min(first[0], last[0]) - fw, Math.min(top[1], chin[1]) - fw, fw * 3, fw * 3);
  ctx.restore();
  ctx.strokeStyle = 'rgba(235,245,250,0.85)'; ctx.lineWidth = Math.max(1.5, fw * 0.007);
  const eR = pt(lm, 234, w, h), eL = pt(lm, 454, w, h), lift = (chin[1] - nR[1]) * 0.12;
  ctx.beginPath(); ctx.moveTo(startR[0], startR[1]); ctx.lineTo(eR[0] - fw * 0.04, eR[1] - lift); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(startL[0], startL[1]); ctx.lineTo(eL[0] + fw * 0.04, eL[1] - lift); ctx.stroke();
}

export interface AccessoryOptions {
  /** Scene brightness factor (skin luma / a typical 150): dims the accessory in a dark room so it does not glow. */
  light?: number;
  /** Hand mask (alpha = hand) already scaled to the frame: the accessory is erased where a hand covers it. */
  hands?: CanvasImageSource | null;
}

/** Clears the overlay and draws `kind` on the tracked face (landmarks null = nothing drawn). */
export function drawAccessory(ctx: CanvasRenderingContext2D, kind: AccessoryKind, lm: ArrayLike<number> | null, w: number, h: number, opts: AccessoryOptions = {}): void {
  ctx.clearRect(0, 0, w, h);
  if (kind === 'none' || !lm || lm.length < 468 * 3) return;
  const light = Math.min(1.1, Math.max(0.45, opts.light ?? 1));
  ctx.save();
  if (Math.abs(light - 1) > 0.02 && 'filter' in ctx) ctx.filter = `brightness(${light.toFixed(2)})`;
  if (kind === 'mask') drawMask(ctx, lm, w, h);
  else {
    const hf = headFrame(lm, w, h);
    if (hf) {
      if (kind === 'glasses') drawGlasses(ctx, lm, w, h, hf, false);
      else if (kind === 'sunglasses') drawGlasses(ctx, lm, w, h, hf, true);
      else if (kind === 'cap') drawCap(ctx, hf);
    }
  }
  ctx.restore();
  if (opts.hands) {
    ctx.save(); ctx.globalCompositeOperation = 'destination-out';
    ctx.drawImage(opts.hands, 0, 0, w, h);
    ctx.restore();
  }
}
