/**
 * Fits the procedural 3D hair to the person's real hair, from hair-segmentation masks of a few scan
 * frames (front, sides). Pure (no DOM / three.js), so it is unit-testable.
 *
 *  - Presence (hairline): for head directions facing a camera, is the scalp point projected onto hair?
 *  - Thickness (volume): for directions near a frame's silhouette, march outward from the scalp until
 *    the projection leaves the hair mask (a per-view visual-hull depth along the head normal).
 *  - Colour: hair pixels (highlights trimmed) overall, plus a per-vertex colour where seen.
 *  - Unseen directions (typically the back of the head) are filled from the mirrored side, then
 *    diffused with decaying confidence so the renderer blends them into the style default.
 */
import { createImage, type RGBAImage } from '../core/image';
import { pushPullFill } from '../reconstruct/inpaint';
import type { HeadRig } from './head';
import { N_LAT, N_LON } from './head';

export interface HairFitView {
  image: RGBAImage;
  /** Hair confidence per pixel, image size. */
  mask: Float32Array;
  /** Model cm -> observation frame (x*W, -y*H, -z*W) of this image. R row-major. */
  sim: { s: number; R: ArrayLike<number>; t: ArrayLike<number> };
}

export interface HairFit {
  /** 0..1 hair coverage per head-grid vertex. */
  presence: Float32Array;
  /** Hair thickness above the scalp (cm) per vertex. */
  thickness: Float32Array;
  /** 0..1 trust in presence / thickness per vertex (measured ≈ 1, filled lower, unseen 0). */
  presenceConf: Float32Array;
  thicknessConf: Float32Array;
  /** Overall hair colour, sRGB 0..255 (null if too few hair pixels). */
  color: [number, number, number] | null;
  /** Per-vertex observed hair colour sRGB 0..255 (or the overall colour where unseen). */
  vertexColor: Float32Array;
  /**
   * The person's real hair projected from the frames onto the head, as a lat-long texture
   * (u = azimuth -π..π, row 0 = crown), unseen parts filled from the nearest seen hair. Null if no hair seen.
   */
  texture: RGBAImage | null;
  /** Lowest point (model y, cm) the hair hangs to beside the face in the most frontal frame, or null. */
  hangY: number | null;
  /**
   * The person's real skin projected onto the head shell where a frame saw it head-on (upper forehead,
   * temples, neck), same lat-long layout as `texture` but 256x128; unseen parts are the skin colour.
   */
  skinTexture: RGBAImage | null;
}

export const HAIR_TEX_W = 512, HAIR_TEX_H = 256;

const MAX_THICK = 6;   // cm
const STEP = 0.25;     // cm

function sample(mask: Float32Array, w: number, h: number, x: number, y: number): number {
  if (x < 0 || y < 0 || x > w - 1 || y > h - 1) return -1;
  const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
  const fx = x - x0, fy = y - y0;
  return (mask[y0 * w + x0] * (1 - fx) + mask[y0 * w + x1] * fx) * (1 - fy) + (mask[y1 * w + x0] * (1 - fx) + mask[y1 * w + x1] * fx) * fy;
}

export function fitHair(rig: Pick<HeadRig, 'dirs' | 'scalp' | 'frame'>, views: HairFitView[], skin?: [number, number, number]): HairFit {
  const W = N_LON + 1, NV = (N_LAT + 1) * W;
  const C = rig.frame.center;
  const presence = new Float32Array(NV), thickness = new Float32Array(NV);
  const pW = new Float32Array(NV), tW = new Float32Array(NV);
  /** Per-vertex thickness upper bounds from each view (visual hull: the real extent is their minimum). */
  const bounds: number[][] = Array.from({ length: NV }, () => []);
  const vcol = new Float32Array(NV * 3), cW = new Float32Array(NV);
  const hairLum: number[] = [], hairPx: [number, number, number][] = [];

  for (const v of views) {
    const { mask, image } = v;
    const w = image.width, h = image.height;
    const { s, R, t } = v.sim;
    const proj = (x: number, y: number, z: number): [number, number] => [
      s * (R[0] * x + R[1] * y + R[2] * z) + t[0],
      -(s * (R[3] * x + R[4] * y + R[5] * z) + t[1]),
    ];
    // Overall hair colour from confident hair pixels.
    for (let i = 0; i < mask.length; i += 3) {
      if (mask[i] < 0.85) continue;
      const k = i * 4;
      const px: [number, number, number] = [image.data[k], image.data[k + 1], image.data[k + 2]];
      hairPx.push(px);
      hairLum.push(0.3 * px[0] + 0.59 * px[1] + 0.11 * px[2]);
    }
    for (let k = 0; k < NV; k++) {
      const dx = rig.dirs[k * 3], dy = rig.dirs[k * 3 + 1], dz = rig.dirs[k * 3 + 2];
      if (dy < -0.6) continue; // neck / under the jaw
      const facing = R[6] * dx + R[7] * dy + R[8] * dz; // > 0: toward this camera
      const sx = rig.scalp[k * 3], sy = rig.scalp[k * 3 + 1], sz = rig.scalp[k * 3 + 2];
      const r0 = Math.hypot(sx - C[0], sy - C[1], sz - C[2]);
      // Presence + colour only from views that see this part of the head fairly head-on: near a view's
      // silhouette the point can land just off the head (background) and would read as "no hair".
      if (facing > 0.45) {
        let m = -1, bestP: [number, number] | null = null;
        for (const off of [0, 0.4, 0.9]) {
          const [px, py] = proj(C[0] + dx * (r0 + off), C[1] + dy * (r0 + off), C[2] + dz * (r0 + off));
          const q = sample(mask, w, h, px, py);
          if (q > m) { m = q; bestP = [px, py]; }
        }
        if (m >= 0) {
          const ramp = Math.min(1, Math.max(0, (facing - 0.45) / 0.3));
          const wt = ramp * ramp * (3 - 2 * ramp) * facing * facing;
          presence[k] += m * wt; pW[k] += wt;
          if (m > 0.6 && bestP) {
            const xi = Math.round(bestP[0]), yi = Math.round(bestP[1]), q = (yi * w + xi) * 4;
            const cw = wt * m;
            vcol[k * 3] += image.data[q] * cw; vcol[k * 3 + 1] += image.data[q + 1] * cw; vcol[k * 3 + 2] += image.data[q + 2] * cw;
            cW[k] += cw;
          }
        }
      }
      // Thickness from views where this direction is near the silhouette.
      const af = Math.abs(facing);
      if (af < 0.55) {
        let thick = -1, started = false, inImage = true;
        for (let d = 0; d <= MAX_THICK; d += STEP) {
          const [px, py] = proj(C[0] + dx * (r0 + d), C[1] + dy * (r0 + d), C[2] + dz * (r0 + d));
          const q = sample(mask, w, h, px, py);
          if (q < 0) { inImage = false; break; }
          if (q > 0.5) { started = true; thick = d; } else if (started || d > 1.0) break;
        }
        if (inImage) {
          const wt = (1 - af / 0.55) ** 2;
          bounds[k].push(Math.max(0, thick));
          tW[k] += wt;
        }
      }
    }
  }

  const presenceConf = new Float32Array(NV), thicknessConf = new Float32Array(NV);
  for (let k = 0; k < NV; k++) {
    if (pW[k] > 0) { presence[k] /= pW[k]; presenceConf[k] = Math.min(1, pW[k] / 0.35); }
    if (bounds[k].length) {
      // Each view only bounds the hair from above (a point outside ANY silhouette is outside the hair),
      // so take the minimum; with 3+ views the second smallest, so one bad mask can't punch a hole.
      const b = bounds[k].sort((x, y) => x - y);
      thickness[k] = b[b.length >= 3 ? 1 : 0];
      thicknessConf[k] = Math.min(1, tW[k] / 0.4);
    }
  }

  // Overall colour: trimmed mean (drop the brightest 10% = highlights, darkest 5% = shadow).
  let color: [number, number, number] | null = null;
  if (hairPx.length > 60) {
    const idx = hairLum.map((l, i) => [l, i]).sort((a, b) => a[0] - b[0]);
    const lo = Math.floor(idx.length * 0.05), hi = Math.floor(idx.length * 0.9);
    const acc = [0, 0, 0];
    for (let q = lo; q < hi; q++) { const p = hairPx[idx[q][1]]; acc[0] += p[0]; acc[1] += p[1]; acc[2] += p[2]; }
    const n = Math.max(1, hi - lo);
    color = [acc[0] / n, acc[1] / n, acc[2] / n];
  }
  const vertexColor = new Float32Array(NV * 3);
  for (let k = 0; k < NV; k++) {
    for (let c = 0; c < 3; c++) {
      vertexColor[k * 3 + c] = cW[k] > 0.05 ? vcol[k * 3 + c] / cW[k] : color ? color[c] : 40;
    }
  }

  // ---- fill the unseen: mirror, then diffuse with decaying confidence ----------------------------
  const mirror = (arr: Float32Array, conf: Float32Array) => {
    const a2 = new Float32Array(arr), c2 = new Float32Array(conf);
    for (let j = 0; j <= N_LAT; j++) for (let i = 0; i <= N_LON; i++) {
      const k = j * W + i, m = j * W + (N_LON - i);
      if (conf[m] * 0.9 > conf[k]) {
        const wk = conf[k], wm = conf[m] * 0.9;
        a2[k] = (arr[k] * wk + arr[m] * wm) / (wk + wm);
        c2[k] = wm;
      }
    }
    arr.set(a2); conf.set(c2);
  };
  const diffuse = (arr: Float32Array, conf: Float32Array, iters: number, decay: number) => {
    const a2 = new Float32Array(NV), c2 = new Float32Array(NV);
    const col = (i: number) => ((i % N_LON) + N_LON) % N_LON;
    for (let it = 0; it < iters; it++) {
      for (let j = 0; j <= N_LAT; j++) for (let i = 0; i < N_LON; i++) {
        const k = j * W + i;
        if (conf[k] >= 0.95) { a2[k] = arr[k]; c2[k] = conf[k]; continue; }
        let sa = arr[k] * conf[k], sw = conf[k], cmax = conf[k];
        const nb = [j > 0 ? (j - 1) * W + i : -1, j < N_LAT ? (j + 1) * W + i : -1, j * W + col(i - 1), j * W + col(i + 1)];
        for (const q of nb) {
          if (q < 0) continue;
          sa += arr[q] * conf[q]; sw += conf[q];
          cmax = Math.max(cmax, conf[q] * decay);
        }
        a2[k] = sw > 1e-6 ? sa / sw : arr[k];
        c2[k] = cmax;
      }
      for (let j = 0; j <= N_LAT; j++) { a2[j * W + N_LON] = a2[j * W]; c2[j * W + N_LON] = c2[j * W]; }
      arr.set(a2); conf.set(c2);
    }
  };
  mirror(presence, presenceConf);
  mirror(thickness, thicknessConf);
  // Confidence decays fast away from what was seen, so the never-seen back blends into the natural
  // default (rendered by head.ts) instead of copying thick side hair all the way round as a slab.
  diffuse(presence, presenceConf, 30, 0.82);
  diffuse(thickness, thicknessConf, 30, 0.78);
  for (let k = 0; k < NV; k++) thickness[k] = Math.min(MAX_THICK, Math.max(0, thickness[k]));

  // (No downward extension of the hairline: FaceViewer keeps hair-coloured texels at the face's top
  // edge visible, so the photo's own hairline shows; extending the 3D hair over the forehead put a
  // skin-coloured strip in front of it.)
  const DROP = 0;
  const p0 = new Float32Array(presence);
  for (let j = 0; j <= N_LAT; j++) for (let i = 0; i <= N_LON; i++) {
    const th = (i / N_LON) * 2 * Math.PI - Math.PI;
    const front = Math.cos(th);
    if (front < 0.2) continue;
    const k = j * W + i;
    for (let q = 1; q <= DROP && j - q >= 0; q++) {
      const v = p0[(j - q) * W + i] * (1 - 0.06 * q) * Math.min(1, front / 0.5);
      if (v > presence[k]) presence[k] = v;
    }
  }
  // Smooth the coverage map a little (a grid-blocky hairline looks artificial).
  const col = (i: number) => ((i % N_LON) + N_LON) % N_LON;
  for (let it = 0; it < 2; it++) {
    const p1 = new Float32Array(presence);
    for (let j = 1; j < N_LAT; j++) for (let i = 0; i < N_LON; i++) {
      const k = j * W + i;
      presence[k] = 0.4 * p1[k] + 0.15 * (p1[(j - 1) * W + i] + p1[(j + 1) * W + i] + p1[j * W + col(i - 1)] + p1[j * W + col(i + 1)]);
    }
    for (let j = 0; j <= N_LAT; j++) presence[j * W + N_LON] = presence[j * W];
  }

  const hangY = measureHang(rig, views);
  const texture = bakeHairTexture(rig, views, presence, thickness, color, skin ?? null, hangY);
  const skinTexture = skin ? bakeSkinTexture(rig, views, presence, skin) : null;
  return { presence, thickness, presenceConf, thicknessConf, color, vertexColor, texture, hangY, skinTexture };
}

/**
 * Projective texturing of the hair: each texel's point on the hair surface is projected into every frame
 * that faces it; hair pixels (mask) are blended, weighted toward the most head-on frame. Unseen texels
 * (back of the head) get a smooth push-pull fill of the seen hair plus fine strand variation.
 */
function bakeHairTexture(
  rig: Pick<HeadRig, 'dirs' | 'scalp' | 'frame'>, views: HairFitView[],
  presence: Float32Array, thickness: Float32Array, color: [number, number, number] | null,
  skin: [number, number, number] | null, hangY: number | null = null,
): RGBAImage | null {
  if (!color) return null;
  const W = N_LON + 1, TW = HAIR_TEX_W, TH = HAIR_TEX_H;
  const C = rig.frame.center;
  let jW = 0;
  for (let j = 0; j <= N_LAT; j++) if (Math.cos((j / N_LAT) * Math.PI) > -0.1) jW = j;
  const r0 = new Float32Array((N_LAT + 1) * W);
  for (let k = 0; k < r0.length; k++) r0[k] = Math.hypot(rig.scalp[k * 3] - C[0], rig.scalp[k * 3 + 1] - C[1], rig.scalp[k * 3 + 2] - C[2]);
  const grid = (arr: Float32Array, gi: number, gj: number): number => {
    const i0 = Math.min(N_LON - 1, Math.floor(gi)), j0 = Math.min(N_LAT - 1, Math.floor(gj));
    const fi = gi - i0, fj = gj - j0;
    const a = arr[j0 * W + i0], b = arr[j0 * W + i0 + 1], c = arr[(j0 + 1) * W + i0], d = arr[(j0 + 1) * W + i0 + 1];
    return (a * (1 - fi) + b * fi) * (1 - fj) + (c * (1 - fi) + d * fi) * fj;
  };
  const R = new Float32Array(TW * TH), G = new Float32Array(TW * TH), B = new Float32Array(TW * TH), Wt = new Float32Array(TW * TH);
  const Mk = new Float32Array(TW * TH); // weighted mean raw mask confidence per texel
  // Colour only from well inside the hair: erode each mask (3 px min filter) so pixels on the hair /
  // background boundary (often the bright wall) never paint the hair; and skip outliers much brighter
  // than the person's hair (highlights on skin, wall).
  const eroded = views.map((v) => erodeMask(v.mask, v.image.width, v.image.height, 3));
  const hairLum = 0.3 * color[0] + 0.59 * color[1] + 0.11 * color[2];
  const maxLum = Math.max(60, hairLum * 2.4);
  for (let y = 0; y < TH; y++) {
    const phi = ((y + 0.5) / TH) * Math.PI;
    const gj = (phi / Math.PI) * N_LAT;
    for (let x = 0; x < TW; x++) {
      const th = ((x + 0.5) / TW) * 2 * Math.PI - Math.PI;
      const gi = ((th + Math.PI) / (2 * Math.PI)) * N_LON;
      if (grid(presence, gi, gj) < 0.15) continue;
      const dx = Math.sin(phi) * Math.sin(th), dy = Math.cos(phi), dz = Math.sin(phi) * Math.cos(th);
      const rr = grid(r0, gi, gj) + 0.6 * grid(thickness, gi, gj);
      let px3 = C[0] + dx * rr, py3 = C[1] + dy * rr, pz3 = C[2] + dz * rr;
      // Long hair hangs: project the texel from where the hanging sheet is (same rule as head.ts).
      if (hangY != null && hangY < C[1] - 2 && gj > jW) {
        const tt = Math.abs(th) / Math.PI;
        const cw = Math.min(1, Math.max(0, (tt - 0.36) / 0.09));
        if (cw > 0) {
          const phiW = (jW / N_LAT) * Math.PI;
          const dWx = Math.sin(phiW) * Math.sin(th), dWy = Math.cos(phiW), dWz = Math.sin(phiW) * Math.cos(th);
          const rW = grid(r0, gi, jW) + 1.0;
          const sN = (gj - jW) / Math.max(1, N_LAT - jW);
          const front = Math.max(0, Math.cos(th));
          const backness = Math.max(0, -Math.cos(th));
          const hs = 1 + 0.05 * Math.sin(Math.PI * sN) - (0.16 + 0.12 * backness) * sN * sN - 0.12 * sN * front;
          const yW = C[1] + dWy * rW;
          const cx3 = C[0] + dWx * rW * hs, cy3 = yW + (hangY - yW) * sN, cz3 = C[2] + dWz * rW * hs;
          px3 += (cx3 - px3) * cw; py3 += (cy3 - py3) * cw; pz3 += (cz3 - pz3) * cw;
        }
      }
      const t = y * TW + x;
      for (let vi = 0; vi < views.length; vi++) {
        const v = views[vi];
        const { s, R: M, t: tr } = v.sim;
        const facing = M[6] * dx + M[7] * dy + M[8] * dz;
        if (facing < 0.2) continue;
        const u = s * (M[0] * px3 + M[1] * py3 + M[2] * pz3) + tr[0];
        const w = -(s * (M[3] * px3 + M[4] * py3 + M[5] * pz3) + tr[1]);
        const iw = v.image.width, ih = v.image.height;
        if (u < 0 || w < 0 || u > iw - 1 || w > ih - 1) continue;
        const m = sample(eroded[vi], iw, ih, u, w);
        if (m < 0.55) continue;
        {
          const q = (Math.round(w) * iw + Math.round(u)) * 4, d0 = v.image.data;
          if (0.3 * d0[q] + 0.59 * d0[q + 1] + 0.11 * d0[q + 2] > maxLum) continue;
        }
        const wt = facing * facing * facing * m * m;
        const x0 = Math.floor(u), y0 = Math.floor(w), x1 = Math.min(iw - 1, x0 + 1), y1 = Math.min(ih - 1, y0 + 1);
        const fx = u - x0, fy = w - y0, d = v.image.data;
        for (let c = 0; c < 3; c++) {
          const val = (d[(y0 * iw + x0) * 4 + c] * (1 - fx) + d[(y0 * iw + x1) * 4 + c] * fx) * (1 - fy)
            + (d[(y1 * iw + x0) * 4 + c] * (1 - fx) + d[(y1 * iw + x1) * 4 + c] * fx) * fy;
          (c === 0 ? R : c === 1 ? G : B)[t] += val * wt;
        }
        Wt[t] += wt;
        Mk[t] += sample(v.mask, iw, ih, u, w) * wt;
      }
    }
  }
  let seen = 0;
  const conf = new Float32Array(TW * TH);
  for (let t = 0; t < conf.length; t++) {
    if (Wt[t] > 0) { R[t] /= Wt[t]; G[t] /= Wt[t]; B[t] /= Wt[t]; Mk[t] /= Wt[t]; conf[t] = Math.min(1, Wt[t] / 0.25); seen++; }
    else Mk[t] = 1;
  }
  if (seen < 200) return null;
  // The back of the head is never seen: continue the real hair from the sides by mirroring each row
  // across the edge of what was seen (keeps real strands, highlights and colour variation), a little
  // darker as it goes round. Push-pull then only fills what is still missing.
  const half = TW >> 1;
  for (let y = 0; y < TH; y++) {
    const row = y * TW;
    let xR = -1, xL = -1;
    for (let x = half; x < TW; x++) if (conf[row + x] > 0.3) xR = x;
    for (let x = half; x >= 0; x--) if (conf[row + x] > 0.3) xL = x;
    const mirror = (x: number, edge: number) => {
      const xm = 2 * edge - x;
      if (xm < 0 || xm >= TW) return;
      const m = row + xm, t = row + x;
      if (conf[m] <= 0.3 || conf[t] > 0.3) return;
      const dist = Math.abs(x - edge) / (TW / 4);
      const shade = 1 - 0.12 * Math.min(1, dist);
      R[t] = R[m] * shade; G[t] = G[m] * shade; B[t] = B[m] * shade;
      conf[t] = 0.55 * conf[m] * (1 - 0.5 * Math.min(1, dist));
      Mk[t] = Mk[m];
    };
    if (xR > half + 4) for (let x = xR + 1; x < TW; x++) mirror(x, xR);
    if (xL >= 0 && xL < half - 4) for (let x = xL - 1; x >= 0; x--) mirror(x, xL);
  }
  pushPullFill([R, G, B], conf, TW, TH, color);
  // Unseen parts: fine strand-like variation around the filled colour (vertical streaks along v).
  let seed = 4242;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  // Soft strand variation: random per column, smoothed sideways, so unseen hair isn't a "brushed metal" stripe.
  const raw = new Float32Array(TW);
  for (let x = 0; x < TW; x++) raw[x] = rnd() - 0.5;
  const streak = new Float32Array(TW);
  for (let x = 0; x < TW; x++) { let s2 = 0; for (let k = -3; k <= 3; k++) s2 += raw[(x + k + TW) % TW]; streak[x] = s2 / 7; }
  const img = createImage(TW, TH);
  for (let y = 0; y < TH; y++) for (let x = 0; x < TW; x++) {
    const t = y * TW + x;
    const unseen = 1 - conf[t];
    // Unseen hair: soft strand clumps, slightly darker deeper down (self-shadowing toward the ends).
    const depth = Math.max(0, (y / TH - 0.5) * 2);
    const n = (1 + unseen * (0.3 * streak[x] + 0.05 * (rnd() - 0.5))) * (1 - 0.18 * unseen * depth);
    // Alpha = "hairness": texels whose colour is closer to the skin than to the hair (forehead seen
    // through a fringe, scalp in a fade) turn transparent, so the real face / scalp shows instead of a
    // skin-coloured patch painted on the hair.
    let alpha = 255;
    if (skin) {
      const dS = Math.hypot(R[t] - skin[0], G[t] - skin[1], B[t] - skin[2]);
      const dH = Math.hypot(R[t] - color[0], G[t] - color[1], B[t] - color[2]);
      const h = dS / Math.max(1, dS + dH);
      const u = Math.min(1, Math.max(0, (h - 0.38) / 0.24));
      // Confidently detected hair (shiny highlights included) always stays opaque.
      const sure = Math.min(1, Math.max(0, (Mk[t] - 0.8) / 0.12));
      alpha = Math.round(255 * Math.max(u * u * (3 - 2 * u), sure));
    }
    img.data[t * 4] = R[t] * n; img.data[t * 4 + 1] = G[t] * n; img.data[t * 4 + 2] = B[t] * n; img.data[t * 4 + 3] = alpha;
  }
  return img;
}

/** Min filter (square, radius r) of a confidence mask. */
function erodeMask(mask: Float32Array, w: number, h: number, r: number): Float32Array {
  const tmp = new Float32Array(mask.length), out = new Float32Array(mask.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let m = 1;
    for (let dx = -r; dx <= r; dx++) { const xx = Math.min(w - 1, Math.max(0, x + dx)); const v = mask[y * w + xx]; if (v < m) m = v; }
    tmp[y * w + x] = m;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let m = 1;
    for (let dy = -r; dy <= r; dy++) { const yy = Math.min(h - 1, Math.max(0, y + dy)); const v = tmp[yy * w + x]; if (v < m) m = v; }
    out[y * w + x] = m;
  }
  return out;
}

/**
 * How far down the hair hangs beside the face, from the most frontal frame: the lowest image row that
 * still has hair just outside the skull's sides (contiguous from above). Returns model y (cm) or null.
 */
function measureHang(rig: Pick<HeadRig, 'frame'>, views: HairFitView[]): number | null {
  if (!views.length) return null;
  let v = views[0];
  for (const q of views) if (q.sim.R[8] > v.sim.R[8]) v = q;
  if (v.sim.R[8] < 0.9) return null;
  const { s, t } = v.sim, C = rig.frame.center, a = rig.frame.a;
  const w = v.image.width, h = v.image.height, mask = v.mask;
  const cx = s * C[0] + t[0];
  const rowOf = (y: number) => Math.round(-(s * y + t[1]));
  const yStart = rowOf(C[1]); // from eye level down
  const inner = 0.82 * a * s, outer = 1.7 * a * s;
  let last = -1, gap = 0;
  for (let py = Math.max(0, yStart); py < h; py++) {
    let n = 0;
    for (const side of [-1, 1]) for (let dx = inner; dx <= outer; dx += 1) {
      const px = Math.round(cx + side * dx);
      if (px >= 0 && px < w && mask[py * w + px] > 0.6) n++;
    }
    if (n >= 4) { last = py; gap = 0; } else if (++gap > Math.max(4, 0.02 * h) && last >= 0) break;
  }
  if (last < 0) return null;
  return (-last - t[1]) / s;
}

/**
 * Projective texture for the skin shell: real skin from frames that see a spot head-on (not hair per the
 * mask), so the face continues into the head with the person's own skin (e.g. a forehead that extends
 * above the face mesh). Unseen texels fall back smoothly to the average skin colour.
 */
function bakeSkinTexture(
  rig: Pick<HeadRig, 'dirs' | 'scalp' | 'frame'>, views: HairFitView[], presence: Float32Array, skin: [number, number, number],
): RGBAImage {
  const W = N_LON + 1, TW = 256, TH = 128;
  const C = rig.frame.center;
  const r0 = new Float32Array((N_LAT + 1) * W);
  for (let k = 0; k < r0.length; k++) r0[k] = Math.hypot(rig.scalp[k * 3] - C[0], rig.scalp[k * 3 + 1] - C[1], rig.scalp[k * 3 + 2] - C[2]);
  const grid = (arr: Float32Array, gi: number, gj: number): number => {
    const i0 = Math.min(N_LON - 1, Math.floor(gi)), j0 = Math.min(N_LAT - 1, Math.floor(gj));
    const fi = gi - i0, fj = gj - j0;
    return (arr[j0 * W + i0] * (1 - fi) + arr[j0 * W + i0 + 1] * fi) * (1 - fj) + (arr[(j0 + 1) * W + i0] * (1 - fi) + arr[(j0 + 1) * W + i0 + 1] * fi) * fj;
  };
  const R = new Float32Array(TW * TH), G = new Float32Array(TW * TH), B = new Float32Array(TW * TH), Wt = new Float32Array(TW * TH);
  const skinLum = 0.3 * skin[0] + 0.59 * skin[1] + 0.11 * skin[2];
  for (let y = 0; y < TH; y++) {
    const phi = ((y + 0.5) / TH) * Math.PI, gj = (phi / Math.PI) * N_LAT;
    for (let x = 0; x < TW; x++) {
      const th = ((x + 0.5) / TW) * 2 * Math.PI - Math.PI, gi = ((th + Math.PI) / (2 * Math.PI)) * N_LON;
      if (grid(presence, gi, gj) > 0.6) continue; // under hair: not visible
      const dx = Math.sin(phi) * Math.sin(th), dy = Math.cos(phi), dz = Math.sin(phi) * Math.cos(th);
      const rr = grid(r0, gi, gj);
      const px3 = C[0] + dx * rr, py3 = C[1] + dy * rr, pz3 = C[2] + dz * rr;
      const t = y * TW + x;
      for (const v of views) {
        const { s, R: M, t: tr } = v.sim;
        const facing = M[6] * dx + M[7] * dy + M[8] * dz;
        if (facing < 0.6) continue; // well inside the silhouette only (never background)
        const u = s * (M[0] * px3 + M[1] * py3 + M[2] * pz3) + tr[0];
        const w = -(s * (M[3] * px3 + M[4] * py3 + M[5] * pz3) + tr[1]);
        const iw = v.image.width, ih = v.image.height;
        if (u < 1 || w < 1 || u > iw - 2 || w > ih - 2) continue;
        if (sample(v.mask, iw, ih, u, w) > 0.35) continue; // hair, not skin
        const q = (Math.round(w) * iw + Math.round(u)) * 4, d = v.image.data;
        const lum = 0.3 * d[q] + 0.59 * d[q + 1] + 0.11 * d[q + 2];
        if (lum < 0.45 * skinLum || lum > 1.8 * skinLum) continue; // shadow, background, glare
        const wt = (facing - 0.55) ** 2;
        R[t] += d[q] * wt; G[t] += d[q + 1] * wt; B[t] += d[q + 2] * wt; Wt[t] += wt;
      }
    }
  }
  const conf = new Float32Array(TW * TH);
  for (let t = 0; t < conf.length; t++) if (Wt[t] > 0) { R[t] /= Wt[t]; G[t] /= Wt[t]; B[t] /= Wt[t]; conf[t] = Math.min(1, Wt[t] / 0.02); }
  // Unseen: the average skin colour (push-pull would smear seen colour all round the head).
  for (let t = 0; t < conf.length; t++) if (conf[t] < 1) {
    const c = conf[t];
    R[t] = R[t] * c + skin[0] * (1 - c); G[t] = G[t] * c + skin[1] * (1 - c); B[t] = B[t] * c + skin[2] * (1 - c);
  }
  const img = createImage(TW, TH);
  for (let t = 0; t < conf.length; t++) { img.data[t * 4] = R[t]; img.data[t * 4 + 1] = G[t]; img.data[t * 4 + 2] = B[t]; img.data[t * 4 + 3] = 255; }
  return img;
}
