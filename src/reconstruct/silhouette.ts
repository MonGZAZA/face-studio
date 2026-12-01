/**
 * Profile silhouette refinement: make the 3D profile line (nose bridge, tip, columella, lips, chin)
 * match the real outline seen in the side views of the scan.
 *
 * Why: MediaPipe's landmarks are a learned guess of depth; on a turned head the true outline of the
 * nose and chin is right there in the photo (face against background), and it is what the clinic
 * measurements depend on (nasofrontal / nasolabial angle, tip and chin projection). Agrawal et al.
 * (WACV 2020) add exactly this kind of silhouette constraint to reach ~1 mm from a phone video.
 *
 * How (pure, unit-tested):
 *  1. For each turned view (|yaw| >= ~25 deg) project the midline profile vertices with that view's
 *     camera (the fusion's similarity). Keep only vertices that really are on the projected outline
 *     in the forward direction (nothing else of the mesh sticks out further at that height).
 *  2. March along the forward direction in a person mask (1 = person, 0 = background) to the
 *     0.5 crossing near the vertex: the signed distance is how far the real outline is in front of
 *     (or behind) the mesh. Convert px to cm of depth with the view's projected depth axis.
 *  3. Combine the views (weighted by how side-on they are), reject disagreeing / weak evidence, cap
 *     the correction, smooth along the profile, then spread it sideways with a narrow falloff
 *     (narrow on the nose, wider on lips and chin) so the surface stays smooth.
 * Only depth (model z) is changed; widths and heights stay as the landmarks measured them.
 */
import { CANONICAL_TRIANGLES } from '../data/canonicalFace';

export interface SilhouetteView {
  /** Maps fused model positions (cm) to this image: px = s*(R0.p)+t0, py = -(s*(R1.p)+t1). */
  sim: { s: number; R: ArrayLike<number>; t: ArrayLike<number> };
  /** Person probability per pixel (0..1 floats or 0..255 bytes), row-major, mask resolution. */
  mask: ArrayLike<number>;
  maskWidth: number;
  maskHeight: number;
  /** Image size the sim projects into (the mask is scaled to it). */
  width: number;
  height: number;
  yawDeg: number;
  /**
   * Camera distance (cm) of the face origin. The sim maps to the fusion's perspective-free
   * (orthographic-equivalent) frame, but the photo is a perspective image: at selfie distance the
   * nose is magnified. With the distance, the model is re-projected with the same perspective as the
   * photo before comparing outlines (otherwise perspective alone reads as a 2-3 mm "longer" nose).
   */
  distanceCm?: number;
  /**
   * This image's own MediaPipe landmarks (normalised, >= 468*3). When given, the view's 2D placement
   * is first re-aligned onto them with a 2D similarity using only points away from the profile
   * (eyes, brows, forehead, cheekbones, face sides), so a few px of pose error is not read as shape.
   */
  landmarks?: ArrayLike<number>;
  /** Principal point in image px (default: the image centre). Needed for crops of a larger frame. */
  principal?: [number, number];
}

/** Anchor points for the per-view 2D re-alignment: rigid, and NOT the nose / lips / chin being measured. */
export const ALIGN_ANCHORS = [33, 133, 263, 362, 70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 10, 151, 109, 338, 67, 297, 234, 454, 127, 356, 123, 352, 116, 345, 93, 323];

/** Least-squares 2D similarity (a, b, tx, ty): x' = a x - b y + tx, y' = b x + a y + ty. */
function fitSim2D(src: [number, number][], dst: [number, number][]): [number, number, number, number] | null {
  const n = src.length;
  if (n < 3) return null;
  let sx = 0, sy = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) { sx += src[i][0]; sy += src[i][1]; dx += dst[i][0]; dy += dst[i][1]; }
  sx /= n; sy /= n; dx /= n; dy /= n;
  let num1 = 0, num2 = 0, den = 0;
  for (let i = 0; i < n; i++) {
    const ax = src[i][0] - sx, ay = src[i][1] - sy, bx = dst[i][0] - dx, by = dst[i][1] - dy;
    num1 += ax * bx + ay * by; num2 += ax * by - ay * bx; den += ax * ax + ay * ay;
  }
  if (den < 1e-9) return null;
  const a = num1 / den, b = num2 / den;
  return [a, b, dx - (a * sx - b * sy), dy - (b * sx + a * sy)];
}

export interface SilhouetteResult {
  positions: Float32Array;
  /** Applied depth correction per profile vertex (cm), keyed by vertex index. */
  corrections: Map<number, number>;
  viewsUsed: number;
  /** Largest applied correction, mm. */
  maxCorrectionMm: number;
}

/** Midline profile, top to bottom: glabella -> nasion -> dorsum -> tip -> columella -> lips -> chin. */
export const PROFILE_CHAIN = [9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 11, 12, 13, 14, 15, 16, 17, 18, 200, 199, 175, 152];

const NOSE_TOP = 168, SUBNASALE = 2, LIP_BOTTOM = 17;

export interface SilhouetteOptions {
  /** Max |correction| (cm). Default 0.6. */
  capCm?: number;
  /** Ignore views less turned than this. Default 25 deg. */
  minYawDeg?: number;
  /**
   * The camera distance behind each view's perspective correction is an ESTIMATE (iris size under an assumed 63 deg
   * field of view; front cameras run from ~55 to ~75 deg, i.e. the distance is off by about -15% / +25%). Unless
   * false, the fit is repeated with the distances scaled by 0.8 / 1 / 1.25; a correction is kept only where all three
   * agree on its direction, and its size is the smallest of the three. Measured on a 3 mm nose difference: assuming the
   * distance 20% too small reads 0.7 mm, exact reads 3.0 mm, 25% too large reads 5.0 mm, so a profile silhouette
   * can only ever be good to about +-2 mm; this keeps the damage bounded.
   */
  perspectiveSensitivity?: boolean;
}

/** The camera-distance scalings the estimate is repeated at. */
export const PERSPECTIVE_SCALES = [0.8, 1, 1.25] as const;

type FitOptions = SilhouetteOptions & { triangles?: ArrayLike<number>; debug?: { yaw: number; v: number; why: string; dzMm?: number }[] };

/** One estimate of the depth correction along the profile chain (before spreading it over the face), for the views as given. */
function estimateCorrections(positions: Float32Array, views: SilhouetteView[], opts: FitOptions): { smooth: Map<number, number>; viewsUsed: number } {
  const tris = opts.triangles ?? CANONICAL_TRIANGLES;
  const cap = opts.capCm ?? 0.6;
  const minYaw = opts.minYawDeg ?? 25;
  const n = positions.length / 3;
  const est = new Map<number, { sum: number; w: number; side: Record<string, { sum: number; w: number }>; profile: boolean }>();
  let viewsUsed = 0;
  const yNoseTop = positions[NOSE_TOP * 3 + 1], ySub = positions[SUBNASALE * 3 + 1], yLip = positions[LIP_BOTTOM * 3 + 1];

  for (const v of views) {
    if (Math.abs(v.yawDeg) < minYaw) continue;
    const { s, R, t } = v.sim;
    const D = v.distanceCm && v.distanceCm > 8 ? v.distanceCm : null;
    const [cx, cy] = v.principal ?? [v.width / 2, v.height / 2];
    const projP = (x: number, y: number, z: number): [number, number] => {
      let px = s * (R[0] * x + R[1] * y + R[2] * z) + t[0], py = -(s * (R[3] * x + R[4] * y + R[5] * z) + t[1]);
      if (D) {
        // Inverse of the fusion's lift: raw = c + (ortho - c) / rho, rho = 1 - zc / D (zc toward camera).
        const rho = Math.min(1.6, Math.max(0.6, 1 - (R[6] * x + R[7] * y + R[8] * z) / D));
        px = cx + (px - cx) / rho; py = cy + (py - cy) / rho;
      }
      return [px, py];
    };
    // Optional 2D re-alignment onto this image's own landmarks (anchors away from the profile).
    let A: [number, number, number, number] = [1, 0, 0, 0];
    if (v.landmarks && v.landmarks.length >= 468 * 3) {
      const src: [number, number][] = [], dst: [number, number][] = [];
      for (const i of ALIGN_ANCHORS) {
        if (i >= n) continue;
        src.push(projP(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]));
        dst.push([v.landmarks[i * 3] * v.width, v.landmarks[i * 3 + 1] * v.height]);
      }
      const fit = fitSim2D(src, dst);
      // Only small corrections are plausible (a wrong detection must not drag the view around).
      if (fit && Math.abs(Math.hypot(fit[0], fit[1]) - 1) < 0.08 && Math.abs(Math.atan2(fit[1], fit[0])) < 0.08) A = fit;
    }
    const projA = (x: number, y: number, z: number): [number, number] => {
      const [px, py] = projP(x, y, z);
      return [A[0] * px - A[1] * py + A[2], A[1] * px + A[0] * py + A[3]];
    };
    const proj = (i: number) => projA(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
    // Forward (model +z) direction in the image at the nose tip, and px per cm of depth along it.
    const tipI = 1 < n ? 1 : 0;
    const [ax, ay] = proj(tipI);
    const [bx, by] = projA(positions[tipI * 3], positions[tipI * 3 + 1], positions[tipI * 3 + 2] + 0.1);
    const fx = (bx - ax) / 0.1, fy = (by - ay) / 0.1;
    const fl = Math.hypot(fx, fy);
    if (fl < 1e-6) continue;
    const ux = fx / fl, uy = fy / fl; // unit forward
    const px = -uy, py = ux;          // unit "height" direction across the profile
    const sideOn = Math.min(1, Math.abs(Math.sin((v.yawDeg * Math.PI) / 180)) / Math.sin((60 * Math.PI) / 180));

    // Projected mesh in (forward, height) coordinates, for the outline test.
    const fw = new Float64Array(n), ht = new Float64Array(n);
    for (let i = 0; i < n; i++) { const [a, b] = proj(i); fw[i] = a * ux + b * uy; ht[i] = a * px + b * py; }
    const sample = maskSampler(v);
    let any = false;
    for (const vi of PROFILE_CHAIN) {
      if (vi >= n) continue;
      // Is this vertex the mesh's own outline at its height? Exact: the furthest-forward point of every
      // triangle crossing the line "height = ht[vi]" (far-side brow / cheek can stick out further).
      // The model's own outline at this height: where its furthest-forward point is, and how far to
      // the side of the midline that point lies. Near the midline (nose / lips / chin front), moving
      // this profile region in depth moves the outline with it; far to the side (a far cheek), it doesn't.
      const ol = outlineAt(tris, fw, ht, ht[vi], positions);
      const dbg = (why: string, dzMm?: number) => opts.debug?.push({ yaw: Math.round(v.yawDeg), v: vi, why, dzMm });
      const y = positions[vi * 3 + 1];
      const xMax = y > yNoseTop ? 1.2 : y > ySub ? 0.9 : y > yLip ? 1.4 : 2.0;
      if (Math.abs(ol.x) > xMax) { dbg(`outline is off-midline (x=${ol.x.toFixed(2)} cm)`); continue; }
      const lead = ol.fw - fw[vi]; // px the outline point is ahead of the midline vertex
      const [qx, qy] = proj(vi);
      const d = findCrossing(sample, qx + lead * ux, qy + lead * uy, ux, uy, (cap + 0.25) * fl);
      if (d === null) { dbg('no clear edge'); continue; }
      const dz = d.offsetPx / fl;
      if (Math.abs(dz) > cap + 0.2) { dbg('too far', dz * 10); continue; }
      const w = sideOn * sideOn * d.contrast * (1 - 0.5 * Math.abs(ol.x) / xMax);
      if (w < 0.05) { dbg(`weak (c=${d.contrast.toFixed(2)})`, dz * 10); continue; }
      dbg(`ok w=${w.toFixed(2)}`, +(dz * 10).toFixed(2));
      const e = est.get(vi) ?? { sum: 0, w: 0, side: {}, profile: false };
      e.sum += w * dz; e.w += w;
      const sk = v.yawDeg > 0 ? 'L' : 'R';
      e.side[sk] ??= { sum: 0, w: 0 };
      e.side[sk].sum += w * dz; e.side[sk].w += w;
      if (Math.abs(v.yawDeg) >= 60 && d.contrast > 0.6) e.profile = true;
      est.set(vi, e);
      any = true;
    }
    if (any) viewsUsed++;
  }

  // Per-vertex estimate. Trust needs agreement: either both sides of the face saw it and agree within
  // 1.5 mm, or a near-true profile (>= 60 deg) saw a clean edge. Anything else is not applied: on real
  // scans a few px of pose error swing single-view readings by several mm.
  const raw = new Map<number, number>();
  for (const [vi, e] of est) {
    const val = e.sum / e.w;
    const L = e.side.L, Rr = e.side.R;
    const agreed = !!L && !!Rr && Math.abs(L.sum / L.w - Rr.sum / Rr.w) <= 0.15;
    if (!agreed && !e.profile) continue;
    const conf = Math.min(1, e.w / 0.6);
    raw.set(vi, Math.max(-cap, Math.min(cap, val * conf)));
  }

  // A real profile difference spans neighbouring points: drop isolated readings (no chain neighbour
  // within 2 steps agreeing in sign), which on real scans are noise.
  const chain = PROFILE_CHAIN.filter((i) => i < n);
  for (const [vi, val] of [...raw]) {
    const j = chain.indexOf(vi);
    const ok = [-2, -1, 1, 2].some((o) => { const k = chain[j + o]; return k !== undefined && raw.has(k) && Math.sign(raw.get(k)!) === Math.sign(val); });
    if (!ok) raw.delete(vi);
  }
  // Smooth along the chain (gaps are filled by neighbours only when both sides have data).
  const smooth = new Map<number, number>();
  chain.forEach((vi, j) => {
    let sum = 0, w = 0;
    for (let o = -2; o <= 2; o++) {
      const k = chain[j + o];
      if (k === undefined || !raw.has(k)) continue;
      const g = Math.exp(-(o * o) / 2);
      sum += g * raw.get(k)!; w += g;
    }
    if (raw.has(vi) && w > 0) smooth.set(vi, sum / w);
  });
  return { smooth, viewsUsed };
}

export function refineWithSilhouettes(positions: Float32Array, views: SilhouetteView[], opts: FitOptions = {}): SilhouetteResult {
  const n = positions.length / 3;
  const chain = PROFILE_CHAIN.filter((i) => i < n);
  const yNoseTop = positions[NOSE_TOP * 3 + 1], ySub = positions[SUBNASALE * 3 + 1], yLip = positions[LIP_BOTTOM * 3 + 1];

  // Repeat the estimate with the camera distance scaled, and keep only what does not depend on it.
  const sensitive = opts.perspectiveSensitivity !== false && views.some((v) => v.distanceCm && v.distanceCm > 8);
  const scales = sensitive ? PERSPECTIVE_SCALES : ([1] as const);
  const runs = scales.map((k) => estimateCorrections(
    positions, k === 1 ? views : views.map((v) => (v.distanceCm ? { ...v, distanceCm: v.distanceCm * k } : v)), k === 1 ? opts : { ...opts, debug: undefined }));
  const main = runs[scales.indexOf(1)];
  const viewsUsed = main.viewsUsed;
  let smooth = main.smooth;
  if (sensitive) {
    smooth = new Map();
    for (const [vi, v1] of main.smooth) {
      const vals = runs.map((r) => r.smooth.get(vi));
      if (vals.some((x) => x === undefined)) continue;
      const nums = vals as number[];
      if (!nums.every((x) => Math.sign(x) === Math.sign(v1))) continue; // the direction itself depends on the distance: no
      // The size does too (about 1 mm per 10% of distance error), so apply only what the most favourable plausible
      // distance justifies: under-correcting is safe, overshooting is not.
      smooth.set(vi, nums.reduce((best, x) => (Math.abs(x) < Math.abs(best) ? x : best), nums[0]));
    }
  }

  // Spread sideways: each vertex takes the chain's correction at its height, with a falloff in |x|.
  const out = new Float32Array(positions);
  if (smooth.size) {
    const pts = chain.filter((vi) => smooth.has(vi)).map((vi) => ({ y: positions[vi * 3 + 1], dz: smooth.get(vi)! }));
    pts.sort((a, b) => b.y - a.y);
    const sigmaAt = (y: number) => (y > yNoseTop ? 1.0 : y > ySub ? 0.55 : y > yLip ? 1.0 : 1.5);
    const top = pts[0].y + 0.6, bottom = pts[pts.length - 1].y - 0.6; // taper beyond the evidence
    for (let k = 0; k < n; k++) {
      const y = positions[k * 3 + 1];
      if (y > top || y < bottom) continue;
      const dz = interp(pts, y);
      if (dz === 0) continue;
      const x = positions[k * 3], sg = sigmaAt(y);
      // Only the front of the face (behind the profile plane the surface belongs to cheeks / jaw sides).
      const fall = Math.exp(-(x * x) / (2 * sg * sg));
      // Taper at the ends of the evidence so the edit never makes a step.
      const endFade = Math.min(1, (top - y) / 0.6, (y - bottom) / 0.6);
      out[k * 3 + 2] += dz * fall * Math.max(0, endFade);
    }
  }
  let maxC = 0;
  for (const v of smooth.values()) maxC = Math.max(maxC, Math.abs(v));
  return { positions: out, corrections: smooth, viewsUsed, maxCorrectionMm: maxC * 10 };
}

/** Furthest-forward point of the projected mesh on the line height = h (max over triangle cuts). */
function outlineAt(tris: ArrayLike<number>, fw: Float64Array, ht: Float64Array, h: number, xs: ArrayLike<number>): { fw: number; x: number } {
  let best = -Infinity, bx = 0;
  for (let t = 0; t + 2 < tris.length; t += 3) {
    const a = tris[t], b = tris[t + 1], c = tris[t + 2];
    if (a >= fw.length || b >= fw.length || c >= fw.length) continue;
    const ids = [a, b, c];
    for (let e = 0; e < 3; e++) {
      const i = ids[e], j = ids[(e + 1) % 3];
      const hi = ht[i], hj = ht[j];
      if ((hi - h) * (hj - h) > 0) continue;
      const u = hi === hj ? (fw[i] >= fw[j] ? 0 : 1) : (h - hi) / (hj - hi);
      const f = fw[i] + u * (fw[j] - fw[i]);
      if (f > best) { best = f; bx = xs[i * 3] + u * (xs[j * 3] - xs[i * 3]); }
    }
  }
  return { fw: best, x: bx };
}

function interp(pts: { y: number; dz: number }[], y: number): number {
  if (y >= pts[0].y) return pts[0].dz;
  for (let i = 1; i < pts.length; i++) {
    if (y >= pts[i].y) {
      const a = pts[i - 1], b = pts[i];
      const t = (a.y - y) / Math.max(1e-6, a.y - b.y);
      // Don't interpolate across big gaps in the evidence (> 1.5 cm): fade to 0 in the middle.
      const gap = a.y - b.y;
      const v = a.dz + (b.dz - a.dz) * t;
      return gap > 1.5 ? v * Math.max(0, 1 - Math.min(t, 1 - t) * 2) : v;
    }
  }
  return pts[pts.length - 1].dz;
}

/** Bilinear sampler of the person mask in IMAGE pixel coordinates (0..1). */
export function maskSampler(v: Pick<SilhouetteView, 'mask' | 'maskWidth' | 'maskHeight' | 'width' | 'height'>): (x: number, y: number) => number {
  const { mask, maskWidth: mw, maskHeight: mh } = v;
  const sx = mw / v.width, sy = mh / v.height;
  let scale = 1;
  for (let i = 0; i < mask.length; i += 97) if (mask[i] > 1.001) { scale = 1 / 255; break; }
  return (x, y) => {
    const fx = x * sx - 0.5, fy = y * sy - 0.5;
    const x0 = Math.floor(fx), y0 = Math.floor(fy);
    const tx = fx - x0, ty = fy - y0;
    const at = (xx: number, yy: number) => {
      const cx = Math.min(mw - 1, Math.max(0, xx)), cy = Math.min(mh - 1, Math.max(0, yy));
      return mask[cy * mw + cx] * scale;
    };
    return (at(x0, y0) * (1 - tx) + at(x0 + 1, y0) * tx) * (1 - ty) + (at(x0, y0 + 1) * (1 - tx) + at(x0 + 1, y0 + 1) * tx) * ty;
  };
}

/**
 * Signed distance (px, along the forward direction u) from (qx, qy) to the person -> background
 * 0.5 crossing nearest to it within `range`. Requires a clear edge (person behind, background in
 * front); returns null otherwise. `contrast` 0..1 says how clean the edge is.
 */
export function findCrossing(
  sample: (x: number, y: number) => number, qx: number, qy: number, ux: number, uy: number, range: number,
): { offsetPx: number; contrast: number } | null {
  const step = 0.5;
  let best: number | null = null;
  let prev = sample(qx - range * ux, qy - range * uy);
  for (let d = -range + step; d <= range + 1e-9; d += step) {
    const cur = sample(qx + d * ux, qy + d * uy);
    if (prev >= 0.5 && cur < 0.5) {
      const c = d - step + (step * (prev - 0.5)) / Math.max(1e-6, prev - cur);
      if (best === null || Math.abs(c) < Math.abs(best)) best = c;
    }
    prev = cur;
  }
  if (best === null) return null;
  const probe = Math.max(2, range * 0.15);
  const inside = sample(qx + (best - probe) * ux, qy + (best - probe) * uy);
  const outside = sample(qx + (best + probe) * ux, qy + (best + probe) * uy);
  const contrast = Math.max(0, Math.min(1, (inside - outside - 0.3) / 0.5));
  if (contrast <= 0) return null;
  return { offsetPx: best, contrast };
}
