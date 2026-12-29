/**
 * Reconstruction orchestrator: ScanResult -> textured, metric FaceModel.
 *
 *   1. 'Aligning views' / 'Building 3D shape': robust multi-view shape fusion over every usable view
 *      (fusion.ts). Cheap (~15 ms per view), so all views contribute to the geometry.
 *   2. 'Painting skin texture': multi-view UV texture bake (bake.ts) over a pose-diverse, sharp subset of
 *      the views (baking costs ~150-250 ms per view at 1024^2), with the frontal view as exposure reference.
 *   3. 'Finishing': assemble the FaceModel and stats.
 * Yields to the event loop between stages so the UI can animate progress.
 */
import type { CapturedView, FaceModel, HairView, ProfileView, ProgressFn, ScanResult } from '../core/types';
import { blurChannel, createImage, type RGBAImage } from '../core/image';
import { MESH_VERTEX_COUNT, TEXTURE_SIZE } from '../core/types';
import { CANONICAL_TRIANGLES, CANONICAL_UVS } from '../data/canonicalFace';
import { bakeTexture, type BakeView } from './bake';
import { delightTexture } from './delight';
import { distanceFromIris, fuseShape, type FusionOptions, type ViewObservation } from './fusion';
import { clamp } from './math';
import { THIN_PRIOR_DEPTH, thaiProfilePrior } from './populationPrior';
import { getTexelRaster } from './raster';
import { setAssumedVfovDeg } from '../cameraModel';
import { estimateFov } from './focal';
import { maybeApplyCgfNetV10, type EngineMode } from './cgfProduction';

export interface ReconstructOptions {
  /** Texture side in texels (default TEXTURE_SIZE). */
  textureSize?: number;
  /** Maximum number of views used for texture baking (geometry always uses all usable views). */
  maxBakeViews?: number;
  /** Unsharp-mask the baked texture (default true). */
  sharpen?: boolean;
  fusion?: FusionOptions;
  /** Soften baked-in room lighting (default true). Tests that compare against a known texture turn it off. */
  delight?: boolean;
  /** Measure the camera's field of view from the scan (default true); false keeps MediaPipe's 63 degrees (for comparisons). */
  measureFov?: boolean;
  /** Research-only: apply the frozen RealDenseFace graph residual to the fused mesh. Default false. */
  counterfactualGraphRefiner?: boolean;
  /** Engine preference passed from main thread so Web Workers honor `?engine=baseline` / localStorage. */
  engine?: EngineMode;
  /** Opt-in iris perspective research comparison for five uploaded photos. */
  irisPerspectiveTrial?: boolean;
}

const yieldToEventLoop = (): Promise<void> => new Promise((r) => setTimeout(r, 0));

/** A view is usable when it has a full landmark set with finite values and a non-empty image. */
export function isUsableView(v: CapturedView): boolean {
  if (!v.image || v.image.width <= 0 || v.image.height <= 0) return false;
  if (!v.landmarks || v.landmarks.length < MESH_VERTEX_COUNT * 3) return false;
  for (let j = 0; j < MESH_VERTEX_COUNT * 3; j += 17) if (!Number.isFinite(v.landmarks[j])) return false;
  return true;
}

/**
 * Camera distance (cm) of the canonical origin from MediaPipe's facial transformation matrix
 * (column-major, canonical cm -> OpenGL camera looking down -Z): -t_z. Null for the identity
 * placeholder or anything implausible, in which case fusion falls back to the iris size.
 */
export function distanceFromTransform(t: ArrayLike<number> | undefined): number | null {
  if (!t || t.length < 16) return null;
  for (let i = 0; i < 16; i++) if (!Number.isFinite(t[i])) return null;
  let offIdentity = 0;
  for (let i = 0; i < 16; i++) offIdentity += Math.abs(t[i] - (i % 5 === 0 ? 1 : 0));
  if (offIdentity < 1e-6) return null;
  const D = -t[14];
  return D > 8 && D < 2000 ? D : null;
}

/**
 * Relative quality of each view in (0, 1] from its sharpness (variance of Laplacian). Square root
 * compresses the range: a slightly softer frame still helps, a badly blurred one counts much less.
 */
export function viewQualities(views: CapturedView[]): number[] {
  const s = views.map((v) => (Number.isFinite(v.sharpness) && v.sharpness > 0 ? v.sharpness : 0));
  const max = Math.max(0, ...s);
  if (max <= 0) return views.map(() => 1);
  return s.map((x) => clamp(Math.sqrt(x / max), 0.15, 1));
}

/**
 * Greedy farthest-point selection in (yaw, pitch) space, starting with the reference view, scoring each
 * candidate by angular distance to the already chosen set times its quality. Keeps the texture sharp
 * (no blurry duplicates) while covering the whole arc. Returns indices into `poses`, reference first.
 */
export function selectBakeViews(
  poses: { yawDeg: number; pitchDeg: number }[], qualities: number[], referenceIndex: number, maxViews: number,
): number[] {
  const n = poses.length;
  if (n <= maxViews) return [referenceIndex, ...poses.map((_, i) => i).filter((i) => i !== referenceIndex)];
  const chosen = [referenceIndex];
  const dist = (a: number, b: number): number =>
    Math.hypot(poses[a].yawDeg - poses[b].yawDeg, 1.3 * (poses[a].pitchDeg - poses[b].pitchDeg));
  while (chosen.length < maxViews) {
    let best = -1, bestScore = -Infinity;
    for (let i = 0; i < n; i++) {
      if (chosen.includes(i)) continue;
      let d = Infinity;
      for (const c of chosen) d = Math.min(d, dist(i, c));
      // Views closer than ~4 degrees to a chosen one add almost nothing new.
      const score = Math.min(d, 30) * (0.35 + 0.65 * qualities[i]) - (d < 4 ? 100 : 0);
      if (score > bestScore) { bestScore = score; best = i; }
    }
    if (best < 0) break;
    chosen.push(best);
  }
  return chosen;
}

/** Up to `max` frames spread over yaw (reference first), downscaled for hair segmentation. */
function pickHairViews(views: ScanResult['views'], alignments: { sim: { s: number; R: ArrayLike<number>; t: ArrayLike<number> }; yawDeg: number }[], ref: number, max = 6, dist?: (number | null)[]): HairView[] {
  const chosen = [ref];
  const order = alignments.map((a, k) => ({ k, y: a.yawDeg })).filter((o) => o.k !== ref);
  // Greedy farthest-yaw selection (covers left and right profiles first, then in between).
  while (chosen.length < max && order.length) {
    let best = -1, bestD = -1;
    for (let q = 0; q < order.length; q++) {
      const d = Math.min(...chosen.map((c) => Math.abs(alignments[c].yawDeg - order[q].y)));
      if (d > bestD) { bestD = d; best = q; }
    }
    if (bestD < 8) break; // nothing meaningfully different left
    chosen.push(order[best].k);
    order.splice(best, 1);
  }
  return chosen.map((k) => {
    const img = views[k].image;
    const f = Math.min(1, 720 / Math.max(img.width, img.height)); // enough detail to texture the hair
    const sim = alignments[k].sim;
    return {
      image: f < 1 ? downscale(img, f) : img,
      sim: { s: sim.s * f, R: Array.from(sim.R), t: Array.from(sim.t).map((v) => v * f) },
      yawDeg: alignments[k].yawDeg,
      distanceCm: dist?.[k] ?? undefined,
    };
  });
}

/**
 * Full-resolution face crops of the most turned frames (up to 2 per side, |yaw| >= 35 deg) for the
 * profile silhouette fit: the face fills the crop at native camera resolution (vs ~190 px tall in the
 * 720 px hair views), so the outline is located to a fraction of a millimetre.
 */
export function pickProfileViews(
  views: ScanResult['views'], alignments: { sim: { s: number; R: ArrayLike<number>; t: ArrayLike<number> }; yawDeg: number }[],
  dist: (number | null)[] | undefined, maxSide = 900,
): ProfileView[] {
  const out: ProfileView[] = [];
  for (const sign of [1, -1]) {
    const cand = alignments.map((a, k) => ({ k, y: a.yawDeg * sign })).filter((c) => c.y >= 35).sort((a, b) => b.y - a.y).slice(0, 2);
    for (const { k } of cand) {
      const v = views[k], img = v.image, W = img.width, H = img.height;
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (let i = 0; i < 468; i++) {
        const x = v.landmarks[i * 3] * W, y = v.landmarks[i * 3 + 1] * H;
        x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
      }
      const mx = (x1 - x0) * 0.35, my = (y1 - y0) * 0.25;
      const cx0 = Math.max(0, Math.floor(x0 - mx)), cy0 = Math.max(0, Math.floor(y0 - my));
      const cx1 = Math.min(W, Math.ceil(x1 + mx)), cy1 = Math.min(H, Math.ceil(y1 + my));
      const cw = cx1 - cx0, ch = cy1 - cy0;
      if (cw < 32 || ch < 32) continue;
      const crop = createImage(cw, ch);
      for (let y = 0; y < ch; y++) crop.data.set(img.data.subarray(((cy0 + y) * W + cx0) * 4, ((cy0 + y) * W + cx1) * 4), y * cw * 4);
      const f = Math.min(1, maxSide / Math.max(cw, ch));
      const image = f < 1 ? downscale(crop, f) : crop;
      const fx = image.width / cw, fy = image.height / ch;
      const sim = alignments[k].sim;
      const lm = new Float32Array(v.landmarks.length);
      for (let i = 0; i < lm.length / 3; i++) {
        lm[i * 3] = (v.landmarks[i * 3] * W - cx0) / cw;
        lm[i * 3 + 1] = (v.landmarks[i * 3 + 1] * H - cy0) / ch;
        lm[i * 3 + 2] = v.landmarks[i * 3 + 2];
      }
      out.push({
        image,
        // px_crop = (px - cx0) * fx ; py_crop = (py - cy0) * fy with py = -(s R1.p + t1).
        sim: { s: sim.s * fx, R: Array.from(sim.R), t: [(sim.t[0] - cx0) * fx, (sim.t[1] + cy0) * fy, sim.t[2] * fx] },
        yawDeg: alignments[k].yawDeg,
        landmarks: lm,
        principal: [(W / 2 - cx0) * fx, (H / 2 - cy0) * fy],
        distanceCm: dist?.[k] ?? undefined,
      });
    }
  }
  return out;
}

/** Luminance unsharp mask: L' = L + amount * (L - blur(L)), applied as an RGB gain where coverage > 0. */
function sharpenTexture(img: RGBAImage, coverage: Uint8Array, amount: number, sigma: number): RGBAImage {
  const n = img.width * img.height;
  const L = new Float32Array(n);
  for (let i = 0; i < n; i++) L[i] = 0.3 * img.data[i * 4] + 0.59 * img.data[i * 4 + 1] + 0.11 * img.data[i * 4 + 2];
  const B = blurChannel(L, img.width, img.height, sigma);
  const out = createImage(img.width, img.height);
  out.data.set(img.data);
  for (let i = 0; i < n; i++) {
    const cov = coverage[i];
    if (!cov) continue;
    const a = amount * Math.min(1, cov / 60);
    const target = L[i] + a * (L[i] - B[i]);
    const g = L[i] > 1 ? Math.max(0.6, Math.min(1.6, target / L[i])) : 1;
    for (let c = 0; c < 3; c++) out.data[i * 4 + c] = img.data[i * 4 + c] * g;
  }
  return out;
}

/** Box-filter downscale by factor f (< 1). */
function downscale(img: RGBAImage, f: number): RGBAImage {
  const w = Math.max(1, Math.round(img.width * f)), h = Math.max(1, Math.round(img.height * f));
  const out = createImage(w, h);
  const sx = img.width / w, sy = img.height / h;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const x0 = Math.floor(x * sx), x1 = Math.max(x0 + 1, Math.floor((x + 1) * sx));
    const y0 = Math.floor(y * sy), y1 = Math.max(y0 + 1, Math.floor((y + 1) * sy));
    let r = 0, g = 0, b = 0, n = 0;
    for (let yy = y0; yy < y1; yy++) for (let xx = x0; xx < x1; xx++) {
      const k = (yy * img.width + xx) * 4;
      r += img.data[k]; g += img.data[k + 1]; b += img.data[k + 2]; n++;
    }
    const o = (y * w + x) * 4;
    out.data[o] = r / n; out.data[o + 1] = g / n; out.data[o + 2] = b / n; out.data[o + 3] = 255;
  }
  return out;
}

export async function reconstruct(scan: ScanResult, onProgress?: ProgressFn, opts: ReconstructOptions = {}): Promise<FaceModel> {
  const size = opts.textureSize ?? TEXTURE_SIZE;
  const maxBakeViews = Math.max(1, opts.maxBakeViews ?? 10);
  const report = (stage: string, f: number): void => onProgress?.(stage, clamp(f, 0, 1));

  if (!scan.views.length) throw new Error('reconstruct: the scan contains no views');
  const frontalIdx = clamp(Math.round(scan.frontalIndex), 0, scan.views.length - 1);
  const frontalView = scan.views[frontalIdx];

  // Usable views, with the frontal one guaranteed to be included when usable.
  const usable = scan.views.map((v, i) => ({ v, i })).filter(({ v }) => isUsableView(v));
  if (!usable.length) throw new Error('reconstruct: no view has a complete set of face landmarks');
  const views = usable.map((u) => u.v);
  // Shape-only extra views (thumbnails) count for the geometry only; texture, hair and profile use the full frames.
  const full = views.map((v, k) => (v.geometryOnly ? -1 : k)).filter((k) => k >= 0);
  if (!full.length) throw new Error('reconstruct: no full-size view');
  let ref = usable.findIndex((u) => u.i === frontalIdx);
  if (ref < 0 || views[ref].geometryOnly) {
    // Frontal view unusable: fall back to the most frontal usable one.
    ref = full[0];
    for (const k of full) {
      if (Math.hypot(views[k].yawDeg, views[k].pitchDeg) < Math.hypot(views[ref].yawDeg, views[ref].pitchDeg)) ref = k;
    }
  }
  const quality = viewQualities(views);

  // ---- Geometry --------------------------------------------------------------------------------
  report('Aligning views', 0);
  await yieldToEventLoop();
  // Warm the cached UV raster now (one-time cost) so the bake stage reports smooth progress.
  getTexelRaster(CANONICAL_UVS, CANONICAL_TRIANGLES, size);
  report('Aligning views', 0.06);
  await yieldToEventLoop();

  const observations: ViewObservation[] = views.map((v, k) => ({
    landmarks: v.landmarks, width: v.frameWidth ?? v.image.width, height: v.frameHeight ?? v.image.height,
    // The reference view is usually the best-lit, most frontal frame: let it count a little more.
    weight: quality[k] * (k === ref ? 1.5 : 1),
    distanceCm: distanceFromTransform(v.transform) ?? undefined,
  }));
  // The camera's field of view, measured from the scan itself (focal.ts): used only when the residual curve has a clear minimum, otherwise the
  // 63 degree assumption stays. A trusted value sets the camera model, which the iris-based distances (every view without a usable matrix) and
  // the live mirror use; distances read from MediaPipe's matrix are left as they are.
  setAssumedVfovDeg(undefined);
  let cameraVfovDeg: number | undefined;
  if (scan.source !== 'photo' && opts.measureFov !== false) {
    try {
      const est = estimateFov(views.map((v) => ({ landmarks: v.landmarks, width: v.frameWidth ?? v.image.width, height: v.frameHeight ?? v.image.height, yawDeg: v.yawDeg })), opts.fusion);
      if (est?.trusted) {
        cameraVfovDeg = Math.round(est.vfovDeg * 10) / 10;
        setAssumedVfovDeg(cameraVfovDeg);
      }
    } catch { /* the estimate is optional: keep the 63 degree assumption */ }
  }
  report('Building 3D shape', 0.1);
  await yieldToEventLoop();
  // Uploaded photos come from unknown cameras (lens, crop): treat them as orthographic.
  // Without turned views nothing measures how far the nose and lower lip stand out (the tracker's depth is nearly the same for every face), so the
  // fusion's prior decides: use a typical Thai profile instead of the generic face (populationPrior.ts). With a wide head turn the generic prior stays.
  const yawSpan = Math.max(...views.map((v) => v.yawDeg)) - Math.min(...views.map((v) => v.yawDeg));
  const thinProfile = views.length < 3 || yawSpan < 20;
  const fusionOptions = { perspective: scan.source !== 'photo', ...(thinProfile ? { priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH } : {}), ...opts.fusion };
  const fused = fuseShape(observations, fusionOptions);
  // Keep this opt-in: the checkpoint is a research transfer model and has not
  // replaced the validated default correction path. Baking uses the same
  // positions that are returned so geometry and texture remain consistent.
  const cgfRes = opts.counterfactualGraphRefiner
    ? await (async () => {
        const [{ applyCounterfactualGraphRefinerToMesh }, { counterfactualGraphRefinerModel }] = await Promise.all([
          import('../research/counterfactualGraphRefiner'),
          import('../research/counterfactualGraphRefinerModel'),
        ]);
        return { positions: applyCounterfactualGraphRefinerToMesh(fused.positions, counterfactualGraphRefinerModel), statsPatch: { engine: 'baseline' as const } };
      })()
    : await maybeApplyCgfNetV10(observations, fused, ref, scan.source !== 'photo', undefined, views.map((v) => v.image), opts.engine);
  let shapePositions = cgfRes.positions;
  let irisTrialApplied = false;
  if (opts.irisPerspectiveTrial && scan.source === 'photo') {
    const { irisPerspectiveTrial } = await import('../research/irisPerspectiveTrial');
    const trial = irisPerspectiveTrial(observations, fused.positions, fusionOptions);
    if (trial) { shapePositions = trial; irisTrialApplied = true; }
  }
  report('Building 3D shape', 0.25);
  await yieldToEventLoop();

  // ---- Texture ---------------------------------------------------------------------------------
  const fullRef = full.indexOf(ref);
  const selected = selectBakeViews(full.map((k) => fused.alignments[k]), full.map((k) => quality[k]), fullRef, maxBakeViews).map((j) => full[j]);
  const bakeViews: BakeView[] = selected.map((k) => ({
    image: views[k].image,
    landmarks: views[k].landmarks,
    sim: fused.alignments[k].sim,
    vertexWeights: fused.alignments[k].vertexWeights,
    quality: quality[k],
  }));
  report('Painting skin texture', 0.25);
  const baked = await bakeTexture(shapePositions, CANONICAL_UVS, CANONICAL_TRIANGLES, bakeViews, {
    size,
    referenceIndex: 0, // selectBakeViews puts the reference first
    onProgress: (f) => report('Painting skin texture', 0.25 + 0.7 * f),
  });

  // ---- Assemble --------------------------------------------------------------------------------
  report('Finishing', 0.96);
  await yieldToEventLoop();
  // Soften the room lighting baked into the skin so the 3D face relights believably.
  const delit = opts.delight === false ? baked.texture : delightTexture(baked.texture, CANONICAL_UVS, baked.coverage).texture;
  // Restore crispness lost to resampling / blending (luminance unsharp mask, observed texels only).
  const texture = opts.sharpen === false ? delit : sharpenTexture(delit, baked.coverage, 0.55, 1.1);
  let yawMin = Infinity, yawMax = -Infinity;
  for (const k of selected) {
    const y = fused.alignments[k].yawDeg;
    yawMin = Math.min(yawMin, y); yawMax = Math.max(yawMax, y);
  }
  const model: FaceModel = {
    positions: Float32Array.from(shapePositions),
    uvs: Float32Array.from(CANONICAL_UVS),
    triangles: Uint16Array.from(CANONICAL_TRIANGLES),
    texture,
    coverage: baked.coverage,
    source: scan.source,
    frontal: { image: frontalView.image, landmarks: frontalView.landmarks },
    stats: {
      viewsUsed: baked.viewsUsed,
      yawRangeDeg: [Math.round(yawMin * 10) / 10, Math.round(yawMax * 10) / 10],
      meanResidualCm: fused.meanResidualCm,
      profilePrior: thinProfile ? 'thai' as const : 'generic' as const,
      ...(cameraVfovDeg !== undefined ? { cameraVfovDeg } : {}),
      ...(irisTrialApplied ? { engine: 'iris-trial' as const } : cgfRes.statsPatch),
    },
  };
  // Perspective distance per view (same rule as the fusion) so later steps can re-project like the photo.
  const dists = scan.source === 'photo' ? undefined
    : full.map((k) => distanceFromTransform(views[k].transform) ?? distanceFromIris(views[k].landmarks, views[k].image.width, views[k].image.height));
  const fullViews = full.map((k) => views[k]), fullAlign = full.map((k) => fused.alignments[k]);
  model.hairViews = pickHairViews(fullViews, fullAlign, fullRef, 6, dists);
  if (scan.source !== 'photo') model.profileViews = pickProfileViews(fullViews, fullAlign, dists);
  report('Finishing', 1);
  return model;
}
