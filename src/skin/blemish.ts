/**
 * Blemish (acne / red spot / dark spot) detection in texture space. Pure data.
 *
 * Method
 *  1. Two feature channels: luma Y and redness A = r - (g+b)/2.
 *  2. Masked scale space: normalised convolution G_s(X*m)/G_s(m) at sigmas 1.2 .. 13.6 px (x sqrt 2
 *     steps, scaled with texture size) so eyes / lips / hair outside the skin mask never leak in.
 *  3. Difference-of-Gaussians band-pass per octave step: red_k = A_k - A_{k+1} (> 0 on red blobs),
 *     dark_k = Y_{k+1} - Y_k (> 0 on dark blobs). With a constant sigma ratio, DoG approximates the
 *     scale-normalised Laplacian, so a blob of radius r responds most at sigma ~ r / 1.7.
 *  4. Significance: robust z-scores per level (median / 1.4826 MAD over skin texels), combined as
 *     Z = max(zRed,0) + 0.75 max(zDark,0). Scale selection uses the raw normalised response (fixed
 *     channel divisors) so z-normalisation does not bias towards large scales.
 *  5. Candidates: 3x3x3 space-scale maxima with Z >= threshold that are red (zRed >= redThreshold) or
 *     strongly dark (zDark >= darkThreshold), each also above a small absolute contrast floor. Pure darkness needs much more evidence than redness,
 *     which keeps pores, shadows and stubble from being flagged.
 *  6. Shape test: the weighted second moments of the response around the peak must be roughly
 *     isotropic (eigenvalue ratio >= isotropyMin). Hairs and wrinkles are elongated and fail.
 *  7. Moles / beauty marks: a spot whose centre is much darker than the surrounding skin (true
 *     relative luma drop, fine-scale centre vs. ring median, > moleRelDark = 22%) and that is not
 *     predominantly red is treated as a deliberate feature and NOT flagged (opts.includeMoles = true
 *     flags them). Moles are typically 30-60% darker than skin, whereas post-acne marks, sun spots and
 *     freckles are 5-20% darker: those ARE flagged (kind 'spot'), as users of an aesthetic app
 *     expect "clear blemishes" to fade them. A mole can still be removed with the manual heal brush.
 *  8. Radius from the radial contrast profile, non-max suppression, cap at maxCount by score.
 */
import type { Blemish } from '../core/types';
import type { RGBAImage } from '../core/image';
import { boundsOf, cropPlane, extractPlanes, lumaPlane, maskedBlurMulti, rednessPlane, robustStats } from './filters';

export interface DetectedBlemish extends Blemish {
  kind: 'acne' | 'spot';
  /** Robust z-scores of redness and darkness at the selected scale. */
  red: number;
  dark: number;
  /** Selected DoG scale (px). */
  scale: number;
}

export interface BlemishDetectOptions {
  threshold?: number;
  redThreshold?: number;
  darkThreshold?: number;
  maxCount?: number;
  isotropyMin?: number;
  includeMoles?: boolean;
  /** Relative luma drop (0..1) above which a non-red dark spot is considered a mole. */
  moleRelDark?: number;
  /** Absolute floors on the matched-scale DoG contrast (redness / luma levels): never flag what nobody can see. */
  minRedContrast?: number;
  minDarkContrast?: number;
  /** Texture size / 1024: scales all pixel sigmas and radii. Default derived from the image. */
  textureScale?: number;
}

const DEFAULTS = {
  threshold: 6,
  redThreshold: 5,
  darkThreshold: 9,
  minRedContrast: 2.5,
  minDarkContrast: 2,
  maxCount: 60,
  isotropyMin: 0.33,
  includeMoles: false,
  moleRelDark: 0.22,
};

const BASE_SIGMAS = [1.2, 1.7, 2.4, 3.4, 4.8, 6.8, 9.6, 13.6];
const DARK_WEIGHT = 0.75;

interface Level { y: Float32Array; a: Float32Array }
interface DogLevel {
  k: number;
  rawR: Float32Array;
  rawD: Float32Array;
  q: Float32Array;
  medR: number; sR: number; medD: number; sD: number;
}

/**
 * Detect blemishes on luma / redness planes with a 0..1 skin weight (all `w` x `h`, crop coords).
 * Only texels with weight >= 0.5 can host a detection.
 */
export function detectBlemishesInPlanes(
  Y: Float32Array, A: Float32Array, weight: Float32Array, w: number, h: number,
  options: BlemishDetectOptions = {},
): DetectedBlemish[] {
  const o = { ...DEFAULTS, ...options };
  const ts = options.textureScale ?? 1;
  const sigmas = BASE_SIGMAS.map((s) => s * ts);
  const n = w * h;

  // Robust statistics sample: every 3rd texel of the detection region.
  const sample: number[] = [];
  for (let y = 0; y < h; y += 3) for (let x = (y / 3) % 3; x < w; x += 3) if (weight[y * w + x] >= 0.5) sample.push(y * w + x);
  if (sample.length < 64) return [];
  const sampleVals = new Float32Array(sample.length);

  const level = (sigma: number): Level => {
    const [y, a] = maskedBlurMulti([Y, A], weight, w, h, sigma);
    return { y, a };
  };
  const stats = (arr: Float32Array) => {
    for (let i = 0; i < sample.length; i++) sampleVals[i] = arr[sample[i]];
    return robustStats(sampleVals, sample.length, 1e-2);
  };

  const G0 = level(sigmas[0]);
  let gCur = G0;
  let refR = 1, refD = 1;
  const ring: (DogLevel | null)[] = [null, null];
  const found: DetectedBlemish[] = [];
  const K = sigmas.length - 1;

  for (let j = 0; j < K; j++) {
    const gNext = level(sigmas[j + 1]);
    const rawR = new Float32Array(n), rawD = new Float32Array(n);
    for (let i = 0; i < n; i++) { rawR[i] = gCur.a[i] - gNext.a[i]; rawD[i] = gNext.y[i] - gCur.y[i]; }
    const sr = stats(rawR), sd = stats(rawD);
    if (j === 0) { refR = sr.sigma; refD = sd.sigma; }
    const q = new Float32Array(n);
    const ir = 1 / refR, id = DARK_WEIGHT / refD;
    for (let i = 0; i < n; i++) {
      const r = rawR[i] > 0 ? rawR[i] * ir : 0;
      const d = rawD[i] > 0 ? rawD[i] * id : 0;
      q[i] = r + d;
    }
    const cur: DogLevel = { k: j, rawR, rawD, q, medR: sr.med, sR: sr.sigma, medD: sd.med, sD: sd.sigma };
    // Level j-1 can now be tested against its upper neighbour j (its upper Gaussian is G_j = gCur).
    if (ring[1]) extract(ring[1], ring[0]?.q ?? null, q);
    ring[0] = ring[1];
    ring[1] = cur;
    gCur = gNext;
  }
  if (ring[1]) extract(ring[1], ring[0]?.q ?? null, null);

  function extract(L: DogLevel, qLo: Float32Array | null, qHi: Float32Array | null): void {
    const { q, rawR, rawD } = L;
    const sigma = sigmas[L.k];
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        if (weight[i] < 0.5) continue;
        const zR = (rawR[i] - L.medR) / L.sR;
        const zD = (rawD[i] - L.medD) / L.sD;
        const Z = Math.max(zR, 0) + DARK_WEIGHT * Math.max(zD, 0);
        if (Z < o.threshold) continue;
        const isRed = zR >= o.redThreshold && rawR[i] >= o.minRedContrast;
        const isDark = zD >= o.darkThreshold && rawD[i] >= o.minDarkContrast;
        if (!isRed && !isDark) continue;
        const v = q[i];
        if (!isLocalMax(q, i, v, w, true) || (qLo && !isLocalMax(qLo, i, v, w, false)) || (qHi && !isLocalMax(qHi, i, v, w, false))) continue;
        if (isotropy(q, x, y, sigma, v, w, h) < o.isotropyMin) continue;
        // Sub-pixel peak (parabola through the 3 samples on each axis).
        const dx = parabolaOffset(q[i - 1], v, q[i + 1]);
        const dy = parabolaOffset(q[i - w], v, q[i + w]);
        const px = x + dx, py = y + dy;
        const { radius, relDrop } = measureSpot(x, y, sigma);
        // Mole / beauty-mark guard (see header).
        if (!o.includeMoles && relDrop > o.moleRelDark && zR < 0.5 * zD) continue;
        found.push({ x: px, y: py, radius, score: Z, kind: isRed ? 'acne' : 'spot', red: zR, dark: zD, scale: sigma });
      }
    }
  }

  /** Visible radius and true relative luma drop (centre vs. surrounding ring) of a candidate. */
  function measureSpot(x: number, y: number, sigma: number): { radius: number; relDrop: number } {
    const i0 = y * w + x;
    // Surrounding skin level: median of the fine-scale maps on a ring well outside the spot
    // (a blurred value at the centre would still contain the spot and shrink the estimate).
    const ringR = 3.5 * sigma + 3;
    const ra: number[] = [], ry: number[] = [];
    for (let a = 0; a < 24; a++) {
      const ang = (a * Math.PI) / 12;
      const xx = Math.round(x + Math.cos(ang) * ringR), yy = Math.round(y + Math.sin(ang) * ringR);
      if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
      const i = yy * w + xx;
      if (weight[i] < 0.25) continue;
      ra.push(G0.a[i]); ry.push(G0.y[i]);
    }
    const nominal = 2.4 * sigma; // DoG(s, s*sqrt2) peaks for a spot of visible radius ~2.4 s
    if (ra.length < 6) return { radius: nominal, relDrop: 0 };
    ra.sort((p, q) => p - q); ry.sort((p, q) => p - q);
    const sA = ra[ra.length >> 1], sY = ry[ry.length >> 1];
    const relDrop = (sY - G0.y[i0]) / Math.max(1, sY);
    const ir = 1 / refR, id = DARK_WEIGHT / refD;
    const c = (i: number) => Math.max(G0.a[i] - sA, 0) * ir + Math.max(sY - G0.y[i], 0) * id;
    let cp = 0;
    for (let yy = -1; yy <= 1; yy++) for (let xx = -1; xx <= 1; xx++) cp = Math.max(cp, c(i0 + yy * w + xx));
    if (cp <= 1e-6) return { radius: nominal, relDrop };
    const maxD = ringR;
    let sum = 0;
    for (let a = 0; a < 8; a++) {
      const ang = (a * Math.PI) / 4, ux = Math.cos(ang), uy = Math.sin(ang);
      let d = 0.5;
      for (; d < maxD; d += 0.5) {
        const xx = Math.round(x + ux * d), yy = Math.round(y + uy * d);
        if (xx < 0 || yy < 0 || xx >= w || yy >= h) break;
        if (c(yy * w + xx) < 0.4 * cp) break;
      }
      sum += d;
    }
    // For a Gaussian-ish spot the 40% contour sits at ~0.68 of the visible radius.
    const r = 1.45 * (sum / 8);
    return { radius: Math.min(Math.max(r, 0.5 * nominal, 1.5 * ts), 1.8 * nominal, 16 * ts), relDrop };
  }

  // Non-maximum suppression by score, then cap.
  found.sort((a, b) => b.score - a.score);
  const kept: DetectedBlemish[] = [];
  for (const b of found) {
    let ok = true;
    for (const k of kept) {
      const d = Math.hypot(b.x - k.x, b.y - k.y);
      if (d < 0.8 * (b.radius + k.radius)) { ok = false; break; }
    }
    if (ok) kept.push(b);
    if (kept.length >= o.maxCount) break;
  }
  return kept;
}

function isLocalMax(m: Float32Array, i: number, v: number, w: number, sameLevel: boolean): boolean {
  for (let dy = -1; dy <= 1; dy++) {
    const row = i + dy * w;
    for (let dx = -1; dx <= 1; dx++) {
      if (sameLevel && dx === 0 && dy === 0) continue;
      if (m[row + dx] > v) return false;
    }
  }
  return true;
}

function parabolaOffset(a: number, b: number, c: number): number {
  const den = a - 2 * b + c;
  if (den >= -1e-9) return 0;
  const off = (0.5 * (a - c)) / den;
  return off > 0.5 ? 0.5 : off < -0.5 ? -0.5 : off;
}

/** Eigenvalue ratio (min/max) of the second moments of the above-half-peak response around (x, y). */
function isotropy(q: Float32Array, x: number, y: number, sigma: number, peak: number, w: number, h: number): number {
  const R = Math.ceil(2.2 * sigma) + 1;
  const t = 0.5 * peak;
  let m0 = 0, mx = 0, my = 0, mxx = 0, myy = 0, mxy = 0;
  for (let yy = Math.max(0, y - R); yy <= Math.min(h - 1, y + R); yy++) {
    for (let xx = Math.max(0, x - R); xx <= Math.min(w - 1, x + R); xx++) {
      const v = q[yy * w + xx] - t;
      if (v <= 0) continue;
      const dx = xx - x, dy = yy - y;
      m0 += v; mx += v * dx; my += v * dy; mxx += v * dx * dx; myy += v * dy * dy; mxy += v * dx * dy;
    }
  }
  if (m0 <= 0) return 0;
  mx /= m0; my /= m0;
  // Add the variance of a single texel (1/12) so 1-px blobs are not degenerate.
  const cxx = mxx / m0 - mx * mx + 1 / 12, cyy = myy / m0 - my * my + 1 / 12, cxy = mxy / m0 - mx * my;
  const tr = cxx + cyy, det = cxx * cyy - cxy * cxy;
  const disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
  const l1 = tr / 2 + disc, l2 = tr / 2 - disc;
  return l1 > 0 ? Math.max(0, l2) / l1 : 0;
}

/**
 * Detect blemishes on a full texture given a full-size 0..1 skin weight (e.g. SkinMask.weight).
 * Returned coordinates are texel coordinates of `image`.
 */
export function detectBlemishes(image: RGBAImage, maskWeight: Float32Array, options: BlemishDetectOptions = {}): DetectedBlemish[] {
  const rect = boundsOf(maskWeight, image.width, image.height, 0.02, 4);
  if (!rect) return [];
  const planes = extractPlanes(image.data, image.width, rect);
  const weight = cropPlane(maskWeight, image.width, rect);
  const found = detectBlemishesInPlanes(
    lumaPlane(planes), rednessPlane(planes), weight, planes.w, planes.h,
    { textureScale: image.width / 1024, ...options },
  );
  for (const b of found) { b.x += rect.x0; b.y += rect.y0; }
  return found;
}
