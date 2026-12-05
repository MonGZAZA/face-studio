/**
 * A starting face for captures that cannot measure the profile: the generic face with the nose tip and the lower lip moved to
 * typical Thai depths from the literature.
 *
 * Why. MediaPipe's depth is almost the same for every face (on 40 real face shapes drawn as meshes the detector's nose depth had
 * a slope of 0.01 against the true nose, and two public photographs gave the same value), and from a front view nothing else
 * says how far the nose or the lower lip stands out, so the fusion falls back to its prior. The generic canonical face is more
 * projecting at the nose and further back at the lower lip than typical East Asian faces, so a front-only scan inherits that
 * error. Setting just these two numbers from a published Thai sample cut the front-only error measured against 98 real East
 * Asian face shapes with the real detector's output from about 4.2 to 2.9 mm at the nose and from 5.0 to 2.4 mm at the lower
 * lip (docs/RESEARCH_NOTES.md note 115).
 *
 * Source of the numbers: Sutthiprapaporn P, et al. Establishing Esthetic Lateral Cephalometric Values for Thai Adults after
 * Orthodontic Treatment. Khon Kaen Dent J 2020;23(2):31-4, Table 3 (200 adults with pleasing profiles): nose projection
 * (pronasale to the subnasale vertical) 13.1 mm; lower lip to the subnasale vertical 1.4 mm. A treated, pleasing-profile
 * sample, so a typical target rather than a population mean. The chin number of the same paper is NOT used: it made the chin
 * worse on the real shapes.
 */
import { CANONICAL_POSITIONS, VERTEX_COUNT } from '../data/canonicalFace';

const N = VERTEX_COUNT;
/**
 * Weight of the prior along the depth axis for captures without turned views (the fusion's default is 0.35 divided by the number of views).
 * With the tracker's depth nearly the same for every face, trusting the prior more helps: front only, real tracker output, 98 real shapes,
 * nose error 2.9 -> 2.05 mm, chin 4.0 -> 3.5 mm, lower lip unchanged (2.4 mm), mean vertex error 4.28 -> 4.11 mm (priorDepth 1); 3 or 10 lower the
 * nose error further but raise the lower-lip error (the lip figure of the prior is itself 3 mm from the mean of those shapes).
 */
export const THIN_PRIOR_DEPTH = 1;
/** Depth of the pronasale ahead of the subnasale, cm. */
export const THAI_NOSE_PROJECTION_CM = 1.31;
/** Depth of the lower lip ahead of the subnasale, cm. */
export const THAI_LOWER_LIP_CM = 0.14;

const NOSE_TIP = [1, 4, 5], SUBNASALE = 2, LOWER_LIP = 17;
const zMax = (p: ArrayLike<number>, ids: number[]): number => Math.max(...ids.map((i) => p[i * 3 + 2]));

/** Nose projection and lower-lip depth relative to the subnasale (cm), the two quantities this prior sets. */
export function profileDepths(p: ArrayLike<number>): { nose: number; lip: number } {
  return { nose: zMax(p, NOSE_TIP) - p[SUBNASALE * 3 + 2], lip: p[LOWER_LIP * 3 + 2] - p[SUBNASALE * 3 + 2] };
}

function bump(base: ArrayLike<number>, centre: number, radius: number): Float64Array {
  const b = new Float64Array(N);
  for (let v = 0; v < N; v++) {
    const d = Math.hypot(base[v * 3] - base[centre * 3], base[v * 3 + 1] - base[centre * 3 + 1], base[v * 3 + 2] - base[centre * 3 + 2]);
    b[v] = Math.exp(-(d * d) / (2 * radius * radius));
  }
  return b;
}

let cached: Float64Array | null = null;

/** 468*3 positions (cm): the generic face with smooth depth bumps at the nose tip and the lower lip. */
export function thaiProfilePrior(): Float64Array {
  if (cached) return cached;
  const base = Float64Array.from(CANONICAL_POSITIONS);
  const bases = [bump(base, 1, 1.4), bump(base, LOWER_LIP, 1.3)];
  let amp = [0, 0];
  const build = (a: number[]): Float64Array => {
    const p = Float64Array.from(base);
    for (let v = 0; v < N; v++) p[v * 3 + 2] += a[0] * bases[0][v] + a[1] * bases[1][v];
    return p;
  };
  for (let it = 0; it < 16; it++) {
    const m = profileDepths(build(amp));
    amp = [amp[0] + (THAI_NOSE_PROJECTION_CM - m.nose), amp[1] + (THAI_LOWER_LIP_CM - m.lip)];
  }
  cached = build(amp);
  return cached;
}
