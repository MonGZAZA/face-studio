/**
 * Small, allocation-free numeric helpers for the edit engine.
 *
 * All falloff functions here are at least C1 so that masks built from them (and products of
 * them) never create visible creases in the deformed surface.
 */

export type Vec3 = [number, number, number];

export const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);

/**
 * Wendland C2 compactly supported radial function.
 * phi(0) = 1, phi(1) = 0, phi'(0) = phi'(1) = phi''(1) = 0, monotone on [0, 1].
 */
export function wendland(r: number): number {
  if (r <= 0) return 1;
  if (r >= 1) return 0;
  const a = 1 - r;
  const a2 = a * a;
  return a2 * a2 * (4 * r + 1);
}

/** Quintic smootherstep on t (clamped to [0,1]); C2 with zero slope at both ends. */
export function smootherstep(t: number): number {
  if (t <= 0) return 0;
  if (t >= 1) return 1;
  return t * t * t * (t * (t * 6 - 15) + 10);
}

/** Smooth ramp from 0 at t=a to 1 at t=b (a may be greater than b for a falling ramp). */
export function ramp(t: number, a: number, b: number): number {
  return smootherstep((t - a) / (b - a));
}

/**
 * 1D smooth window: 1 on [a, b], Wendland falloff to 0 over `fa` below a and `fb` above b.
 * Because Wendland has zero slope at r=0 the window is C1 at the plateau edges.
 */
export function window1(t: number, a: number, b: number, fa: number, fb: number): number {
  if (t < a) return fa > 0 ? wendland((a - t) / fa) : 0;
  if (t > b) return fb > 0 ? wendland((t - b) / fb) : 0;
  return 1;
}

/**
 * Plateau radial falloff: 1 for r <= inner, Wendland from inner to 1, 0 beyond.
 * `r` is a normalised (e.g. ellipsoidal) distance.
 */
export function plateau(r: number, inner: number): number {
  if (r <= inner) return 1;
  if (r >= 1) return 0;
  return wendland((r - inner) / (1 - inner));
}

/** Normalised ellipsoidal distance of (dx,dy,dz) with radii (rx,ry,rz). */
export function ellDist(dx: number, dy: number, dz: number, rx: number, ry: number, rz: number): number {
  const a = dx / rx, b = dy / ry, c = dz / rz;
  return Math.sqrt(a * a + b * b + c * c);
}

/**
 * Soft knee with an asymptotic cap: identity for |v| <= knee, then an exponential approach to `cap`
 * that is C1 at the knee (slope 1). Gives "gentle resistance" near the end of a slider.
 */
export function softKnee(v: number, knee: number, cap: number): number {
  const a = Math.abs(v);
  if (a <= knee) return v;
  const room = cap - knee;
  const out = cap - room * Math.exp(-(a - knee) / room);
  return Math.sign(v) * out;
}

/**
 * Exact inverse of softKnee for |e| < cap: v = sign(e) * (knee - room * ln((cap - |e|) / room)).
 * Used to report applied values back in SLIDER units, so apply(inverse(e)) reproduces e.
 */
export function softKneeInverse(e: number, knee: number, cap: number): number {
  const a = Math.abs(e);
  if (a <= knee) return e;
  const room = cap - knee;
  const r = Math.max(cap - a, 1e-12);
  return Math.sign(e) * (knee - room * Math.log(r / room));
}

/** Mulberry32 seeded PRNG (used by tests and nowhere in the hot path). */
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

/**
 * Least-squares fit of an even quartic y = a + b x^2 + c x^4 through (x, y) samples.
 * Used to turn the discrete lip contours into a smooth (C-infinity) curve, so masks derived
 * from them have no kinks. Returns [a, b, c].
 */
export function fitEvenQuartic(xs: number[], ys: number[]): [number, number, number] {
  // Normal equations for basis (1, x^2, x^4).
  const m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const r = [0, 0, 0];
  for (let i = 0; i < xs.length; i++) {
    const x2 = xs[i] * xs[i];
    const phi = [1, x2, x2 * x2];
    for (let j = 0; j < 3; j++) {
      r[j] += phi[j] * ys[i];
      for (let k = 0; k < 3; k++) m[j][k] += phi[j] * phi[k];
    }
  }
  // Tiny ridge for robustness when samples are nearly collinear.
  for (let j = 0; j < 3; j++) m[j][j] += 1e-9 * (1 + m[j][j]);
  return solve3(m, r);
}

/** Solves a 3x3 linear system by Cramer's rule. */
export function solve3(m: number[][], r: number[]): [number, number, number] {
  const det = (a: number[][]) =>
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
    a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
    a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
  const d = det(m);
  if (Math.abs(d) < 1e-300) return [r[0] / (m[0][0] || 1), 0, 0];
  const out: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const mc = m.map((row, i) => row.map((v, j) => (j === c ? r[i] : v)));
    out[c] = det(mc) / d;
  }
  return out;
}
