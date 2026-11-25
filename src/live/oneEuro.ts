/**
 * One Euro filter (Casiez, Roussel & Vogel, CHI 2012) over a vector of values (e.g. every landmark
 * coordinate): a low-pass filter whose cutoff rises with speed, so a still face is rock steady (no
 * shimmer) while a moving face is followed with little lag. MediaPipe's own landmark smoothing is of
 * this kind. Each coordinate has its own speed estimate.
 */
export class OneEuroVector {
  private x: Float32Array | null = null;
  private dx: Float32Array | null = null;
  private tPrev = 0;

  /**
   * @param minCutoff Hz at rest (lower = steadier, more lag when starting to move).
   * @param beta how fast the cutoff grows with speed (higher = less lag when moving).
   * @param dCutoff Hz for the speed estimate itself.
   */
  constructor(private minCutoff = 1.2, private beta = 0.02, private dCutoff = 1.0) {}

  reset(): void { this.x = null; this.dx = null; }

  private static alpha(cutoff: number, dt: number): number {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }

  /**
   * Filters `v` (sampled at time `tMs`) in place-safe fashion and returns the filtered vector
   * (owned by the filter; copy it if you keep it). `scale` converts values to the unit that
   * `beta` is tuned in (e.g. image width for normalised coordinates, so speed is in px/s).
   */
  filter(v: ArrayLike<number>, tMs: number, scale = 1): Float32Array {
    const n = v.length;
    if (!this.x || this.x.length !== n) {
      this.x = Float32Array.from(v);
      this.dx = new Float32Array(n);
      this.tPrev = tMs;
      return this.x;
    }
    const dt = Math.max(1e-3, (tMs - this.tPrev) / 1000);
    this.tPrev = tMs;
    const aD = OneEuroVector.alpha(this.dCutoff, dt);
    const x = this.x, dx = this.dx!;
    for (let i = 0; i < n; i++) {
      const d = (v[i] - x[i]) / dt;
      dx[i] += aD * (d - dx[i]);
      const cutoff = this.minCutoff + this.beta * Math.abs(dx[i]) * scale;
      x[i] += OneEuroVector.alpha(cutoff, dt) * (v[i] - x[i]);
    }
    return x;
  }
}
