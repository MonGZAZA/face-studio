/**
 * Inverse-mapping triangle rasteriser (pure data, Node-testable).
 *
 * For each destination pixel centre inside the destination triangle we compute barycentric
 * coordinates, map them to the source triangle and sample the source image bilinearly. All the
 * quantities involved (barycentrics, source position, texel position, mask) are affine in the
 * destination pixel position, so they are evaluated once per row and then advanced by constant
 * increments along the row. The covered x-span of each row is solved analytically from the three
 * edge (barycentric >= 0) half-planes, so no pixel of the bounding box is tested needlessly.
 */

/** Retouch delta texture: retouched - original, 3 channels, texel row 0 = top (v = 1). */
export interface SkinDelta {
  delta: Int16Array;
  width: number;
  height: number;
}

/**
 * Layout of the reusable parameter block passed to rasterTriangle (avoids per-call allocation):
 *  [0..5]   destination x0,y0,x1,y1,x2,y2 (continuous pixel coords)
 *  [6..11]  source      x0,y0,x1,y1,x2,y2
 *  [12..17] texel coords tx0,ty0,tx1,ty1,tx2,ty2 (index space, i.e. already minus 0.5)  [skin only]
 *  [18..20] skin mask weight at the three vertices                                     [skin only]
 */
export const TRI_PARAMS = 21;

/** Shared edges are covered by both neighbours (writes are idempotent), so a small tolerance closes cracks. */
const EDGE_EPS = 1e-7;

/**
 * Rasterise one triangle. Returns the number of pixels written.
 * `src` and `out` are RGBA buffers of the same width x height.
 */
export function rasterTriangle(
  src: Uint8ClampedArray, out: Uint8ClampedArray, width: number, height: number,
  p: Float64Array, skin: SkinDelta | null,
): number {
  const x0 = p[0], y0 = p[1], x1 = p[2], y1 = p[3], x2 = p[4], y2 = p[5];
  const det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
  if (!(Math.abs(det) > 1e-9)) return 0;
  const inv = 1 / det;

  // Barycentrics as affine functions of (x, y):  b = bx * x + by * y + bc.
  const b1x = (y2 - y0) * inv, b1y = -(x2 - x0) * inv, b1c = -(x0 * b1x + y0 * b1y);
  const b2x = -(y1 - y0) * inv, b2y = (x1 - x0) * inv, b2c = -(x0 * b2x + y0 * b2y);
  const b0x = -b1x - b2x, b0y = -b1y - b2y, b0c = 1 - b1c - b2c;

  // Any per-vertex attribute A interpolates as A0 + b1 (A1 - A0) + b2 (A2 - A0), also affine.
  const s0x = p[6], s0y = p[7];
  const e1x = p[8] - s0x, e1y = p[9] - s0y, e2x = p[10] - s0x, e2y = p[11] - s0y;
  const sxX = b1x * e1x + b2x * e2x, sxY = b1y * e1x + b2y * e2x, sxC = s0x + b1c * e1x + b2c * e2x;
  const syX = b1x * e1y + b2x * e2y, syY = b1y * e1y + b2y * e2y, syC = s0y + b1c * e1y + b2c * e2y;

  let tuX = 0, tuY = 0, tuC = 0, tvX = 0, tvY = 0, tvC = 0, mX = 0, mY = 0, mC = 0;
  if (skin) {
    const t0x = p[12], t0y = p[13];
    const f1x = p[14] - t0x, f1y = p[15] - t0y, f2x = p[16] - t0x, f2y = p[17] - t0y;
    tuX = b1x * f1x + b2x * f2x; tuY = b1y * f1x + b2y * f2x; tuC = t0x + b1c * f1x + b2c * f2x;
    tvX = b1x * f1y + b2x * f2y; tvY = b1y * f1y + b2y * f2y; tvC = t0y + b1c * f1y + b2c * f2y;
    const m0 = p[18], g1 = p[19] - m0, g2 = p[20] - m0;
    mX = b1x * g1 + b2x * g2; mY = b1y * g1 + b2y * g2; mC = m0 + b1c * g1 + b2c * g2;
  }

  const minX = Math.min(x0, x1, x2), maxX = Math.max(x0, x1, x2);
  const minY = Math.min(y0, y1, y2), maxY = Math.max(y0, y1, y2);
  const pyStart = Math.max(0, Math.floor(minY - 0.5));
  const pyEnd = Math.min(height - 1, Math.ceil(maxY - 0.5));
  const bxStart = Math.max(0, Math.floor(minX - 0.5));
  const bxEnd = Math.min(width - 1, Math.ceil(maxX - 0.5));
  if (pyStart > pyEnd || bxStart > bxEnd) return 0;

  const wMax = width - 1, hMax = height - 1;
  const tw = skin ? skin.width : 0, th = skin ? skin.height : 0;
  const twMax = tw - 1, thMax = th - 1;
  const delta = skin ? skin.delta : null;
  let written = 0;

  for (let py = pyStart; py <= pyEnd; py++) {
    const yc = py + 0.5;
    // Solve bk(x) = bkx * x + (bky * yc + bkc) >= -eps for each k -> x-interval.
    let lo = -Infinity, hi = Infinity;
    let empty = false;
    for (let k = 0; k < 3; k++) {
      const a = k === 0 ? b0x : k === 1 ? b1x : b2x;
      const b = (k === 0 ? b0y : k === 1 ? b1y : b2y) * yc + (k === 0 ? b0c : k === 1 ? b1c : b2c);
      if (a > 1e-15) { const v = (-EDGE_EPS - b) / a; if (v > lo) lo = v; }
      else if (a < -1e-15) { const v = (-EDGE_EPS - b) / a; if (v < hi) hi = v; }
      else if (b < -EDGE_EPS) { empty = true; break; }
    }
    if (empty) continue;
    let xs = Math.ceil(lo - 0.5), xe = Math.floor(hi - 0.5);
    if (xs < bxStart) xs = bxStart;
    if (xe > bxEnd) xe = bxEnd;
    if (xs > xe) continue;

    const xc = xs + 0.5;
    let sx = sxX * xc + sxY * yc + sxC;
    let sy = syX * xc + syY * yc + syC;
    let tu = tuX * xc + tuY * yc + tuC;
    let tv = tvX * xc + tvY * yc + tvC;
    let mk = mX * xc + mY * yc + mC;
    let o = (py * width + xs) * 4;

    for (let px = xs; px <= xe; px++, o += 4) {
      // Bilinear source sample (pixel centres at integer + 0.5), edge-clamped.
      let fx = sx - 0.5, fy = sy - 0.5;
      if (fx < 0) fx = 0; else if (fx > wMax) fx = wMax;
      if (fy < 0) fy = 0; else if (fy > hMax) fy = hMax;
      const ix = fx | 0, iy = fy | 0;
      const ax = fx - ix, ay = fy - iy;
      const dx = ix < wMax ? 4 : 0;
      const dy = iy < hMax ? width * 4 : 0;
      const i00 = (iy * width + ix) * 4, i10 = i00 + dx, i01 = i00 + dy, i11 = i01 + dx;
      const w00 = (1 - ax) * (1 - ay), w10 = ax * (1 - ay), w01 = (1 - ax) * ay, w11 = ax * ay;
      let r = src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11;
      let g = src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11;
      let bl = src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11;
      const al = src[i00 + 3] * w00 + src[i10 + 3] * w10 + src[i01 + 3] * w01 + src[i11 + 3] * w11;

      if (delta !== null && mk > 1e-3) {
        // Bilinear sample of the retouch delta at the interpolated texel, weighted by the feather mask.
        let gx = tu, gy = tv;
        if (gx < 0) gx = 0; else if (gx > twMax) gx = twMax;
        if (gy < 0) gy = 0; else if (gy > thMax) gy = thMax;
        const jx = gx | 0, jy = gy | 0;
        const cx = gx - jx, cy = gy - jy;
        const ddx = jx < twMax ? 3 : 0;
        const ddy = jy < thMax ? tw * 3 : 0;
        const j00 = (jy * tw + jx) * 3, j10 = j00 + ddx, j01 = j00 + ddy, j11 = j01 + ddx;
        const m = mk > 1 ? 1 : mk;
        const v00 = (1 - cx) * (1 - cy) * m, v10 = cx * (1 - cy) * m, v01 = (1 - cx) * cy * m, v11 = cx * cy * m;
        r += delta[j00] * v00 + delta[j10] * v10 + delta[j01] * v01 + delta[j11] * v11;
        g += delta[j00 + 1] * v00 + delta[j10 + 1] * v10 + delta[j01 + 1] * v01 + delta[j11 + 1] * v11;
        bl += delta[j00 + 2] * v00 + delta[j10 + 2] * v10 + delta[j01 + 2] * v01 + delta[j11 + 2] * v11;
      }

      out[o] = r; out[o + 1] = g; out[o + 2] = bl; out[o + 3] = al; // Uint8ClampedArray rounds + clamps
      sx += sxX; sy += syX; tu += tuX; tv += tvX; mk += mX;
    }
    written += xe - xs + 1;
  }
  return written;
}

/**
 * Identity version of rasterTriangle for an unmoved triangle (destination == source): copies the
 * covered pixel span of every row as 32-bit words, with exactly the same coverage rule, so the
 * result is byte-identical to resampling at pixel centres. Returns the number of pixels written.
 */
export function copyTriangle(src32: Uint32Array, out32: Uint32Array, width: number, height: number, p: Float64Array): number {
  const x0 = p[0], y0 = p[1], x1 = p[2], y1 = p[3], x2 = p[4], y2 = p[5];
  const det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
  if (!(Math.abs(det) > 1e-9)) return 0;
  const inv = 1 / det;
  const b1x = (y2 - y0) * inv, b1y = -(x2 - x0) * inv, b1c = -(x0 * b1x + y0 * b1y);
  const b2x = -(y1 - y0) * inv, b2y = (x1 - x0) * inv, b2c = -(x0 * b2x + y0 * b2y);
  const b0x = -b1x - b2x, b0y = -b1y - b2y, b0c = 1 - b1c - b2c;
  const minX = Math.min(x0, x1, x2), maxX = Math.max(x0, x1, x2);
  const minY = Math.min(y0, y1, y2), maxY = Math.max(y0, y1, y2);
  const pyStart = Math.max(0, Math.floor(minY - 0.5));
  const pyEnd = Math.min(height - 1, Math.ceil(maxY - 0.5));
  const bxStart = Math.max(0, Math.floor(minX - 0.5));
  const bxEnd = Math.min(width - 1, Math.ceil(maxX - 0.5));
  if (pyStart > pyEnd || bxStart > bxEnd) return 0;
  let written = 0;
  for (let py = pyStart; py <= pyEnd; py++) {
    const yc = py + 0.5;
    let lo = -Infinity, hi = Infinity;
    let empty = false;
    for (let k = 0; k < 3; k++) {
      const a = k === 0 ? b0x : k === 1 ? b1x : b2x;
      const b = (k === 0 ? b0y : k === 1 ? b1y : b2y) * yc + (k === 0 ? b0c : k === 1 ? b1c : b2c);
      if (a > 1e-15) { const v = (-EDGE_EPS - b) / a; if (v > lo) lo = v; }
      else if (a < -1e-15) { const v = (-EDGE_EPS - b) / a; if (v < hi) hi = v; }
      else if (b < -EDGE_EPS) { empty = true; break; }
    }
    if (empty) continue;
    let xs = Math.ceil(lo - 0.5), xe = Math.floor(hi - 0.5);
    if (xs < bxStart) xs = bxStart;
    if (xe > bxEnd) xe = bxEnd;
    if (xs > xe) continue;
    const o = py * width;
    for (let i = o + xs, end = o + xe; i <= end; i++) out32[i] = src32[i];
    written += xe - xs + 1;
  }
  return written;
}
