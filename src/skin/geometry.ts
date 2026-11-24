/** Tiny 2D raster helpers for building masks in texel space. Points are flat [x0, y0, x1, y1, ...]. */

function pointInPolygon(px: number, py: number, pts: ArrayLike<number>): boolean {
  let inside = false;
  const n = pts.length >> 1;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = pts[2 * i], yi = pts[2 * i + 1], xj = pts[2 * j], yj = pts[2 * j + 1];
    if ((yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function distToSegmentSq(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax, dy = by - ay;
  const l2 = dx * dx + dy * dy;
  let t = l2 > 0 ? ((px - ax) * dx + (py - ay) * dy) / l2 : 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const ex = ax + t * dx - px, ey = ay + t * dy - py;
  return ex * ex + ey * ey;
}

function distToPolylineSq(px: number, py: number, pts: ArrayLike<number>, closed: boolean): number {
  const n = pts.length >> 1;
  if (n === 1) return (px - pts[0]) ** 2 + (py - pts[1]) ** 2;
  let best = Infinity;
  const segs = closed ? n : n - 1;
  for (let i = 0; i < segs; i++) {
    const j = (i + 1) % n;
    const d = distToSegmentSq(px, py, pts[2 * i], pts[2 * i + 1], pts[2 * j], pts[2 * j + 1]);
    if (d < best) best = d;
  }
  return best;
}

/**
 * Set target[texel] = value for every texel centre inside the polygon or within `dilate` texels of it
 * (a true Euclidean dilation, so thin shapes grow uniformly rather than being scaled about a centre).
 * Fewer than 3 points are treated as a polyline / point (useful for capsules and disks).
 */
export function fillPolygon(
  target: Uint8Array, width: number, height: number, pts: ArrayLike<number>, value: number, dilate = 0,
): void {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (let i = 0; i < pts.length; i += 2) {
    minX = Math.min(minX, pts[i]); maxX = Math.max(maxX, pts[i]);
    minY = Math.min(minY, pts[i + 1]); maxY = Math.max(maxY, pts[i + 1]);
  }
  const x0 = Math.max(0, Math.floor(minX - dilate)), x1 = Math.min(width - 1, Math.ceil(maxX + dilate));
  const y0 = Math.max(0, Math.floor(minY - dilate)), y1 = Math.min(height - 1, Math.ceil(maxY + dilate));
  const d2 = dilate * dilate;
  const closed = pts.length >= 6;
  if (closed && dilate <= 0) { scanlineFill(target, width, pts, value, x0, x1, y0, y1); return; }
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      if ((closed && pointInPolygon(x, y, pts)) || (dilate > 0 && distToPolylineSq(x, y, pts, closed) <= d2)) {
        target[y * width + x] = value;
      }
    }
  }
}

/** Even-odd scanline fill at texel centres (same inside rule as pointInPolygon, O(edges) per row). */
function scanlineFill(
  target: Uint8Array, width: number, pts: ArrayLike<number>, value: number,
  x0: number, x1: number, y0: number, y1: number,
): void {
  const n = pts.length >> 1;
  const xs: number[] = [];
  for (let y = y0; y <= y1; y++) {
    xs.length = 0;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const xi = pts[2 * i], yi = pts[2 * i + 1], xj = pts[2 * j], yj = pts[2 * j + 1];
      if ((yi > y) !== (yj > y)) xs.push(((xj - xi) * (y - yi)) / (yj - yi) + xi);
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      // Texel x is inside when xs[k] < x < xs[k+1] (pointInPolygon: px < crossing toggles).
      const a = Math.max(x0, Math.floor(xs[k]) + 1), b = Math.min(x1, Math.ceil(xs[k + 1]) - 1);
      for (let x = a; x <= b; x++) target[y * width + x] = value;
    }
  }
}

/** Capsule (thick segment), or a disk when a == b. */
export function fillCapsule(
  target: Uint8Array, width: number, height: number,
  ax: number, ay: number, bx: number, by: number, radius: number, value: number,
): void {
  fillPolygon(target, width, height, [ax, ay, bx, by], value, radius);
}

/** Convex hull (monotone chain), flat array. */
export function convexHull(pts: ArrayLike<number>): number[] {
  const p: [number, number][] = [];
  for (let i = 0; i < pts.length; i += 2) p.push([pts[i], pts[i + 1]]);
  p.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p.flat();
  const cross = (o: number[], a: number[], b: number[]) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: [number, number][] = [];
  for (const q of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop();
    lower.push(q);
  }
  const upper: [number, number][] = [];
  for (let i = p.length - 1; i >= 0; i--) {
    const q = p[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop();
    upper.push(q);
  }
  lower.pop(); upper.pop();
  return lower.concat(upper).flat();
}
