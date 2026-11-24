import { describe, it, expect } from 'vitest';
import { createPhotoRenderer, fitProjection, type DetailedPhotoRenderer } from './index';
import { rasterTriangle, TRI_PARAMS } from './raster';
import { createImage, cloneImage, type RGBAImage } from '../core/image';
import type { FaceModel } from '../core/types';
import { CANONICAL_POSITIONS, CANONICAL_UVS, CANONICAL_TRIANGLES, BOUNDARY_LOOPS } from '../data/canonicalFace';

const N = 468;

interface SynthOpts { width?: number; height?: number; scale?: number; yawDeg?: number; texSize?: number; dot?: number }

/** Smooth, non-repeating test pattern (all channels <= 218 so a white dot is easy to find). */
function patternImage(w: number, h: number): RGBAImage {
  const img = createImage(w, h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 4;
    img.data[i] = 128 + 90 * Math.sin(x * 0.21 + y * 0.03);
    img.data[i + 1] = 128 + 90 * Math.cos(y * 0.17 - x * 0.02);
    img.data[i + 2] = 128 + 90 * Math.sin((x + y) * 0.05);
    img.data[i + 3] = 255;
  }
  return img;
}

/**
 * Synthetic FaceModel: canonical geometry, photo landmarks from a known yaw rotation + orthographic
 * projection (x right, y down), a patterned photo, optional white dot drawn at a vertex.
 */
function makeModel(o: SynthOpts = {}): FaceModel {
  const W = o.width ?? 640, H = o.height ?? 480, s = o.scale ?? 18;
  const yaw = ((o.yawDeg ?? 0) * Math.PI) / 180;
  const cx = W / 2, cy = H / 2;
  const landmarks = new Float32Array(478 * 3);
  for (let i = 0; i < N; i++) {
    const X = CANONICAL_POSITIONS[i * 3], Y = CANONICAL_POSITIONS[i * 3 + 1], Z = CANONICAL_POSITIONS[i * 3 + 2];
    const xr = Math.cos(yaw) * X + Math.sin(yaw) * Z;
    const zr = -Math.sin(yaw) * X + Math.cos(yaw) * Z;
    landmarks[i * 3] = (cx + s * xr) / W;
    landmarks[i * 3 + 1] = (cy - s * Y) / H;
    landmarks[i * 3 + 2] = (-s * zr) / W;
  }
  const image = patternImage(W, H);
  if (o.dot !== undefined) {
    const px = landmarks[o.dot * 3] * W, py = landmarks[o.dot * 3 + 1] * H;
    for (let y = Math.floor(py - 3); y <= Math.ceil(py + 3); y++) for (let x = Math.floor(px - 3); x <= Math.ceil(px + 3); x++) {
      if (Math.hypot(x + 0.5 - px, y + 0.5 - py) <= 2.2) {
        const i = (y * W + x) * 4;
        image.data[i] = image.data[i + 1] = image.data[i + 2] = 255;
      }
    }
  }
  const ts = o.texSize ?? 256;
  const texture = createImage(ts, ts, [180, 140, 120, 255]);
  for (let i = 0; i < ts * ts; i++) texture.data[i * 4] = 150 + (i % 37);
  return {
    positions: new Float32Array(CANONICAL_POSITIONS),
    uvs: new Float32Array(CANONICAL_UVS),
    triangles: new Uint16Array(CANONICAL_TRIANGLES),
    texture,
    coverage: new Uint8Array(ts * ts).fill(255),
    source: 'scan',
    frontal: { image, landmarks },
    stats: { viewsUsed: 1, yawRangeDeg: [0, 0], meanResidualCm: 0 },
  };
}

function maxDiff(a: RGBAImage, b: RGBAImage): number {
  let m = 0;
  for (let i = 0; i < a.data.length; i++) { const d = Math.abs(a.data[i] - b.data[i]); if (d > m) m = d; }
  return m;
}

/** Centroid of near-white pixels. */
function whiteCentroid(img: RGBAImage): [number, number, number] {
  let sx = 0, sy = 0, n = 0;
  for (let y = 0; y < img.height; y++) for (let x = 0; x < img.width; x++) {
    const i = (y * img.width + x) * 4;
    if (img.data[i] > 235 && img.data[i + 1] > 235 && img.data[i + 2] > 235) { sx += x + 0.5; sy += y + 0.5; n++; }
  }
  return [sx / n, sy / n, n];
}

function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/** Face slimming-ish global edit: scale x by 0.94 about the midline and lift the chin. */
function bigEdit(base: Float32Array): Float32Array {
  const p = new Float32Array(base);
  for (let i = 0; i < N; i++) {
    p[i * 3] *= 0.94;
    if (p[i * 3 + 1] < -4) p[i * 3 + 1] += 0.3 * ((-4 - p[i * 3 + 1]) / 5);
  }
  return p;
}

function renderer(model: FaceModel): DetailedPhotoRenderer {
  const r = createPhotoRenderer(model);
  if (!r) throw new Error('renderer is null');
  return r;
}

describe('createPhotoRenderer', () => {
  it('returns null without a frontal photo', () => {
    const m = makeModel();
    delete m.frontal;
    expect(createPhotoRenderer(m)).toBeNull();
  });

  it('fits a projection that maps base vertices onto the landmarks (frontal and yawed)', () => {
    for (const yawDeg of [0, 14]) {
      const m = makeModel({ yawDeg });
      const proj = fitProjection(m.positions, m.frontal!.landmarks, 640, 480);
      expect(proj.rmsPx).toBeLessThan(0.05);
      // x-scale of a +X model step equals s*cos(yaw) for this synthetic camera.
      expect(proj.m[0]).toBeCloseTo(18 * Math.cos((yawDeg * Math.PI) / 180), 2);
      expect(proj.m[4]).toBeCloseTo(-18, 2);
      const r = renderer(m);
      const projected = r.projectEdited(m.positions);
      for (let i = 0; i < N * 2; i++) expect(projected[i]).toBeCloseTo(r.landmarkPx[i], 6);
    }
  });

  it('identity edit reproduces the photo exactly (incremental) and within 1 level (full raster)', () => {
    const m = makeModel({ yawDeg: 8 });
    const r = renderer(m);
    const out = createImage(r.width, r.height);
    r.render(m.positions, m.texture, out);
    expect(maxDiff(out, m.frontal!.image)).toBe(0);
    expect(r.lastStats.trianglesRastered).toBe(0);

    const full = createImage(r.width, r.height);
    r.render(m.positions, cloneImage(m.texture), full, { full: true });
    expect(maxDiff(full, m.frontal!.image)).toBeLessThanOrEqual(1);
  });

  it('moves image content with a displaced vertex', () => {
    const m = makeModel({ dot: 1 }); // white dot on the nose tip
    const r = renderer(m);
    const [x0, y0, n0] = whiteCentroid(m.frontal!.image);
    expect(n0).toBeGreaterThan(5);
    const cases: [number, number, number, number][] = [
      // [dX cm, dY cm, expected dx px, expected dy px] (+X = subject's left = image right, +Y up = image up)
      [0.5, 0, 9, 0], [-0.5, 0, -9, 0], [0, 0.4, 0, -7.2],
    ];
    for (const [dX, dY, ex, ey] of cases) {
      const p = new Float32Array(m.positions);
      p[1 * 3] += dX; p[1 * 3 + 1] += dY;
      const out = createImage(r.width, r.height);
      r.render(p, m.texture, out);
      const [x1, y1, n1] = whiteCentroid(out);
      expect(n1).toBeGreaterThan(3);
      const mx = x1 - x0, my = y1 - y0;
      // The dot sits on the vertex, so it should follow most of the vertex motion.
      if (ex !== 0) { expect(mx * Math.sign(ex)).toBeGreaterThan(Math.abs(ex) * 0.6); expect(Math.abs(my)).toBeLessThan(1.5); }
      if (ey !== 0) { expect(my * Math.sign(ey)).toBeGreaterThan(Math.abs(ey) * 0.6); expect(Math.abs(mx)).toBeLessThan(1.5); }
    }
  });

  it('never changes the image border (typical framing) or corners (face filling the frame)', () => {
    // Typical framing: the fixed outer ring fits inside the image, so the whole border is untouched.
    {
      const m = makeModel({ yawDeg: 6 });
      const r = renderer(m);
      const out = createImage(r.width, r.height);
      r.render(bigEdit(m.positions), m.texture, out);
      const src = m.frontal!.image;
      expect(maxDiff(out, src)).toBeGreaterThan(10); // something did change
      const W = r.width, H = r.height;
      let changed = 0;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        if (x > 1 && x < W - 2 && y > 1 && y < H - 2) continue;
        const i = (y * W + x) * 4;
        if (out.data[i] !== src.data[i] || out.data[i + 1] !== src.data[i + 1] || out.data[i + 2] !== src.data[i + 2]) changed++;
      }
      expect(changed).toBe(0);
    }
    // Face nearly touching the top/bottom edges: rings may spill past those edges (to avoid
    // folding), but the corners stay fixed.
    {
      const m = makeModel({ width: 480, height: 400, scale: 20 });
      const r = renderer(m);
      const out = createImage(r.width, r.height);
      r.render(bigEdit(m.positions), m.texture, out);
      const src = m.frontal!.image;
      const W = r.width, H = r.height;
      for (const [cx, cy] of [[0, 0], [W - 6, 0], [0, H - 6], [W - 6, H - 6]]) {
        for (let y = cy; y < cy + 6; y++) for (let x = cx; x < cx + 6; x++) {
          const i = (y * W + x) * 4;
          expect([out.data[i], out.data[i + 1], out.data[i + 2]]).toEqual([src.data[i], src.data[i + 1], src.data[i + 2]]);
        }
      }
    }
  });

  it('has no holes: the mesh alone writes every pixel, and matches the incremental render', () => {
    const m = makeModel({ yawDeg: 10 });
    const r = renderer(m);
    const edited = bigEdit(m.positions);
    const full = createImage(r.width, r.height, [0, 0, 0, 0]); // sentinel alpha 0
    r.render(edited, m.texture, full, { full: true });
    let holes = 0;
    for (let i = 3; i < full.data.length; i += 4) if (full.data[i] !== 255) holes++;
    expect(holes).toBe(0);

    const inc = createImage(r.width, r.height);
    r.render(edited, m.texture, inc);
    let off = 0;
    for (let i = 0; i < inc.data.length; i++) if (Math.abs(inc.data[i] - full.data[i]) > 1) off++;
    expect(off / inc.data.length).toBeLessThan(0.001);
  });

  it('applies the skin retouch delta only inside the face, feathered at the silhouette', () => {
    const m = makeModel();
    const r = renderer(m);
    const tex = cloneImage(m.texture);
    for (let i = 0; i < tex.data.length; i += 4) tex.data[i + 1] = Math.min(255, tex.data[i + 1] + 40); // +40 green everywhere
    const out = createImage(r.width, r.height);
    r.render(m.positions, tex, out);
    expect(r.lastStats.skinApplied).toBe(true);

    const src = m.frontal!.image;
    const oval: [number, number][] = BOUNDARY_LOOPS.silhouette.map((v) => [r.landmarkPx[v * 2], r.landmarkPx[v * 2 + 1]]);
    let outsideChanged = 0, insideChanged = 0;
    for (let y = 0; y < r.height; y++) for (let x = 0; x < r.width; x++) {
      const i = (y * r.width + x) * 4;
      const changed = out.data[i] !== src.data[i] || out.data[i + 1] !== src.data[i + 1] || out.data[i + 2] !== src.data[i + 2];
      if (pointInPolygon(x + 0.5, y + 0.5, oval)) { if (changed) insideChanged++; } else if (changed) outsideChanged++;
    }
    expect(outsideChanged).toBe(0);
    expect(insideChanged).toBeGreaterThan(1000);
    // Deep inside (cheek, mask = 1): full +40 on green, red/blue untouched.
    const cheek = 50; // LM.cheekRight
    const cxp = Math.floor(r.landmarkPx[cheek * 2]), cyp = Math.floor(r.landmarkPx[cheek * 2 + 1]);
    const ci = (cyp * r.width + cxp) * 4;
    expect(out.data[ci + 1] - src.data[ci + 1]).toBeGreaterThanOrEqual(Math.min(40, 255 - src.data[ci + 1]) - 1);
    expect(Math.abs(out.data[ci] - src.data[ci])).toBeLessThanOrEqual(1);
    // On the silhouette itself the feather mask is 0.
    const sil = BOUNDARY_LOOPS.silhouette[20];
    const sx = r.landmarkPx[sil * 2], sy = r.landmarkPx[sil * 2 + 1];
    const si = (Math.floor(sy) * r.width + Math.floor(sx)) * 4;
    expect(Math.abs(out.data[si + 1] - src.data[si + 1])).toBeLessThan(12);
  });

  it('a local retouch only changes the photo near the corresponding face location', () => {
    const m = makeModel();
    const r = renderer(m);
    const tex = cloneImage(m.texture);
    const v = 50; // cheek vertex
    const u = m.uvs[v * 2], vv = m.uvs[v * 2 + 1];
    const tx = Math.round(u * tex.width), ty = Math.round((1 - vv) * tex.height);
    for (let y = ty - 3; y <= ty + 3; y++) for (let x = tx - 3; x <= tx + 3; x++) tex.data[(y * tex.width + x) * 4 + 2] = 0;
    const out = createImage(r.width, r.height);
    r.render(m.positions, tex, out);
    const src = m.frontal!.image;
    const px = r.landmarkPx[v * 2], py = r.landmarkPx[v * 2 + 1];
    let far = 0, near = 0;
    for (let y = 0; y < r.height; y++) for (let x = 0; x < r.width; x++) {
      const i = (y * r.width + x) * 4;
      if (out.data[i + 2] === src.data[i + 2]) continue;
      if (Math.hypot(x + 0.5 - px, y + 0.5 - py) < 30) near++; else far++;
    }
    expect(near).toBeGreaterThan(5);
    expect(far).toBe(0);
  });

  it('throws on a wrong-sized output buffer', () => {
    const m = makeModel();
    const r = renderer(m);
    expect(() => r.render(m.positions, m.texture, createImage(10, 10))).toThrow();
  });

  it('renders a 1280x720 photo with a full-face edit + retouch fast', () => {
    const m = makeModel({ width: 1280, height: 720, scale: 26, yawDeg: 6, texSize: 1024 });
    const r = renderer(m);
    const edited = bigEdit(m.positions);
    const tex = cloneImage(m.texture);
    for (let i = 0; i < tex.data.length; i += 4 * 7) tex.data[i] = Math.max(0, tex.data[i] - 20);
    const out = createImage(r.width, r.height);
    r.render(edited, tex, out); // warm-up (JIT)
    const times: number[] = [];
    for (let k = 0; k < 5; k++) { r.render(edited, tex, out); times.push(r.lastStats.ms); }
    // Nose-only edit: only a small dirty region is re-rasterised.
    const nose = new Float32Array(m.positions);
    for (const v of [1, 2, 4, 5, 19, 94, 98, 327, 129, 358]) nose[v * 3] *= 0.85;
    const noseTimes: number[] = [];
    for (let k = 0; k < 5; k++) { r.render(nose, m.texture, out); noseTimes.push(r.lastStats.ms); }
    const med = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
    console.log(`[photo] 1280x720 full-face edit + retouch: median ${med(times).toFixed(1)} ms (${r.lastStats.pixelsWritten} px last nose render); nose-only edit: median ${med(noseTimes).toFixed(1)} ms`);
    expect(med(times)).toBeLessThan(250); // generous for CI; browser target is < 60 ms
    expect(med(noseTimes)).toBeLessThan(med(times) + 5);
  });
});

describe('rasterTriangle', () => {
  it('two triangles sharing an edge cover a square without cracks', () => {
    const W = 64, H = 64;
    const src = createImage(W, H, [10, 20, 30, 255]);
    const out = createImage(W, H, [0, 0, 0, 0]);
    const p = new Float64Array(TRI_PARAMS);
    // An irregular quad split along a diagonal, identity mapping.
    const q = [[3.3, 2.7], [60.1, 5.2], [58.4, 61.9], [1.2, 57.6]];
    for (const [a, b, c] of [[0, 1, 2], [0, 2, 3]]) {
      p.set([q[a][0], q[a][1], q[b][0], q[b][1], q[c][0], q[c][1]], 0);
      p.set([q[a][0], q[a][1], q[b][0], q[b][1], q[c][0], q[c][1]], 6);
      rasterTriangle(src.data, out.data, W, H, p, null);
    }
    // Every pixel centre strictly inside the quad must be written.
    let missing = 0;
    for (let y = 8; y < 54; y++) for (let x = 8; x < 54; x++) if (out.data[(y * W + x) * 4 + 3] !== 255) missing++;
    expect(missing).toBe(0);
  });
});
