/**
 * Push-pull (pull-push) scattered-data fill, after Gortler et al. 1996 "The Lumigraph".
 *
 * Input: colour channels plus a confidence weight in [0, 1] per pixel (0 = unknown). Push builds a pyramid
 * where each coarser pixel is the weighted mean of its children and its weight is min(1, sum of child weights),
 * so a few observed children saturate the parent. Pull goes back down, blending each pixel with the bilinearly
 * upsampled coarser (already filled) level by its own weight: known pixels stay as they are, holes receive a
 * smooth, edge-free extrapolation of their surroundings. Linear in the pixel count.
 */

interface Level { w: number; h: number; c: Float32Array[]; wt: Float32Array }

export function pushPullFill(
  channels: Float32Array[], weights: Float32Array, width: number, height: number, fallback: number[] = [],
): void {
  const C = channels.length;
  const levels: Level[] = [{ w: width, h: height, c: channels, wt: Float32Array.from(weights, (v) => (v > 1 ? 1 : v < 0 ? 0 : v)) }];

  // ---- push --------------------------------------------------------------------------------
  while (levels[levels.length - 1].w > 1 || levels[levels.length - 1].h > 1) {
    const f = levels[levels.length - 1];
    const w = Math.max(1, Math.ceil(f.w / 2)), h = Math.max(1, Math.ceil(f.h / 2));
    const c = Array.from({ length: C }, () => new Float32Array(w * h));
    const wt = new Float32Array(w * h);
    const acc = new Float64Array(C);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let sw = 0;
        acc.fill(0);
        for (let dy = 0; dy < 2; dy++) {
          const yy = 2 * y + dy;
          if (yy >= f.h) continue;
          for (let dx = 0; dx < 2; dx++) {
            const xx = 2 * x + dx;
            if (xx >= f.w) continue;
            const i = yy * f.w + xx;
            const ww = f.wt[i];
            if (ww <= 0) continue;
            sw += ww;
            for (let k = 0; k < C; k++) acc[k] += ww * f.c[k][i];
          }
        }
        const o = y * w + x;
        if (sw > 0) for (let k = 0; k < C; k++) c[k][o] = acc[k] / sw;
        wt[o] = sw > 1 ? 1 : sw;
      }
    }
    levels.push({ w, h, c, wt });
  }

  // ---- pull --------------------------------------------------------------------------------
  const top = levels[levels.length - 1];
  if (top.wt[0] <= 0) for (let k = 0; k < C; k++) top.c[k][0] = fallback[k] ?? 0;
  top.wt[0] = 1;
  for (let l = levels.length - 2; l >= 0; l--) {
    const f = levels[l], g = levels[l + 1];
    for (let y = 0; y < f.h; y++) {
      // Fine pixel centre in coarse pixel coordinates (centres at integer + 0.5).
      const gy = Math.min(g.h - 1, Math.max(0, (y + 0.5) / 2 - 0.5));
      const y0 = Math.floor(gy), y1 = Math.min(g.h - 1, y0 + 1), fy = gy - y0;
      for (let x = 0; x < f.w; x++) {
        const i = y * f.w + x;
        const a = f.wt[i];
        if (a >= 1) continue;
        const gx = Math.min(g.w - 1, Math.max(0, (x + 0.5) / 2 - 0.5));
        const x0 = Math.floor(gx), x1 = Math.min(g.w - 1, x0 + 1), fx = gx - x0;
        const i00 = y0 * g.w + x0, i01 = y0 * g.w + x1, i10 = y1 * g.w + x0, i11 = y1 * g.w + x1;
        for (let k = 0; k < C; k++) {
          const gc = g.c[k];
          const coarse = (gc[i00] * (1 - fx) + gc[i01] * fx) * (1 - fy) + (gc[i10] * (1 - fx) + gc[i11] * fx) * fy;
          f.c[k][i] = a * f.c[k][i] + (1 - a) * coarse;
        }
      }
    }
  }
}
