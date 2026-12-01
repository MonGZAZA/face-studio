/**
 * Live skin retouch: the studio's Smooth and Even tone sliders, shown on the live face the way a beauty
 * camera does it: an edge-preserving blur and a colour-evening step in the shader, restricted to skin
 * (eyes, brows and lips stay crisp) and capped so skin never turns plastic. The studio's own retouch
 * (blemish removal, pores) is a texture edit that cannot be laid onto a moving face pixel for pixel, so
 * only these two global, low-risk controls are mirrored live.
 */

export interface LiveSkinAmounts {
  /** 0..1 edge-preserving smoothing mixed over skin. */
  smooth: number;
  /** 0..1 pull of local colour toward the surrounding average (keeps brightness detail). */
  tone: number;
}

/** Maps the slider values (0..1) and the current compare strength (0 while holding "before") to what the shader mixes. */
export function liveSkinAmounts(skin: { smooth?: number; evenTone?: number } | undefined, strength = 1): LiveSkinAmounts {
  const clamp01 = (v: number | undefined) => Math.min(1, Math.max(0, Number.isFinite(v as number) ? (v as number) : 0));
  const k = clamp01(strength);
  // Caps: full smoothing keeps 25% of the skin's own texture, full tone only evens out 70%.
  return { smooth: 0.75 * clamp01(skin?.smooth) * k, tone: 0.7 * clamp01(skin?.evenTone) * k };
}

/** Filter radius in image px for a face this wide: ~1.2% of the face width, at least 1.5 px. */
export function skinRadiusPx(faceWidthPx: number): number {
  return Math.max(1.5, 0.012 * faceWidthPx);
}
