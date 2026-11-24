/**
 * UV <-> texel conversion for the baked face texture.
 * UVs follow the OBJ convention (v = 0 at the chin); texture row 0 is the TOP (v = 1).
 * Texel coordinates are continuous with integer values at texel CENTRES, i.e. texel (i, j)
 * is sampled at u = (i + 0.5) / width, v = 1 - (j + 0.5) / height (same as WebGL sampling).
 */

export function uvToTexel(u: number, v: number, width: number, height = width): { x: number; y: number } {
  return { x: u * width - 0.5, y: (1 - v) * height - 0.5 };
}

export function texelToUv(x: number, y: number, width: number, height = width): { u: number; v: number } {
  return { u: (x + 0.5) / width, v: 1 - (y + 0.5) / height };
}

/** UV-space radius -> texel radius (textures are square in practice; uses width). */
export function uvRadiusToTexels(radius: number, width: number): number {
  return radius * width;
}

export function texelRadiusToUv(radius: number, width: number): number {
  return radius / width;
}
