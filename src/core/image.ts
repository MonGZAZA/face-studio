/** Plain RGBA pixel buffer. Pure data so pixel algorithms run in Node tests. Row-major, top row first. */
export interface RGBAImage {
  width: number;
  height: number;
  data: Uint8ClampedArray; // length = width * height * 4
}

export function createImage(width: number, height: number, fill?: [number, number, number, number]): RGBAImage {
  const data = new Uint8ClampedArray(width * height * 4);
  if (fill) {
    for (let i = 0; i < data.length; i += 4) {
      data[i] = fill[0]; data[i + 1] = fill[1]; data[i + 2] = fill[2]; data[i + 3] = fill[3];
    }
  }
  return { width, height, data };
}

export function cloneImage(img: RGBAImage): RGBAImage {
  return { width: img.width, height: img.height, data: new Uint8ClampedArray(img.data) };
}

/** Separable Gaussian blur of one float channel. Edge-clamped. Returns a new array. */
export function blurChannel(src: Float32Array, width: number, height: number, sigma: number): Float32Array {
  if (sigma <= 0) return new Float32Array(src);
  const r = Math.max(1, Math.ceil(sigma * 3));
  const k = new Float32Array(2 * r + 1);
  let sum = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)); sum += k[i + r]; }
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  const tmp = new Float32Array(src.length);
  const out = new Float32Array(src.length);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) {
        const xx = x + i < 0 ? 0 : x + i >= width ? width - 1 : x + i;
        acc += src[row + xx] * k[i + r];
      }
      tmp[row + x] = acc;
    }
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) {
        const yy = y + i < 0 ? 0 : y + i >= height ? height - 1 : y + i;
        acc += tmp[yy * width + x] * k[i + r];
      }
      out[y * width + x] = acc;
    }
  }
  return out;
}

/** Split RGBA into three Float32 channels (0..255). */
export function toChannels(img: RGBAImage): [Float32Array, Float32Array, Float32Array] {
  const n = img.width * img.height;
  const r = new Float32Array(n), g = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) { r[i] = img.data[i * 4]; g[i] = img.data[i * 4 + 1]; b[i] = img.data[i * 4 + 2]; }
  return [r, g, b];
}

// ---- Browser-only helpers (never call from Node tests) ---------------------

export function toCanvas(img: RGBAImage, canvas?: HTMLCanvasElement): HTMLCanvasElement {
  const c = canvas ?? document.createElement('canvas');
  if (c.width !== img.width) c.width = img.width;
  if (c.height !== img.height) c.height = img.height;
  c.getContext('2d')!.putImageData(new ImageData(new Uint8ClampedArray(img.data), img.width, img.height), 0, 0);
  return c;
}

/** Draw any image source into an RGBAImage, optionally scaled down to maxSide and/or mirrored horizontally. */
export function fromSource(
  src: CanvasImageSource, srcW: number, srcH: number,
  opts: { maxSide?: number; mirror?: boolean } = {},
): RGBAImage {
  const s = opts.maxSide ? Math.min(1, opts.maxSide / Math.max(srcW, srcH)) : 1;
  const w = Math.round(srcW * s), h = Math.round(srcH * s);
  // One scratch canvas reused across calls (a scan grabs a 1080p frame several times a second: a new canvas each time is
  // a GC and readback-surface churn on phones). getImageData copies, so the returned pixels never alias it.
  scratch ??= document.createElement('canvas');
  if (scratch.width !== w) scratch.width = w;
  if (scratch.height !== h) scratch.height = h;
  const ctx = (scratchCtx ??= scratch.getContext('2d', { willReadFrequently: true })!);
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (opts.mirror) { ctx.translate(w, 0); ctx.scale(-1, 1); }
  ctx.drawImage(src, 0, 0, w, h);
  const d = ctx.getImageData(0, 0, w, h);
  return { width: w, height: h, data: d.data };
}
let scratch: HTMLCanvasElement | null = null;
let scratchCtx: CanvasRenderingContext2D | null = null;
