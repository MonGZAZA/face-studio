/** Synthetic expressions applied to a neutral model (cm), for tests: the jaw opening, a smile and raised brows. Test support, not shipped. */
import { LM } from '../core/landmarks';

const sstep = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

export function openMouth(pos: Float32Array, cm: number): Float32Array {
  const out = new Float32Array(pos), yMouth = (pos[LM.upperLipInner * 3 + 1] + pos[LM.lowerLipInner * 3 + 1]) / 2;
  for (let i = 0; i < 468; i++) {
    const y = pos[i * 3 + 1], x = pos[i * 3];
    const w = sstep(yMouth + 0.1, yMouth - 0.3, y) * Math.exp(-(x * x) / (2 * 7 * 7)); // lower lip and everything below follow the jaw fully
    out[i * 3 + 1] -= cm * w; out[i * 3 + 2] -= 0.25 * cm * w;
  }
  return out;
}

function bump(pos: Float32Array, centre: number, sigma: number, d: [number, number, number]): void {
  const cx = pos[centre * 3], cy = pos[centre * 3 + 1], cz = pos[centre * 3 + 2];
  for (let i = 0; i < 468; i++) {
    const r2 = (pos[i * 3] - cx) ** 2 + (pos[i * 3 + 1] - cy) ** 2 + (pos[i * 3 + 2] - cz) ** 2;
    const w = Math.exp(-r2 / (2 * sigma * sigma));
    pos[i * 3] += d[0] * w; pos[i * 3 + 1] += d[1] * w; pos[i * 3 + 2] += d[2] * w;
  }
}
const mirrorX = (d: [number, number, number]): [number, number, number] => [-d[0], d[1], d[2]];

export function smile(pos: Float32Array): Float32Array {
  const o = new Float32Array(pos);
  bump(o, LM.mouthCornerLeft, 1.6, [0.7, 0.6, 0.1]); bump(o, LM.mouthCornerRight, 1.6, mirrorX([0.7, 0.6, 0.1]));
  bump(o, LM.cheekLeft, 2.2, [0.2, 0.5, 0.3]); bump(o, LM.cheekRight, 2.2, mirrorX([0.2, 0.5, 0.3]));
  return o;
}

export function browRaise(pos: Float32Array): Float32Array {
  const o = new Float32Array(pos);
  bump(o, 8, 1.4, [0, 0.55, 0.15]); bump(o, 168, 1.0, [0, 0.4, 0.1]); bump(o, 193, 1.4, [0.15, 0.5, 0.1]); bump(o, 417, 1.4, [-0.15, 0.5, 0.1]);
  return o;
}
