import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  parseCgfV16Binary,
  poolS5Symmetric,
  runCgfV16Direct,
  type CgfV16Meta,
} from './cgfV16Direct';

interface V16GoldenCase {
  sid: number;
  x12: number[];
  x_h1: number[];
  p_in: number[][];
  n_in: number[][];
  p_out: number[][];
  p_rgb0: number[][];
}

function flat(pts: number[][]): Float32Array {
  const out = new Float32Array(pts.length * 3);
  for (let i = 0; i < pts.length; i++) {
    out[i * 3] = pts[i][0];
    out[i * 3 + 1] = pts[i][1];
    out[i * 3 + 2] = pts[i][2];
  }
  return out;
}

function permutations<T>(arr: T[]): T[][] {
  if (arr.length <= 1) return [arr];
  const out: T[][] = [];
  for (let i = 0; i < arr.length; i++) {
    const rest = arr.slice(0, i).concat(arr.slice(i + 1));
    for (const p of permutations(rest)) out.push([arr[i], ...p]);
  }
  return out;
}

describe('cgfV16Direct (V16D <250 KB FP16 parity, S_5 120-perm, CRC32)', () => {
  const metaPath = resolve('public/models/cgf_v16_direct.meta.json');
  const binPath = resolve('public/models/cgf_v16_direct.bin');
  const fixPath = resolve('artifacts/cgf_v16_direct/v16_golden_20.json');

  it.skipIf(!existsSync(metaPath) || !existsSync(binPath) || !existsSync(fixPath))(
    'verifies CRC32, rejects corruption, matches PyTorch FP16 <1e-4 mm on 20 cases, hasRgb=0 exact, S_5 120-perm invariant, <15 ms/case',
    () => {
      const meta = JSON.parse(readFileSync(metaPath, 'utf-8')) as CgfV16Meta;
      const buf = readFileSync(binPath);
      const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
      expect(meta.binKb).toBeLessThan(250);
      expect(meta.dual_ref_flips).toBe('0/0/0');

      const w = parseCgfV16Binary(meta, ab);

      const bad = ab.slice(0);
      new Uint8Array(bad)[22] ^= 0xff;
      expect(() => parseCgfV16Binary(meta, bad)).toThrow(/CRC32 mismatch/);

      const fix = JSON.parse(readFileSync(fixPath, 'utf-8')) as { cases: V16GoldenCase[] };
      expect(fix.cases.length).toBe(20);

      let maxErrMm = 0;
      let maxRgb0ErrMm = 0;
      const t0 = performance.now();
      for (const c of fix.cases) {
        const pIn = flat(c.p_in);
        const nIn = flat(c.n_in);
        const pOut = runCgfV16Direct(pIn, nIn, c.x12, c.x_h1, true, w);
        const pRgb0 = runCgfV16Direct(pIn, nIn, c.x12, c.x_h1, false, w);
        const expOut = flat(c.p_out);
        const expRgb0 = flat(c.p_rgb0);
        for (let i = 0; i < pOut.length; i++) {
          maxErrMm = Math.max(maxErrMm, Math.abs(pOut[i] - expOut[i]) * 10);
          maxRgb0ErrMm = Math.max(maxRgb0ErrMm, Math.abs(pRgb0[i] - expRgb0[i]) * 10);
        }
      }
      const perCaseMs = (performance.now() - t0) / fix.cases.length;
      expect(maxErrMm).toBeLessThan(1e-4);
      expect(maxRgb0ErrMm).toBeLessThan(1e-4);
      expect(perCaseMs).toBeLessThan(15);

      // Verify exact S_5 120-permutation invariance on symmetric pooling
      const sample5 = [
        [0.12, -0.34, 0.56, 0.78, 0.9, 0.1, 0.2, 0.3, 0.4, 0.5],
        [0.21, -0.11, 0.42, 0.65, 0.81, 0.15, 0.25, 0.35, 0.45, 0.55],
        [0.09, -0.28, 0.61, 0.72, 0.88, 0.12, 0.22, 0.32, 0.42, 0.52],
        [0.18, -0.19, 0.48, 0.69, 0.84, 0.14, 0.24, 0.34, 0.44, 0.54],
        [0.15, -0.25, 0.53, 0.74, 0.86, 0.13, 0.23, 0.33, 0.43, 0.53],
      ];
      const refPool = poolS5Symmetric(sample5);
      let maxPermDrift = 0;
      for (const perm of permutations([0, 1, 2, 3, 4])) {
        const pooled = poolS5Symmetric(perm.map((idx) => sample5[idx]));
        for (let d = 0; d < pooled.length; d++) {
          maxPermDrift = Math.max(maxPermDrift, Math.abs(pooled[d] - refPool[d]));
        }
      }
      expect(maxPermDrift).toBeLessThan(1e-6);
    },
  );
});
