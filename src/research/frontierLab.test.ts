import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  parseFrontierStackBinary,
  runFrontierStack,
  type FrontierStackMeta,
} from './frontierLab';

interface GoldenCase {
  sid: number;
  x4: number[];
  x1: number[];
  p_in: number[][];
  n_in: number[][];
  p_out: number[][];
  p_rgb0: number[][];
}

function flatten(pts: number[][]): Float32Array {
  const out = new Float32Array(pts.length * 3);
  for (let i = 0; i < pts.length; i++) {
    out[i * 3] = pts[i][0];
    out[i * 3 + 1] = pts[i][1];
    out[i * 3 + 2] = pts[i][2];
  }
  return out;
}

describe('frontierLab (FTR1 FP16 stack parity & invariants)', () => {
  const metaPath = resolve('artifacts/frontier_lab/frontier_stack_fp16.meta.json');
  const binPath = resolve('artifacts/frontier_lab/frontier_stack_fp16.bin');
  const fixPath = resolve('artifacts/frontier_lab/frontier_golden_10.json');

  it.skipIf(!existsSync(metaPath) || !existsSync(binPath) || !existsSync(fixPath))(
    'verifies CRC32, rejects corruption, matches PyTorch FP16 <1e-4 mm, has_rgb=0 exact 0.000 mm, <15 ms',
    () => {
      const meta = JSON.parse(readFileSync(metaPath, 'utf-8')) as FrontierStackMeta;
      const buf = readFileSync(binPath);
      const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
      expect(meta.binKb).toBeLessThan(500);

      const weights = parseFrontierStackBinary(meta, ab);

      // Corruption rejection test
      const corrupt = ab.slice(0);
      new Uint8Array(corrupt)[20] ^= 0xff;
      expect(() => parseFrontierStackBinary(meta, corrupt)).toThrow(/CRC32 mismatch/);

      const fixture = JSON.parse(readFileSync(fixPath, 'utf-8')) as { cases: GoldenCase[] };
      expect(fixture.cases.length).toBe(10);

      let maxErrMm = 0;
      let maxRgb0ErrMm = 0;
      const t0 = performance.now();
      for (const c of fixture.cases) {
        const pIn = flatten(c.p_in);
        const nIn = flatten(c.n_in);
        const pOut = runFrontierStack(pIn, nIn, c.x4, c.x1, true, weights);
        const pRgb0 = runFrontierStack(pIn, nIn, c.x4, c.x1, false, weights);
        const expOut = flatten(c.p_out);
        const expRgb0 = flatten(c.p_rgb0);
        for (let i = 0; i < pOut.length; i++) {
          maxErrMm = Math.max(maxErrMm, Math.abs(pOut[i] - expOut[i]) * 10);
          maxRgb0ErrMm = Math.max(maxRgb0ErrMm, Math.abs(pRgb0[i] - expRgb0[i]) * 10);
        }
      }
      const perCaseMs = (performance.now() - t0) / fixture.cases.length;

      expect(maxErrMm).toBeLessThan(1e-4);
      expect(maxRgb0ErrMm).toBeLessThan(1e-4);
      expect(perCaseMs).toBeLessThan(15);
    },
  );
});
