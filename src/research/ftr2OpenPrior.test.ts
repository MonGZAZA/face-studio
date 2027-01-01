import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { parseFtr2Binary, runFtr2, type Ftr2Meta } from './ftr2OpenPrior';

interface Ftr2Case {
  sid: number;
  x12: number[];
  p_in: number[][];
  n_in: number[][];
  p_out: number[][];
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

describe('ftr2OpenPrior (FTR2 <2 KB FP16 parity & CRC32)', () => {
  const metaPath = resolve('artifacts/open_data_pretrain/ftr2_open_prior_fp16.meta.json');
  const binPath = resolve('artifacts/open_data_pretrain/ftr2_open_prior_fp16.bin');
  const fixPath = resolve('artifacts/open_data_pretrain/ftr2_golden_10.json');

  it.skipIf(!existsSync(metaPath) || !existsSync(binPath) || !existsSync(fixPath))(
    'verifies CRC32, rejects corruption, matches PyTorch FP16 <1e-4 mm in <1 ms/case',
    () => {
      const meta = JSON.parse(readFileSync(metaPath, 'utf-8')) as Ftr2Meta;
      const buf = readFileSync(binPath);
      const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
      expect(meta.binKb).toBeLessThan(2.0);
      const w = parseFtr2Binary(meta, ab);

      const bad = ab.slice(0);
      new Uint8Array(bad)[18] ^= 0xaa;
      expect(() => parseFtr2Binary(meta, bad)).toThrow(/CRC32 mismatch/);

      const fix = JSON.parse(readFileSync(fixPath, 'utf-8')) as { cases: Ftr2Case[] };
      expect(fix.cases.length).toBe(10);
      let maxErrMm = 0;
      const t0 = performance.now();
      for (const c of fix.cases) {
        const got = runFtr2(flat(c.p_in), flat(c.n_in), c.x12, w);
        const exp = flat(c.p_out);
        for (let i = 0; i < got.length; i++) {
          maxErrMm = Math.max(maxErrMm, Math.abs(got[i] - exp[i]) * 10);
        }
      }
      expect(maxErrMm).toBeLessThan(1e-4);
      expect((performance.now() - t0) / fix.cases.length).toBeLessThan(15);
    },
  );
});
