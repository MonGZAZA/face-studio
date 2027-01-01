import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  type D4BiniMeta,
  parseD4BiniBinary,
  poolS5Symmetric,
  runD4DualFovBini,
} from "./d4DualFovBini";

interface D4GoldenCase {
  subject_idx: number;
  p_in: number[];
  n_in: number[];
  x_photo: number[];
  k_crease_val: number;
  out_rgb_expected: number[];
  out_norgb_expected: number[];
}

interface D4GoldenPayload {
  eu: number[];
  ev: number[];
  crease_idx: number[];
  cases: D4GoldenCase[];
}

describe("d4DualFovBini (Mission D4)", () => {
  const metaPath = resolve(
    process.cwd(),
    "public/models/d4_dualfov_bini.meta.json",
  );
  const binPath = resolve(
    process.cwd(),
    "public/models/d4_dualfov_bini.bin",
  );
  const goldenPath = resolve(
    process.cwd(),
    "artifacts/d4_dualfov_bini/d4_golden_20.json",
  );

  const meta = JSON.parse(readFileSync(metaPath, "utf-8")) as D4BiniMeta;
  const rawBuf = readFileSync(binPath);
  const ab = rawBuf.buffer.slice(
    rawBuf.byteOffset,
    rawBuf.byteOffset + rawBuf.byteLength,
  );
  const golden = JSON.parse(readFileSync(goldenPath, "utf-8")) as D4GoldenPayload;
  const eu = new Int32Array(golden.eu);
  const ev = new Int32Array(golden.ev);
  const creaseIdx = new Int32Array(golden.crease_idx);

  it("verifies D4BN FP16 binary (< 45 KB), CRC32 integrity, and rejects corruption", () => {
    expect(meta.binKb).toBeLessThan(45.0);
    const w = parseD4BiniBinary(meta, ab);
    expect(w.biniSteps).toBe(4);

    const corrupted = new Uint8Array(ab.slice(0));
    corrupted[corrupted.length - 1] ^= 0xff;
    expect(() => parseD4BiniBinary(meta, corrupted.buffer as ArrayBuffer)).toThrow(
      /CRC32 mismatch/,
    );
  });

  it("matches Python FP16 BiNI reference to < 1e-4 mm across 20 golden subjects, exact hasRgb=0 & S_5 invariance, and < 5.5 ms/case", () => {
    const weights = parseD4BiniBinary(meta, ab);

    // Warm up JIT
    const c0 = golden.cases[0];
    const p0 = new Float32Array(c0.p_in);
    const n0 = new Float32Array(c0.n_in);
    const x0 = new Float32Array(c0.x_photo);
    for (let w = 0; w < 10; w++) {
      runD4DualFovBini(p0, n0, x0, c0.k_crease_val, eu, ev, creaseIdx, true, weights);
    }

    let maxDiffRgbMm = 0;
    let maxDiffNoRgbMm = 0;
    const timingsMs: number[] = [];

    for (const c of golden.cases) {
      const pIn = new Float32Array(c.p_in);
      const nIn = new Float32Array(c.n_in);
      const xPh = new Float32Array(c.x_photo);

      const t0 = performance.now();
      const outRgb = runD4DualFovBini(pIn, nIn, xPh, c.k_crease_val, eu, ev, creaseIdx, true, weights);
      timingsMs.push(performance.now() - t0);

      const xPert = new Float32Array(xPh.length);
      for (let i = 0; i < xPh.length; i++) xPert[i] = xPh[i] + 99.0;
      const outNoRgb = runD4DualFovBini(pIn, nIn, xPert, 0.99, eu, ev, creaseIdx, false, weights);

      for (let i = 0; i < outRgb.length; i++) {
        const d1 = Math.abs(outRgb[i] - c.out_rgb_expected[i]) * 10.0;
        const d2 = Math.abs(outNoRgb[i] - c.out_norgb_expected[i]) * 10.0;
        if (d1 > maxDiffRgbMm) maxDiffRgbMm = d1;
        if (d2 > maxDiffNoRgbMm) maxDiffNoRgbMm = d2;
        // Exact 0.000000 mm hasRgb=false fallback
        expect(outNoRgb[i]).toBe(pIn[i]);
      }
    }

    // S_5 120-permutation invariance check
    const views = [
      [0.4, 1.2, -0.3],
      [-0.2, 0.8, 1.5],
      [1.1, -0.6, 0.2],
      [0.7, 0.3, -1.0],
      [-0.9, 1.4, 0.6],
    ];
    const refPool = poolS5Symmetric(views);
    const permute = (arr: number[][]): number[][][] => {
      if (arr.length <= 1) return [arr];
      const out: number[][][] = [];
      for (let i = 0; i < arr.length; i++) {
        const rest = arr.slice(0, i).concat(arr.slice(i + 1));
        for (const p of permute(rest)) out.push([arr[i], ...p]);
      }
      return out;
    };
    const perms = permute(views);
    expect(perms.length).toBe(120);
    let maxPermDrift = 0;
    for (const pv of perms) {
      const pooled = poolS5Symmetric(pv);
      for (let d = 0; d < pooled.length; d++) {
        const df = Math.abs(pooled[d] - refPool[d]);
        if (df > maxPermDrift) maxPermDrift = df;
      }
    }

    const sorted = timingsMs.slice().sort((a, b) => a - b);
    const medianMs = sorted[Math.floor(sorted.length / 2)];
    console.log(
      `[D4 TS Parity] bin=${meta.binKb} KB | maxDiffRgb=${maxDiffRgbMm.toExponential(3)} mm | maxDiffNoRgb=${maxDiffNoRgbMm.toExponential(3)} mm | maxPermDrift=${maxPermDrift.toExponential(3)} | medianMs=${medianMs.toFixed(3)} ms`,
    );

    expect(maxDiffRgbMm).toBeLessThan(1e-4);
    expect(maxDiffNoRgbMm).toBe(0);
    expect(maxPermDrift).toBeLessThan(1e-6);
    expect(medianMs).toBeLessThan(5.5);
  });
});
