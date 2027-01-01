import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  type D2AnatomicalMeta,
  parseD2AnatomicalBinary,
  poolS5Symmetric,
  runD2AnatomicalPrior,
} from "./d2AnatomicalPrior";

interface D2GoldenCase {
  subject_idx: number;
  p_in: number[];
  n_in: number[];
  x12: number[];
  x_h1: number[];
  out_rgb_expected: number[];
  out_norgb_expected: number[];
}

describe("d2AnatomicalPrior (Mission D2)", () => {
  const metaPath = resolve(
    process.cwd(),
    "public/models/d2_anatomical_prior.meta.json",
  );
  const binPath = resolve(
    process.cwd(),
    "public/models/d2_anatomical_prior.bin",
  );
  const goldenPath = resolve(
    process.cwd(),
    "artifacts/d2_anatomical_prior/d2_golden_20.json",
  );

  const meta = JSON.parse(readFileSync(metaPath, "utf-8")) as D2AnatomicalMeta;
  const rawBuf = readFileSync(binPath);
  const ab = rawBuf.buffer.slice(
    rawBuf.byteOffset,
    rawBuf.byteOffset + rawBuf.byteLength,
  );
  const golden = JSON.parse(readFileSync(goldenPath, "utf-8")) as {
    cases: D2GoldenCase[];
  };

  it("verifies D2AP FP16 binary size (<100 KB), CRC32 integrity, and rejects corruption", () => {
    expect(meta.binKb).toBeLessThan(100.0);
    const weights = parseD2AnatomicalBinary(meta, ab);
    expect(weights.kGlob).toBe(32);
    expect(weights.regional.length).toBe(4);

    // Flip one payload byte and assert CRC32 rejection
    const corrupted = new Uint8Array(ab.slice(0));
    corrupted[corrupted.length - 1] ^= 0xff;
    expect(() => parseD2AnatomicalBinary(meta, corrupted.buffer as ArrayBuffer)).toThrow(
      /CRC32 mismatch/,
    );
  });

  it("matches Python FP16 reference to < 1e-4 mm across 20 golden subjects (RGB & no-RGB), exact S_5 invariance, and < 2.0 ms/case", () => {
    const weights = parseD2AnatomicalBinary(meta, ab);

    // Warm up JIT
    const c0 = golden.cases[0];
    const p0 = new Float32Array(c0.p_in);
    const n0 = new Float32Array(c0.n_in);
    for (let w = 0; w < 10; w++) {
      runD2AnatomicalPrior(p0, n0, c0.x12, c0.x_h1, true, weights);
    }

    let maxDiffRgbMm = 0;
    let maxDiffNoRgbMm = 0;
    const timingsMs: number[] = [];

    for (const c of golden.cases) {
      const pIn = new Float32Array(c.p_in);
      const nIn = new Float32Array(c.n_in);

      const t0 = performance.now();
      const outRgb = runD2AnatomicalPrior(pIn, nIn, c.x12, c.x_h1, true, weights);
      timingsMs.push(performance.now() - t0);

      const outNoRgb = runD2AnatomicalPrior(pIn, nIn, c.x12, c.x_h1, false, weights);
      const outNoRgbPerturbed = runD2AnatomicalPrior(
        pIn,
        nIn,
        c.x12,
        c.x_h1.map((v) => v + 99.0),
        false,
        weights,
      );

      for (let i = 0; i < outRgb.length; i++) {
        const d1 = Math.abs(outRgb[i] - c.out_rgb_expected[i]) * 10.0;
        const d2 = Math.abs(outNoRgb[i] - c.out_norgb_expected[i]) * 10.0;
        if (d1 > maxDiffRgbMm) maxDiffRgbMm = d1;
        if (d2 > maxDiffNoRgbMm) maxDiffNoRgbMm = d2;
        // Exact 0.000000 mm hasRgb=false invariance against arbitrary H1 perturbation
        expect(outNoRgb[i]).toBe(outNoRgbPerturbed[i]);
      }
    }

    // Verify S_5 permutation invariance on 120 permutations (all 5!)
    const views = [
      [1.2, -0.4, 3.1],
      [0.8, 0.2, 2.7],
      [-0.5, 1.1, 3.9],
      [1.9, -0.9, 2.1],
      [0.1, 0.5, 3.4],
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
      `[D2 TS Parity] bin=${meta.binKb} KB | maxDiffRgb=${maxDiffRgbMm.toExponential(3)} mm | maxDiffNoRgb=${maxDiffNoRgbMm.toExponential(3)} mm | maxPermDrift=${maxPermDrift.toExponential(3)} | medianMs=${medianMs.toFixed(3)} ms`,
    );

    expect(maxDiffRgbMm).toBeLessThan(1e-4);
    expect(maxDiffNoRgbMm).toBeLessThan(1e-4);
    expect(maxPermDrift).toBeLessThan(1e-6);
    expect(medianMs).toBeLessThan(2.0);
  });
});
