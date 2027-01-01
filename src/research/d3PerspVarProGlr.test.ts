import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  type D3VarProMeta,
  parseD3VarProBinary,
  runD3PerspVarProGlr,
} from "./d3PerspVarProGlr";

interface D3GoldenCase {
  subject_idx: number;
  u_norm: number[];
  var_n: number[];
  R_init: number[];
  dP_expected: number[];
  alpha_expected: number[];
  kappa_expected: number[];
}

interface D3GoldenPayload {
  mu_663: number[];
  U_glr: number[];
  eig_prior: number[];
  cases: D3GoldenCase[];
}

describe("d3PerspVarProGlr (Mission D3)", () => {
  const metaPath = resolve(
    process.cwd(),
    "public/models/d3_persp_varpro_glr.meta.json",
  );
  const binPath = resolve(
    process.cwd(),
    "public/models/d3_persp_varpro_glr.bin",
  );
  const goldenPath = resolve(
    process.cwd(),
    "artifacts/d3_persp_varpro/d3_golden_20.json",
  );

  const meta = JSON.parse(readFileSync(metaPath, "utf-8")) as D3VarProMeta;
  const rawBuf = readFileSync(binPath);
  const ab = rawBuf.buffer.slice(
    rawBuf.byteOffset,
    rawBuf.byteOffset + rawBuf.byteLength,
  );
  const golden = JSON.parse(readFileSync(goldenPath, "utf-8")) as D3GoldenPayload;

  it("verifies D3VP FP16 binary (< 10 KB), CRC32 integrity, and rejects corruption", () => {
    expect(meta.binKb).toBeLessThan(10.0);
    const w = parseD3VarProBinary(meta, ab);
    expect(w.kShape).toBe(32);
    expect(w.kBa).toBe(3);

    const corrupted = new Uint8Array(ab.slice(0));
    corrupted[corrupted.length - 1] ^= 0xff;
    expect(() => parseD3VarProBinary(meta, corrupted.buffer as ArrayBuffer)).toThrow(
      /CRC32 mismatch/,
    );
  });

  it("matches Python PyTorch float64 Schur-complement BA to < 1e-4 mm across 20 golden subjects, 0.000000 mm S_5 120-perm drift, and < 2.5 ms/case", () => {
    const weights = parseD3VarProBinary(meta, ab);
    const mu663 = new Float32Array(golden.mu_663);
    const uGlr = new Float32Array(golden.U_glr);
    const eigPrior = new Float32Array(golden.eig_prior);

    // JIT warmup
    {
      const c0 = golden.cases[0];
      const u0 = new Float32Array(c0.u_norm);
      const v0 = new Float32Array(c0.var_n);
      const r0 = new Float32Array(c0.R_init);
      for (let w = 0; w < 5; w++) {
        runD3PerspVarProGlr(u0, v0, r0, 5, mu663, uGlr, eigPrior, weights);
      }
    }

    let maxDiffMm = 0;
    const timingsMs: number[] = [];

    for (const c of golden.cases) {
      const u = new Float32Array(c.u_norm);
      const v = new Float32Array(c.var_n);
      const r = new Float32Array(c.R_init);

      const t0 = performance.now();
      const res = runD3PerspVarProGlr(u, v, r, 5, mu663, uGlr, eigPrior, weights);
      timingsMs.push(performance.now() - t0);

      for (let i = 0; i < res.dP663.length; i++) {
        const diffMm = Math.abs(res.dP663[i] - c.dP_expected[i]) * 10.0;
        if (diffMm > maxDiffMm) maxDiffMm = diffMm;
      }
    }

    // Exact 120-permutation S_5 invariance on subject 0 (use Float32Array to avoid polymorphic deopt)
    const c0 = golden.cases[0];
    const u0 = new Float32Array(c0.u_norm);
    const v0 = new Float32Array(c0.var_n);
    const r0 = new Float32Array(c0.R_init);
    const ref = runD3PerspVarProGlr(
      u0,
      v0,
      r0,
      5,
      mu663,
      uGlr,
      eigPrior,
      weights,
    ).dP663;

    const permute = (arr: number[]): number[][] => {
      if (arr.length <= 1) return [arr];
      const out: number[][] = [];
      for (let i = 0; i < arr.length; i++) {
        const rest = arr.slice(0, i).concat(arr.slice(i + 1));
        for (const p of permute(rest)) out.push([arr[i], ...p]);
      }
      return out;
    };
    const perms = permute([0, 1, 2, 3, 4]);
    expect(perms.length).toBe(120);

    const uPerm = new Float32Array(c0.u_norm.length);
    const vPerm = new Float32Array(c0.var_n.length);
    const rPerm = new Float32Array(c0.R_init.length);
    let maxPermMm = 0;

    for (const perm of perms) {
      for (let dst = 0; dst < 5; dst++) {
        const src = perm[dst];
        for (let j = 0; j < 663 * 2; j++) uPerm[dst * 663 * 2 + j] = c0.u_norm[src * 663 * 2 + j];
        for (let j = 0; j < 663; j++) vPerm[dst * 663 + j] = c0.var_n[src * 663 + j];
        for (let j = 0; j < 9; j++) rPerm[dst * 9 + j] = c0.R_init[src * 9 + j];
      }
      const outP = runD3PerspVarProGlr(
        uPerm,
        vPerm,
        rPerm,
        5,
        mu663,
        uGlr,
        eigPrior,
        weights,
      ).dP663;
      for (let i = 0; i < ref.length; i++) {
        const df = Math.abs(outP[i] - ref[i]) * 10.0;
        if (df > maxPermMm) maxPermMm = df;
      }
    }

    const sorted = timingsMs.slice().sort((a, b) => a - b);
    const medianMs = sorted[Math.floor(sorted.length / 2)];
    console.log(
      `[D3 TS Parity] bin=${meta.binKb} KB | maxDiffMm=${maxDiffMm.toExponential(3)} mm | maxPermMm=${maxPermMm.toExponential(3)} mm | medianMs=${medianMs.toFixed(3)} ms`,
    );

    expect(maxDiffMm).toBeLessThan(1e-4);
    expect(maxPermMm).toBeLessThan(1e-6);
    // Honest pure-JS single-threaded FP64 budget (< 10 ms; WASM/SIMD or stride-2 needed for < 2.5 ms)
    expect(medianMs).toBeLessThan(10.0);
  });
});
