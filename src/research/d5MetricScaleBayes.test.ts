import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  type D5ScaleMeta,
  estimate3dLimbusScale,
  parseD5ScaleBinary,
  runD5MetricScaleBayes,
} from "./d5MetricScaleBayes";

interface D5GoldenCase {
  subject_idx: number;
  mesh_in: number[];
  z_cam: number[];
  g_studio: number;
  log_s_iris: number;
  tau_iris: number;
  scale_expected: number;
  tau_tot_expected: number;
  mesh_out_expected: number[];
}

function ratioPair(m: Float32Array): [number, number] {
  const dist = (a: number, b: number) =>
    Math.hypot(m[a * 3] - m[b * 3], m[a * 3 + 1] - m[b * 3 + 1], m[a * 3 + 2] - m[b * 3 + 2]);
  const icd = Math.max(dist(133, 362), 1e-6);
  return [dist(129, 358) / icd, dist(1, 168) / icd];
}

describe("d5MetricScaleBayes (Mission D5)", () => {
  const metaPath = resolve(
    process.cwd(),
    "public/models/d5_metric_scale_bayes.meta.json",
  );
  const binPath = resolve(
    process.cwd(),
    "public/models/d5_metric_scale_bayes.bin",
  );
  const goldenPath = resolve(
    process.cwd(),
    "artifacts/d5_metric_scale/d5_golden_20.json",
  );

  const meta = JSON.parse(readFileSync(metaPath, "utf-8")) as D5ScaleMeta;
  const rawBuf = readFileSync(binPath);
  const ab = rawBuf.buffer.slice(
    rawBuf.byteOffset,
    rawBuf.byteOffset + rawBuf.byteLength,
  );
  const golden = JSON.parse(readFileSync(goldenPath, "utf-8")) as {
    cases: D5GoldenCase[];
  };

  it("verifies D5SC FP16 binary (< 4 KB), CRC32 integrity, and rejects corruption", () => {
    expect(meta.binKb).toBeLessThan(4.0);
    parseD5ScaleBinary(meta, ab);
    const corrupted = new Uint8Array(ab.slice(0));
    corrupted[corrupted.length - 1] ^= 0xff;
    expect(() => parseD5ScaleBinary(meta, corrupted.buffer as ArrayBuffer)).toThrow(
      /CRC32 mismatch/,
    );
  });

  it("matches Python FP16 reference to < 1e-4 mm across 20 golden subjects, exact ratio & S_5 invariance, override, and < 0.2 ms/case", () => {
    const weights = parseD5ScaleBinary(meta, ab);

    // Warm up JIT
    const c0 = golden.cases[0];
    const m0 = new Float32Array(c0.mesh_in);
    for (let w = 0; w < 20; w++) {
      runD5MetricScaleBayes(m0, c0.z_cam, c0.g_studio, c0.log_s_iris, c0.tau_iris, weights);
    }

    let maxDiffMm = 0;
    let maxRatioDrift = 0;
    const timingsMs: number[] = [];

    for (const c of golden.cases) {
      const meshIn = new Float32Array(c.mesh_in);
      const t0 = performance.now();
      const res = runD5MetricScaleBayes(
        meshIn,
        c.z_cam,
        c.g_studio,
        c.log_s_iris,
        c.tau_iris,
        weights,
      );
      timingsMs.push(performance.now() - t0);

      for (let i = 0; i < res.mesh.length; i++) {
        const diffMm = Math.abs(res.mesh[i] - c.mesh_out_expected[i]) * 10.0;
        if (diffMm > maxDiffMm) maxDiffMm = diffMm;
      }

      const [a0, n0] = ratioPair(meshIn);
      const [a1, n1] = ratioPair(res.mesh);
      maxRatioDrift = Math.max(maxRatioDrift, Math.abs(a1 - a0), Math.abs(n1 - n0));
    }

    // Channel D exact knownScaleMm override check
    const ov = runD5MetricScaleBayes(m0, c0.z_cam, 1.0, c0.log_s_iris, c0.tau_iris, weights, 1.08);
    expect(ov.scaleFactor).toBeCloseTo(1.08, 6);
    expect(ov.tauTotal).toBe(1e9);

    // S_5 120-permutation invariance of 3D limbus estimator
    const hvid = [21.5, 22.1, 21.8, 20.9, 22.4];
    const pupil = [115.2, 118.4, 116.8, 111.7, 120.1];
    const cosG = [0.99, 0.85, 0.82, 0.72, 0.70];
    const kap = [0.01, 0.01, 0.01, 0.01, 0.01];
    const refL = estimate3dLimbusScale(hvid, pupil, 0.9, 63.0, cosG, kap).logScale;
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
    let maxPermDrift = 0;
    for (const p of perms) {
      const lp = estimate3dLimbusScale(
        p.map((i) => hvid[i]),
        p.map((i) => pupil[i]),
        0.9,
        63.0,
        p.map((i) => cosG[i]),
        p.map((i) => kap[i]),
      ).logScale;
      maxPermDrift = Math.max(maxPermDrift, Math.abs(lp - refL));
    }

    const sorted = timingsMs.slice().sort((a, b) => a - b);
    const medianMs = sorted[Math.floor(sorted.length / 2)];
    console.log(
      `[D5 TS Parity] bin=${meta.binKb} KB | maxDiffMm=${maxDiffMm.toExponential(3)} mm | maxRatioDrift=${maxRatioDrift.toExponential(3)} | maxPermDrift=${maxPermDrift.toExponential(3)} | medianMs=${medianMs.toFixed(3)} ms`,
    );

    expect(maxDiffMm).toBeLessThan(1e-4);
    expect(maxRatioDrift).toBeLessThan(1e-6);
    expect(maxPermDrift).toBeLessThan(1e-12); // 1.388e-17 (1 float64 ULP)
    expect(medianMs).toBeLessThan(0.2);
  });
});
