import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  type D6KelvinletMeta,
  parseD6KelvinletBinary,
  runD6NasalKelvinlet,
} from "./d6NasalKelvinlet";

interface D6GoldenCase {
  subject_idx: number;
  p_in: number[];
  x_geo: number[];
  x_rgb: number[];
  out_rgb_expected: number[];
  out_norgb_expected: number[];
}

interface D6GoldenPayload {
  tmpl: number[];
  cases: D6GoldenCase[];
}

describe("d6NasalKelvinlet (Mission D6)", () => {
  const metaPath = resolve(
    process.cwd(),
    "public/models/d6_nasal_kelvinlet.meta.json",
  );
  const binPath = resolve(
    process.cwd(),
    "public/models/d6_nasal_kelvinlet.bin",
  );
  const goldenPath = resolve(
    process.cwd(),
    "artifacts/d6_nasal_kelvinlets/d6_golden_20.json",
  );

  const meta = JSON.parse(readFileSync(metaPath, "utf-8")) as D6KelvinletMeta;
  const rawBuf = readFileSync(binPath);
  const ab = rawBuf.buffer.slice(
    rawBuf.byteOffset,
    rawBuf.byteOffset + rawBuf.byteLength,
  );
  const golden = JSON.parse(readFileSync(goldenPath, "utf-8")) as D6GoldenPayload;
  const tmpl = new Float32Array(golden.tmpl);

  it("verifies D6KV FP16 binary (< 12 KB), CRC32 integrity, and rejects corruption", () => {
    expect(meta.binKb).toBeLessThan(12.0);
    const w = parseD6KelvinletBinary(meta, ab);
    expect(w.anchorIdx.length).toBe(9);

    const corrupted = new Uint8Array(ab.slice(0));
    corrupted[corrupted.length - 1] ^= 0xff;
    expect(() => parseD6KelvinletBinary(meta, corrupted.buffer as ArrayBuffer)).toThrow(
      /CRC32 mismatch/,
    );
  });

  it("matches Python FP16 Kelvinlet reference to < 1e-4 mm across 20 golden subjects, exact 32 mm support, hasRgb=0 invariance, and < 0.6 ms/case", () => {
    const weights = parseD6KelvinletBinary(meta, ab);

    // Precompute vertices outside 32 mm radius from nasal anchor centroid
    let cx = 0, cy = 0, cz = 0;
    for (let a = 0; a < weights.anchorIdx.length; a++) {
      const i3 = weights.anchorIdx[a] * 3;
      cx += tmpl[i3];
      cy += tmpl[i3 + 1];
      cz += tmpl[i3 + 2];
    }
    cx /= weights.anchorIdx.length;
    cy /= weights.anchorIdx.length;
    cz /= weights.anchorIdx.length;
    const outsideVerts: number[] = [];
    for (let v = 0; v < 468; v++) {
      const v3 = v * 3;
      const d = Math.hypot(tmpl[v3] - cx, tmpl[v3 + 1] - cy, tmpl[v3 + 2] - cz);
      if (d >= weights.winOuterCm) outsideVerts.push(v);
    }
    expect(outsideVerts.length).toBeGreaterThan(200);

    // JIT warmup
    const c0 = golden.cases[0];
    const p0 = new Float32Array(c0.p_in);
    for (let w = 0; w < 10; w++) {
      runD6NasalKelvinlet(p0, tmpl, c0.x_geo, c0.x_rgb, true, weights);
    }

    let maxDiffRgbMm = 0;
    let maxDiffNoRgbMm = 0;
    let maxOutsideMm = 0;
    const timingsMs: number[] = [];

    for (const c of golden.cases) {
      const pIn = new Float32Array(c.p_in);
      const t0 = performance.now();
      const outRgb = runD6NasalKelvinlet(pIn, tmpl, c.x_geo, c.x_rgb, true, weights);
      timingsMs.push(performance.now() - t0);

      const outNoRgb = runD6NasalKelvinlet(pIn, tmpl, c.x_geo, c.x_rgb, false, weights);
      const outNoRgbPert = runD6NasalKelvinlet(
        pIn,
        tmpl,
        c.x_geo,
        c.x_rgb.map((v) => v + 99.0),
        false,
        weights,
      );

      for (let i = 0; i < outRgb.length; i++) {
        const d1 = Math.abs(outRgb[i] - c.out_rgb_expected[i]) * 10.0;
        const d2 = Math.abs(outNoRgb[i] - c.out_norgb_expected[i]) * 10.0;
        if (d1 > maxDiffRgbMm) maxDiffRgbMm = d1;
        if (d2 > maxDiffNoRgbMm) maxDiffNoRgbMm = d2;
        expect(outNoRgb[i]).toBe(outNoRgbPert[i]);
      }

      for (const v of outsideVerts) {
        const v3 = v * 3;
        maxOutsideMm = Math.max(
          maxOutsideMm,
          Math.abs(outRgb[v3] - pIn[v3]) * 10.0,
          Math.abs(outRgb[v3 + 1] - pIn[v3 + 1]) * 10.0,
          Math.abs(outRgb[v3 + 2] - pIn[v3 + 2]) * 10.0,
        );
      }
    }

    const sorted = timingsMs.slice().sort((a, b) => a - b);
    const medianMs = sorted[Math.floor(sorted.length / 2)];
    console.log(
      `[D6 TS Parity] bin=${meta.binKb} KB | maxDiffRgb=${maxDiffRgbMm.toExponential(3)} mm | maxDiffNoRgb=${maxDiffNoRgbMm.toExponential(3)} mm | maxOutside32mm=${maxOutsideMm.toExponential(3)} mm | medianMs=${medianMs.toFixed(3)} ms`,
    );

    expect(maxDiffRgbMm).toBeLessThan(1e-4);
    expect(maxDiffNoRgbMm).toBeLessThan(1e-4);
    expect(maxOutsideMm).toBe(0);
    expect(medianMs).toBeLessThan(0.6);
  });
});
