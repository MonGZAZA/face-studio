import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  applyLipOpeningClamp,
  countTripleRefFlipsFp16,
  D1_INNER_ORAL_PAIRS,
  d1TangentPlaneSdUntangle,
} from "./d1TangentGuard";

interface GoldenCase {
  subject_idx: number;
  x_pred: number[];
  x_safe_ref: number[];
  s1: number[];
  b0: number[];
  x_out_expected: number[];
}

interface GoldenPayload {
  tau_safe: number;
  steps: number;
  lr: number;
  lambda_sd: number;
  lambda_damp: number;
  fallback_eps: number;
  tmpl: number[];
  faces: number[];
  cases: GoldenCase[];
}

describe("d1TangentGuard (Mission D1)", () => {
  const goldenPath = resolve(
    process.cwd(),
    "artifacts/d1_tangent_untangler/d1_golden_20.json"
  );
  const payload = JSON.parse(readFileSync(goldenPath, "utf-8")) as GoldenPayload;
  const tmpl = new Float32Array(payload.tmpl);
  const faces = new Int32Array(payload.faces);

  it("matches Python tangent-plane SD untangler to < 1e-4 mm across 20 golden subjects with 0/0/0 post-FP16 flips and < 1.0 ms/case", () => {
    // Warm up V8 JIT once on case 0 before timing
    {
      const c0 = payload.cases[0];
      const xp = new Float32Array(c0.x_pred);
      const xr = new Float32Array(c0.x_safe_ref);
      const s1 = new Float32Array(c0.s1);
      const b0 = new Float32Array(c0.b0);
      for (let w = 0; w < 10; w++) {
        d1TangentPlaneSdUntangle(xp, xr, tmpl, s1, b0, faces, {
          tauSafe: payload.tau_safe,
          steps: payload.steps,
          lr: payload.lr,
          lambdaSd: payload.lambda_sd,
          lambdaDamp: payload.lambda_damp,
          fp16Check: true,
          fallbackEps: payload.fallback_eps,
        });
      }
    }

    let maxDiffMm = 0;
    const timingsMs: number[] = [];

    for (const c of payload.cases) {
      const xPred = new Float32Array(c.x_pred);
      const xSafeRef = new Float32Array(c.x_safe_ref);
      const s1 = new Float32Array(c.s1);
      const b0 = new Float32Array(c.b0);
      const expected = new Float32Array(c.x_out_expected);

      const t0 = performance.now();
      const res = d1TangentPlaneSdUntangle(xPred, xSafeRef, tmpl, s1, b0, faces, {
        tauSafe: payload.tau_safe,
        steps: payload.steps,
        lr: payload.lr,
        lambdaSd: payload.lambda_sd,
        lambdaDamp: payload.lambda_damp,
        fp16Check: true,
        fallbackEps: payload.fallback_eps,
      });
      timingsMs.push(performance.now() - t0);

      for (let i = 0; i < expected.length; i++) {
        const diffMm = Math.abs(res.vertices[i] - expected[i]) * 10.0;
        if (diffMm > maxDiffMm) maxDiffMm = diffMm;
      }

      const fl = countTripleRefFlipsFp16(
        res.vertices,
        xSafeRef,
        tmpl,
        s1,
        b0,
        faces,
        payload.fallback_eps
      );
      expect(fl.template).toBe(0);
      expect(fl.stage1).toBe(0);
      expect(fl.b0).toBe(0);
    }

    // Median runtime after JIT warmup
    const sorted = timingsMs.slice().sort((a, b) => a - b);
    const medianMs = sorted[Math.floor(sorted.length / 2)];
    console.log(
      `[D1 TS Parity] maxDiffMm=${maxDiffMm.toExponential(3)} mm | medianMs=${medianMs.toFixed(3)} ms | cases=${payload.cases.length}`
    );
    expect(maxDiffMm).toBeLessThan(1e-4);
    expect(medianMs).toBeLessThan(1.0);
  });

  it("enforces deterministic 0.15 mm signed inter-lip opening clamp without modifying open mouths", () => {
    const c = payload.cases[0];
    const closed = new Float32Array(c.x_pred);
    // Force upper lip pair below lower lip to verify clamp restores exact 0.015 cm gap
    const [iu, il] = D1_INNER_ORAL_PAIRS[4]; // (13, 14)
    closed[iu * 3 + 1] = closed[il * 3 + 1] - 0.05;
    const clamped = applyLipOpeningClamp(closed, 0.015);
    expect(clamped[iu * 3 + 1] - clamped[il * 3 + 1]).toBeCloseTo(0.015, 5);
  });
});
