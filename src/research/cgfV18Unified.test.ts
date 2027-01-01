import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import {
  createV18Scratch,
  parseV18UnifiedBinary,
  runCgfV18Unified,
  type V18OrificeRow,
  type V18Topology,
  type V18UnifiedMeta,
} from './cgfV18Unified';
import { countTripleRefFlipsFp16 } from './d1TangentGuard';

interface GoldenCase {
  subject_idx: number;
  s2a_c: number[];
  s2b_c: number[];
  s2c_c: number[];
  safe_ref: number[];
  feasible_ref: number[];
  s1_ref: number[];
  b0_ref: number[];
  x_feat_19: number[];
  x_photo_70: number[];
  k_crease_val: number;
  z_cam_8: number[];
  log_s_iris: number;
  tau_iris: number;
  out_rgb_pre_d1: number[];
  out_norgb_pre_d1: number[];
  scale_rgb: number;
  scale_norgb: number;
  q90_hw_rgb: number;
  q90_hw_norgb: number;
}

interface GoldenFile {
  eu: number[];
  ev: number[];
  faces: number[][];
  tmpl: number[];
  orifice_rows: V18OrificeRow[];
  cases: GoldenCase[];
}

function loadArtifacts() {
  const root = path.resolve(__dirname, '../..');
  const meta = JSON.parse(
    fs.readFileSync(path.join(root, 'public/models/cgf_v18_unified.meta.json'), 'utf8'),
  ) as V18UnifiedMeta;
  const rawBuf = fs.readFileSync(path.join(root, 'public/models/cgf_v18_unified.bin'));
  const ab = rawBuf.buffer.slice(rawBuf.byteOffset, rawBuf.byteOffset + rawBuf.byteLength);
  const golden = JSON.parse(
    fs.readFileSync(path.join(root, 'artifacts/cgf_v18_unified/v18_golden_20.json'), 'utf8'),
  ) as GoldenFile;
  return { meta, ab, golden };
}

function maxDiffMm(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]) * 10.0;
    if (d > m) m = d;
  }
  return m;
}

describe('CGF-Net v18-Unified (V18U)', () => {
  it('verifies binary size < 150 KB and rejects CRC32 corruption', () => {
    const { meta, ab } = loadArtifacts();
    expect(meta.binKb).toBeLessThan(150);
    expect(parseV18UnifiedBinary(meta, ab).dFeat).toBe(19);

    const bad = new Uint8Array(ab.slice(0));
    bad[bad.length - 1] ^= 0xff;
    expect(() => parseV18UnifiedBinary(meta, bad.buffer as ArrayBuffer)).toThrow(/CRC32/);
  });

  it('matches Golden-20 (< 1e-4 mm), hasRgb=0 invariance, knownScale override, 0/0/0 flips, and latency < 15 ms', () => {
    const { meta, ab, golden } = loadArtifacts();
    const w = parseV18UnifiedBinary(meta, ab);
    const flatFaces = new Int32Array(golden.faces.length * 3);
    for (let i = 0; i < golden.faces.length; i++) {
      flatFaces[i * 3] = golden.faces[i][0];
      flatFaces[i * 3 + 1] = golden.faces[i][1];
      flatFaces[i * 3 + 2] = golden.faces[i][2];
    }
    const topo: V18Topology = {
      faces: flatFaces,
      tmpl: Float32Array.from(golden.tmpl),
      eu: Int32Array.from(golden.eu),
      ev: Int32Array.from(golden.ev),
      orificeRows: golden.orifice_rows,
    };
    const scratch = createV18Scratch(topo.eu.length);

    let maxRgbMm = 0;
    let maxNoRgbMm = 0;
    let maxScaleErr = 0;
    let maxQ90Err = 0;
    let maxNoRgbPerturbMm = 0;
    let totFlipT = 0;
    let totFlipS = 0;
    let totFlipB = 0;
    const times: number[] = [];

    // Warmup
    const c0 = golden.cases[0];
    runCgfV18Unified(w, topo, {
      s2aC: Float32Array.from(c0.s2a_c),
      s2bC: Float32Array.from(c0.s2b_c),
      s2cC: Float32Array.from(c0.s2c_c),
      safeRef: Float32Array.from(c0.safe_ref),
      s1Ref: Float32Array.from(c0.s1_ref),
      b0Ref: Float32Array.from(c0.b0_ref),
      xFeat19: c0.x_feat_19,
      xPhoto70: c0.x_photo_70,
      kCreaseVal: c0.k_crease_val,
      zCam8: c0.z_cam_8,
      logSIris: c0.log_s_iris,
      tauIris: c0.tau_iris,
      hasRgb: true,
    }, scratch);

    for (const c of golden.cases) {
      const s2a = Float32Array.from(c.s2a_c);
      const s2b = Float32Array.from(c.s2b_c);
      const s2c = Float32Array.from(c.s2c_c);
      const safeRef = Float32Array.from(c.safe_ref);
      const s1Ref = Float32Array.from(c.s1_ref);
      const b0Ref = Float32Array.from(c.b0_ref);

      const t0 = performance.now();
      const outRgb = runCgfV18Unified(w, topo, {
        s2aC: s2a, s2bC: s2b, s2cC: s2c, safeRef, s1Ref, b0Ref,
        xFeat19: c.x_feat_19, xPhoto70: c.x_photo_70, kCreaseVal: c.k_crease_val,
        zCam8: c.z_cam_8, logSIris: c.log_s_iris, tauIris: c.tau_iris, hasRgb: true,
      }, scratch);
      times.push(performance.now() - t0);

      maxRgbMm = Math.max(maxRgbMm, maxDiffMm(outRgb.preD1Mesh, c.out_rgb_pre_d1));
      maxScaleErr = Math.max(maxScaleErr, Math.abs(outRgb.scaleFactor - c.scale_rgb));
      maxQ90Err = Math.max(maxQ90Err, Math.abs(outRgb.q90HalfWidthLogS - c.q90_hw_rgb));

      const fl = countTripleRefFlipsFp16(
        outRgb.mesh, Float32Array.from(c.feasible_ref), topo.tmpl, s1Ref, b0Ref, topo.faces,
      );
      totFlipT += fl.template;
      totFlipS += fl.stage1;
      totFlipB += fl.b0;

      const outNoRgb = runCgfV18Unified(w, topo, {
        s2aC: s2a, s2bC: s2b, s2cC: s2c, safeRef, s1Ref, b0Ref,
        xFeat19: c.x_feat_19, xPhoto70: c.x_photo_70, kCreaseVal: c.k_crease_val,
        zCam8: c.z_cam_8, logSIris: c.log_s_iris, tauIris: c.tau_iris, hasRgb: false,
      }, scratch);
      maxNoRgbMm = Math.max(maxNoRgbMm, maxDiffMm(outNoRgb.preD1Mesh, c.out_norgb_pre_d1));

      const perturbed = c.x_photo_70.map((x) => x + 99.0);
      const outPert = runCgfV18Unified(w, topo, {
        s2aC: s2a, s2bC: s2b, s2cC: s2c, safeRef, s1Ref, b0Ref,
        xFeat19: c.x_feat_19, xPhoto70: perturbed, kCreaseVal: 0.99,
        zCam8: c.z_cam_8, logSIris: c.log_s_iris, tauIris: c.tau_iris, hasRgb: false,
      }, scratch);
      maxNoRgbPerturbMm = Math.max(maxNoRgbPerturbMm, maxDiffMm(outPert.mesh, outNoRgb.mesh));

      // Exact knownScaleFactor override test on first case
      if (c === c0) {
        const ov = runCgfV18Unified(w, topo, {
          s2aC: s2a, s2bC: s2b, s2cC: s2c, safeRef, s1Ref, b0Ref,
          xFeat19: c.x_feat_19, xPhoto70: c.x_photo_70, kCreaseVal: c.k_crease_val,
          zCam8: c.z_cam_8, logSIris: c.log_s_iris, tauIris: c.tau_iris,
          hasRgb: true, knownScaleFactor: 1.12345, applyD1Final: false,
        }, scratch);
        expect(Math.abs(ov.scaleFactor - 1.12345)).toBeLessThan(1e-6);
      }
    }

    times.sort((a, b) => a - b);
    const medianMs = times[Math.floor(times.length / 2)];
    console.log(
      `[CGF-V18U TS] bin=${meta.binKb}KB maxRgb=${maxRgbMm.toExponential(3)}mm ` +
      `maxNoRgb=${maxNoRgbMm.toExponential(3)}mm maxPert=${maxNoRgbPerturbMm.toExponential(3)}mm ` +
      `maxScaleErr=${maxScaleErr.toExponential(2)} maxQ90Err=${maxQ90Err.toExponential(2)} ` +
      `flips=${totFlipT}/${totFlipS}/${totFlipB} medianMs=${medianMs.toFixed(3)}ms`,
    );

    expect(maxRgbMm).toBeLessThan(1e-4);
    expect(maxNoRgbMm).toBeLessThan(1e-4);
    expect(maxNoRgbPerturbMm).toBe(0);
    expect(maxScaleErr).toBeLessThan(1e-5);
    expect(maxQ90Err).toBeLessThan(1e-5);
    expect(totFlipT).toBe(0);
    expect(totFlipS).toBe(0);
    expect(totFlipB).toBe(0);
    expect(medianMs).toBeLessThan(15.0);
  });
});
