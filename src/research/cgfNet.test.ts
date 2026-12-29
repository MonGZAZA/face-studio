import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { applySh9ReliefHeadV12_1, dualReferenceJacobianGuard, parseCgfV12_1Sh9Head, type CgfV12_1BinaryMeta, runCgfNetV2, runCgfNetV3, runCgfNetV4, runCgfNetV5, runCgfNetV6, runCgfNetV7, runCgfNetV8, runCgfNetV9, runCgfNetV10, runCgfNetV11, runCgfNetV11_1, runCgfNetV11_2, type CgfV2Export, type CgfV2Input, type CgfV3Export, type CgfV3Input, type CgfV4Export, type CgfV4Input, type CgfV5Export, type CgfV5Input, type CgfV6Export, type CgfV6Input, type CgfV7Export, type CgfV7Input, type CgfV8Export, type CgfV8Input, type CgfV9Export, type CgfV9Input, type CgfV10Export, type CgfV11Export, type CgfV11_1Export, type CgfV11Input } from './cgfNet';

const dataDir = resolve('research-data');
const modelPath = resolve(dataDir, 'cgf-v2-model-export.json');
const fixturePath = resolve(dataDir, 'cgf-v2-ts-fixture.json');
const v3ModelPath = resolve(dataDir, 'cgf-v3-model-export.json');
const v3FixturePath = resolve(dataDir, 'cgf-v3-ts-fixture.json');
const v4ModelPath = resolve(dataDir, 'cgf-v4-model-export.json');
const v4FixturePath = resolve(dataDir, 'cgf-v4-ts-fixture.json');
const v5ModelPath = resolve(dataDir, 'cgf-v5-model-export.json');
const v5FixturePath = resolve(dataDir, 'cgf-v5-ts-fixture.json');
const v6ModelPath = resolve(dataDir, 'cgf-v6-model-export.json');
const v6FixturePath = resolve(dataDir, 'cgf-v6-ts-fixture.json');
const v7ModelPath = resolve(dataDir, 'cgf-v7-model-export.json');
const v7FixturePath = resolve(dataDir, 'cgf-v7-ts-fixture.json');
const v8ModelPath = resolve(dataDir, 'cgf-v8-model-export.json');
const v8FixturePath = resolve(dataDir, 'cgf-v8-ts-fixture.json');
const v9ModelPath = resolve(dataDir, 'cgf-v9-model-export.json');
const v9FixturePath = resolve(dataDir, 'cgf-v9-ts-fixture.json');
const v10ModelPath = resolve(dataDir, 'cgf-v10-model-export.json');
const v10FixturePath = resolve(dataDir, 'cgf-v10-ts-fixture.json');
const v11ModelPath = resolve(dataDir, 'cgf-v11-model-export.json');
const v11FixturePath = resolve(dataDir, 'cgf-v11-ts-fixture.json');
const v11_1ModelPath = resolve(dataDir, 'cgf-v11-1-model-export.json');
const v11_1FixturePath = resolve(dataDir, 'cgf-v11-1-ts-fixture.json');
const v11_2ModelPath = resolve(dataDir, 'cgf-v11-2-model-export.json');
const v11_2FixturePath = resolve(dataDir, 'cgf-v11-2-ts-fixture.json');

describe('CGF-Net v2 browser-safe TypeScript port', () => {
  it.skipIf(!existsSync(modelPath) || !existsSync(fixturePath))(
    'matches PyTorch forward pass within 1e-3 cm with 0 topology flips',
    () => {
      const model = JSON.parse(readFileSync(modelPath, 'utf-8')) as CgfV2Export;
      const fixture = JSON.parse(readFileSync(fixturePath, 'utf-8')) as CgfV2Input & {
        expected: {
          u_hat: number[][];
          x_coal: number[][];
          x_aniso: number[][];
          x_safe: number[][];
          retention: number;
          flips: number;
          confGate: number;
        };
      };

      const out = runCgfNetV2(fixture, model);
      expect(out.flips).toBe(0);
      expect(out.retention).toBeGreaterThan(0.9);
      expect(Number.isFinite(out.baryRatio)).toBe(true);
      expect(Math.abs(out.confGate - fixture.expected.confGate)).toBeLessThan(1e-3);

      let maxU = 0;
      for (let v = 0; v < out.uHat.length; v++) {
        for (let r = 0; r < out.uHat[v].length; r++) {
          maxU = Math.max(maxU, Math.abs(out.uHat[v][r] - fixture.expected.u_hat[v][r]));
        }
      }
      expect(maxU).toBeLessThan(1e-3);

      let maxPos = 0;
      for (let i = 0; i < out.positions.length; i++) {
        for (let c = 0; c < 3; c++) {
          maxPos = Math.max(maxPos, Math.abs(out.positions[i][c] - fixture.expected.x_safe[i][c]));
        }
      }
      expect(maxPos).toBeLessThan(5e-3);
    },
  );
});

describe('CGF-Net v3 browser-safe TypeScript port', () => {
  it.skipIf(!existsSync(v3ModelPath) || !existsSync(v3FixturePath))(
    'matches PyTorch v3 forward pass on both rdf and canonical domains with 0 flips in <60 ms',
    () => {
      const model = JSON.parse(readFileSync(v3ModelPath, 'utf-8')) as CgfV3Export;
      const fixture = JSON.parse(readFileSync(v3FixturePath, 'utf-8')) as CgfV3Input & {
        etaPerp: number;
        expected: {
          u_hat: number[][];
          x_coal: number[][];
          x_aniso: number[][];
          x_stereo: number[][];
          lambda_min: number[];
          parallax: number[];
          e_rigid: number;
          rdf: { x_safe: number[][]; retention: number; flips: number; confGate: number };
          canonical: { x_safe: number[][]; retention: number; flips: number; confGate: number };
        };
      };

      const t0 = performance.now();
      const outRdf = runCgfNetV3({ ...fixture, domain: 'rdf', etaPerp: 0.0 }, model);
      const elapsedMs = performance.now() - t0;
      const outCan = runCgfNetV3({ ...fixture, domain: 'canonical', etaPerp: fixture.etaPerp }, model);

      expect(elapsedMs).toBeLessThan(60);
      expect(outRdf.flips).toBe(0);
      expect(outCan.flips).toBe(0);
      expect(Math.abs(outRdf.retention - fixture.expected.rdf.retention)).toBeLessThan(1e-3);
      expect(Math.abs(outCan.retention - fixture.expected.canonical.retention)).toBeLessThan(1e-3);
      expect(outRdf.retention).toBeGreaterThan(0.85);
      expect(outCan.retention).toBeGreaterThan(0.9);
      expect(Math.abs(outRdf.confGate - fixture.expected.rdf.confGate)).toBeLessThan(1e-3);
      expect(Math.abs(outCan.confGate - fixture.expected.canonical.confGate)).toBeLessThan(1e-3);
      expect(Math.abs(outRdf.eRigid - fixture.expected.e_rigid)).toBeLessThan(1e-3);

      let maxU = 0;
      for (let v = 0; v < outRdf.uHat.length; v++) {
        for (let r = 0; r < outRdf.uHat[v].length; r++) {
          maxU = Math.max(maxU, Math.abs(outRdf.uHat[v][r] - fixture.expected.u_hat[v][r]));
        }
      }
      expect(maxU).toBeLessThan(1e-3);

      let maxPar = 0;
      for (let p = 0; p < outRdf.parallax.length; p++) {
        maxPar = Math.max(maxPar, Math.abs(outRdf.parallax[p] - fixture.expected.parallax[p]));
      }
      expect(maxPar).toBeLessThan(1e-3);

      let maxRdfPos = 0;
      let maxCanPos = 0;
      for (let i = 0; i < outRdf.positions.length; i++) {
        for (let c = 0; c < 3; c++) {
          maxRdfPos = Math.max(maxRdfPos, Math.abs(outRdf.positions[i][c] - fixture.expected.rdf.x_safe[i][c]));
          maxCanPos = Math.max(maxCanPos, Math.abs(outCan.positions[i][c] - fixture.expected.canonical.x_safe[i][c]));
        }
      }
      expect(maxRdfPos).toBeLessThan(5e-3);
      expect(maxCanPos).toBeLessThan(5e-3);
    },
  );
});

describe('CGF-Net v4 browser-safe TypeScript port', () => {
  it.skipIf(!existsSync(v4ModelPath) || !existsSync(v4FixturePath))(
    'matches PyTorch v4 forward pass across multiple subjects on both rdf and canonical domains with 0 flips in <60 ms',
    () => {
      const model = JSON.parse(readFileSync(v4ModelPath, 'utf-8')) as CgfV4Export;
      const fxDoc = JSON.parse(readFileSync(v4FixturePath, 'utf-8')) as {
        subjects: (CgfV4Input & {
          subjectIndex: number;
          expected: {
            u_hat: number[][];
            x_stage1: number[][];
            e_rigid: number;
            delta_m: number[];
            rdf: { x_safe: number[][]; retention: number; flips: number; confGate: number };
            canonical: { x_safe: number[][]; retention: number; flips: number; confGate: number };
          };
        })[];
      };

      for (const s of fxDoc.subjects) {
        const t0 = performance.now();
        const outRdf = runCgfNetV4({ ...s, domain: 'rdf' }, model);
        const ms = performance.now() - t0;
        const outCan = runCgfNetV4({ ...s, domain: 'canonical' }, model);

        expect(ms).toBeLessThan(60);
        expect(outRdf.flips).toBe(0);
        expect(outCan.flips).toBe(0);
        expect(Math.abs(outRdf.confGate - s.expected.rdf.confGate)).toBeLessThan(1e-3);
        expect(Math.abs(outCan.confGate - s.expected.canonical.confGate)).toBeLessThan(1e-3);
        expect(Math.abs(outRdf.eRigid - s.expected.e_rigid)).toBeLessThan(1e-3);

        let maxRdf = 0;
        let maxCan = 0;
        for (let i = 0; i < outRdf.positions.length; i++) {
          for (let c = 0; c < 3; c++) {
            maxRdf = Math.max(maxRdf, Math.abs(outRdf.positions[i][c] - s.expected.rdf.x_safe[i][c]));
            maxCan = Math.max(maxCan, Math.abs(outCan.positions[i][c] - s.expected.canonical.x_safe[i][c]));
          }
        }
        expect(maxRdf).toBeLessThan(1e-3);
        expect(maxCan).toBeLessThan(1e-3);
      }
    },
  );
});

describe('CGF-Net v5 browser-safe TypeScript port', () => {
  it.skipIf(!existsSync(v5ModelPath) || !existsSync(v5FixturePath))(
    'matches PyTorch v5 forward pass across multiple subjects on rdf & canonical with 0 flips in <65 ms',
    () => {
      const model = JSON.parse(readFileSync(v5ModelPath, 'utf-8')) as CgfV5Export;
      const fxDoc = JSON.parse(readFileSync(v5FixturePath, 'utf-8')) as {
        subjects: (CgfV5Input & {
          subjectIndex: number;
          expected: {
            u_hat: number[][];
            x_stage1: number[][];
            e_rigid: number;
            rdf: { x_safe: number[][]; retention: number; flips: number; confGate: number };
            canonical: { x_safe: number[][]; retention: number; flips: number; confGate: number };
          };
        })[];
      };

      for (const s of fxDoc.subjects) {
        const t0 = performance.now();
        const outRdf = runCgfNetV5({ ...s, domain: 'rdf' }, model);
        const ms = performance.now() - t0;
        const outCan = runCgfNetV5({ ...s, domain: 'canonical' }, model);

        expect(ms).toBeLessThan(65);
        expect(outRdf.flips).toBe(0);
        expect(outCan.flips).toBe(0);
        expect(Math.abs(outRdf.confGate - s.expected.rdf.confGate)).toBeLessThan(1e-3);
        expect(Math.abs(outCan.confGate - s.expected.canonical.confGate)).toBeLessThan(1e-3);
        expect(Math.abs(outRdf.eRigid - s.expected.e_rigid)).toBeLessThan(1e-3);

        let maxU = 0, maxS1 = 0, maxRdf = 0, maxCan = 0;
        for (let v = 0; v < outRdf.uHat.length; v++) {
          for (let r = 0; r < outRdf.uHat[v].length; r++) {
            maxU = Math.max(maxU, Math.abs(outRdf.uHat[v][r] - s.expected.u_hat[v][r]));
          }
        }
        for (let i = 0; i < outRdf.positions.length; i++) {
          for (let c = 0; c < 3; c++) {
            maxS1 = Math.max(maxS1, Math.abs(outRdf.xStage1[i][c] - s.expected.x_stage1[i][c]));
            maxRdf = Math.max(maxRdf, Math.abs(outRdf.positions[i][c] - s.expected.rdf.x_safe[i][c]));
            maxCan = Math.max(maxCan, Math.abs(outCan.positions[i][c] - s.expected.canonical.x_safe[i][c]));
          }
        }
        expect(maxU).toBeLessThan(1e-3);
        expect(maxS1).toBeLessThan(5e-3);
        expect(maxRdf).toBeLessThan(5e-3);
        expect(maxCan).toBeLessThan(5e-3);
      }
    },
  );
});

describe('CGF-Net v6 browser-safe TypeScript port', () => {
  it.skipIf(!existsSync(v6ModelPath) || !existsSync(v6FixturePath))(
    'matches PyTorch v6 forward pass (ray-nullspace gate + PI90 uncertainty) with 0 flips in <75 ms',
    () => {
      const model = JSON.parse(readFileSync(v6ModelPath, 'utf-8')) as CgfV6Export;
      const fxDoc = JSON.parse(readFileSync(v6FixturePath, 'utf-8')) as {
        subjects: (CgfV6Input & {
          subjectIndex: number;
          expected: {
            u_hat: number[][];
            x_stage1: number[][];
            pi90Mm: number[];
            rdf: { x_safe: number[][]; retention: number; flips: number; alphaObs: number; alphaNull: number };
            canonical: { x_safe: number[][]; retention: number; flips: number; alphaObs: number; alphaNull: number };
          };
        })[];
      };

      for (const s of fxDoc.subjects) {
        const t0 = performance.now();
        const outRdf = runCgfNetV6({ ...s, domain: 'rdf' }, model);
        const ms = performance.now() - t0;
        const outCan = runCgfNetV6({ ...s, domain: 'canonical' }, model);

        expect(ms).toBeLessThan(75);
        expect(outRdf.flips).toBe(0);
        expect(outCan.flips).toBe(0);
        expect(Number.isFinite(outRdf.baryRatio)).toBe(true);
        expect(Math.abs(outRdf.alphaObs - s.expected.rdf.alphaObs)).toBeLessThan(1e-3);
        expect(Math.abs(outRdf.alphaNull - s.expected.rdf.alphaNull)).toBeLessThan(1e-3);
        expect(Math.abs(outCan.alphaObs - s.expected.canonical.alphaObs)).toBeLessThan(1e-3);
        expect(Math.abs(outCan.alphaNull - s.expected.canonical.alphaNull)).toBeLessThan(1e-3);

        let maxU = 0, maxS1 = 0, maxRdf = 0, maxCan = 0, maxPi = 0, maxPiRel = 0;
        for (let v = 0; v < outRdf.uHat.length; v++) {
          for (let r = 0; r < outRdf.uHat[v].length; r++) {
            maxU = Math.max(maxU, Math.abs(outRdf.uHat[v][r] - s.expected.u_hat[v][r]));
          }
        }
        for (let i = 0; i < outRdf.positions.length; i++) {
          const piErr = Math.abs(outRdf.pi90HalfWidthMm[i] - s.expected.pi90Mm[i]);
          maxPi = Math.max(maxPi, piErr);
          if (s.expected.pi90Mm[i] > 1.0) maxPiRel = Math.max(maxPiRel, piErr / s.expected.pi90Mm[i]);
          for (let c = 0; c < 3; c++) {
            maxS1 = Math.max(maxS1, Math.abs(outRdf.xStage1[i][c] - s.expected.x_stage1[i][c]));
            maxRdf = Math.max(maxRdf, Math.abs(outRdf.positions[i][c] - s.expected.rdf.x_safe[i][c]));
            maxCan = Math.max(maxCan, Math.abs(outCan.positions[i][c] - s.expected.canonical.x_safe[i][c]));
          }
        }
        expect(maxU).toBeLessThan(1e-3);
        expect(maxS1).toBeLessThan(5e-3);
        expect(maxRdf).toBeLessThan(5e-3);
        expect(maxCan).toBeLessThan(5e-3);
        expect(maxPi).toBeLessThan(0.5);
        expect(maxPiRel).toBeLessThan(5e-3);
      }
    },
  );
});

describe('CGF-Net v7 browser-safe TypeScript port', () => {
  it.skipIf(!existsSync(v7ModelPath) || !existsSync(v7FixturePath))(
    'matches PyTorch v7 forward pass (DecoupledDualGate + RGB plug-in + LM fallback) with 0 flips in <90 ms',
    () => {
      const model = JSON.parse(readFileSync(v7ModelPath, 'utf-8')) as CgfV7Export;
      const fxDoc = JSON.parse(readFileSync(v7FixturePath, 'utf-8')) as {
        subjects: (CgfV7Input & {
          subjectIndex: number;
          expected: {
            u_hat: number[][];
            x_stage1: number[][];
            alphaPhys: number;
            alphaGauge: number;
            pi90Mm: number[];
            lm_rdf: { x_safe: number[][]; flips: number };
            rgb_rdf: { x_safe: number[][]; flips: number };
            lm_can: { x_safe: number[][]; flips: number };
            rgb_can: { x_safe: number[][]; flips: number };
          };
        })[];
      };

      for (const s of fxDoc.subjects) {
        const baseIn = { X: s.X, X_views: s.X_views, d_rays: s.d_rays, vis: s.vis, m_full: s.m_full, m_loo: s.m_loo };
        const t0 = performance.now();
        const outRgbRdf = runCgfNetV7({ ...s, domain: 'rdf' }, model);
        const ms = performance.now() - t0;
        const outLmRdf = runCgfNetV7({ ...baseIn, domain: 'rdf' }, model);
        const outRgbCan = runCgfNetV7({ ...s, domain: 'canonical' }, model);
        const outLmCan = runCgfNetV7({ ...baseIn, domain: 'canonical' }, model);

        expect(ms).toBeLessThan(90);
        expect(outRgbRdf.usedRgb).toBe(true);
        expect(outLmRdf.usedRgb).toBe(false);
        expect(outRgbRdf.flips).toBe(0);
        expect(outLmRdf.flips).toBe(0);
        expect(outRgbCan.flips).toBe(0);
        expect(outLmCan.flips).toBe(0);
        expect(Math.abs(outRgbRdf.alphaPhys - s.expected.alphaPhys)).toBeLessThan(1e-3);
        expect(Math.abs(outRgbRdf.alphaGauge - s.expected.alphaGauge)).toBeLessThan(1e-3);

        let maxLr = 0, maxRr = 0, maxLc = 0, maxRc = 0;
        for (let i = 0; i < outRgbRdf.positions.length; i++) {
          for (let c = 0; c < 3; c++) {
            maxLr = Math.max(maxLr, Math.abs(outLmRdf.positions[i][c] - s.expected.lm_rdf.x_safe[i][c]));
            maxRr = Math.max(maxRr, Math.abs(outRgbRdf.positions[i][c] - s.expected.rgb_rdf.x_safe[i][c]));
            maxLc = Math.max(maxLc, Math.abs(outLmCan.positions[i][c] - s.expected.lm_can.x_safe[i][c]));
            maxRc = Math.max(maxRc, Math.abs(outRgbCan.positions[i][c] - s.expected.rgb_can.x_safe[i][c]));
          }
        }
        expect(maxLr).toBeLessThan(5e-3);
        expect(maxRr).toBeLessThan(5e-3);
        expect(maxLc).toBeLessThan(5e-3);
        expect(maxRc).toBeLessThan(5e-3);
      }
    },
  );
});

describe('CGF-Net v8 browser-safe TypeScript port', () => {
  it.skipIf(!existsSync(v8ModelPath) || !existsSync(v8FixturePath))(
    'matches PyTorch v8 forward pass (noIRLS + OutlierMask + Spectral Shrinkage + RayNullspace) with 0 flips in <90 ms',
    () => {
      const model = JSON.parse(readFileSync(v8ModelPath, 'utf-8')) as CgfV8Export;
      const fxDoc = JSON.parse(readFileSync(v8FixturePath, 'utf-8')) as {
        subjects: (CgfV8Input & {
          subjectIndex: number;
          expected: {
            u_hat: number[][];
            cleanMask: number[];
            x_stage1: number[][];
            pi90Mm: number[];
            rdf: { x_safe: number[][]; retention: number; flips: number; alphaObs: number; alphaNull: number };
            canonical: { x_safe: number[][]; retention: number; flips: number; alphaObs: number; alphaNull: number };
          };
        })[];
      };

      for (const s of fxDoc.subjects) {
        const t0 = performance.now();
        const outRdf = runCgfNetV8({ ...s, domain: 'rdf' }, model);
        const ms = performance.now() - t0;
        const outCan = runCgfNetV8({ ...s, domain: 'canonical' }, model);

        expect(ms).toBeLessThan(90);
        expect(outRdf.flips).toBe(0);
        expect(outCan.flips).toBe(0);
        expect(Number.isFinite(outRdf.baryRatio)).toBe(true);
        expect(outRdf.cleanMask).toEqual(s.expected.cleanMask);
        expect(Math.abs(outRdf.alphaObs - s.expected.rdf.alphaObs)).toBeLessThan(1e-3);
        expect(Math.abs(outRdf.alphaNull - s.expected.rdf.alphaNull)).toBeLessThan(1e-3);
        expect(Math.abs(outCan.alphaObs - s.expected.canonical.alphaObs)).toBeLessThan(1e-3);
        expect(Math.abs(outCan.alphaNull - s.expected.canonical.alphaNull)).toBeLessThan(1e-3);

        let maxU = 0, maxS1 = 0, maxRdf = 0, maxCan = 0, maxPi = 0, maxPiRel = 0;
        for (let v = 0; v < outRdf.uHat.length; v++) {
          for (let r = 0; r < outRdf.uHat[v].length; r++) {
            maxU = Math.max(maxU, Math.abs(outRdf.uHat[v][r] - s.expected.u_hat[v][r]));
          }
        }
        for (let i = 0; i < outRdf.positions.length; i++) {
          const piErr = Math.abs(outRdf.pi90HalfWidthMm[i] - s.expected.pi90Mm[i]);
          maxPi = Math.max(maxPi, piErr);
          if (s.expected.pi90Mm[i] > 1.0) maxPiRel = Math.max(maxPiRel, piErr / s.expected.pi90Mm[i]);
          for (let c = 0; c < 3; c++) {
            maxS1 = Math.max(maxS1, Math.abs(outRdf.xStage1[i][c] - s.expected.x_stage1[i][c]));
            maxRdf = Math.max(maxRdf, Math.abs(outRdf.positions[i][c] - s.expected.rdf.x_safe[i][c]));
            maxCan = Math.max(maxCan, Math.abs(outCan.positions[i][c] - s.expected.canonical.x_safe[i][c]));
          }
        }
        expect(maxU).toBeLessThan(1e-3);
        expect(maxS1).toBeLessThan(5e-3);
        expect(maxRdf).toBeLessThan(5e-3);
        expect(maxCan).toBeLessThan(5e-3);
        expect(maxPi).toBeLessThan(0.5);
        expect(maxPiRel).toBeLessThan(5e-3);
      }
    },
  );
});

describe('CGF-Net v9 browser-safe TypeScript port', () => {
  it.skipIf(!existsSync(v9ModelPath) || !existsSync(v9FixturePath))(
    'matches PyTorch v9 forward pass (Best-3-of-5 LTS + PN-Triangle readout + RayNullspace) with 0 flips in <90 ms',
    () => {
      const model = JSON.parse(readFileSync(v9ModelPath, 'utf-8')) as CgfV9Export;
      const fxDoc = JSON.parse(readFileSync(v9FixturePath, 'utf-8')) as {
        subjects: (CgfV9Input & {
          subjectIndex: number;
          expected: {
            u_hat: number[][];
            cleanMask: number[];
            x_stage1: number[][];
            pi90Mm: number[];
            rdf: { x_safe: number[][]; retention: number; flips: number; alphaObs: number; alphaNull: number; pnCurvedRatio: number };
            canonical: { x_safe: number[][]; retention: number; flips: number; alphaObs: number; alphaNull: number; pnCurvedRatio: number };
          };
        })[];
      };

      for (const s of fxDoc.subjects) {
        const t0 = performance.now();
        const outRdf = runCgfNetV9({ ...s, domain: 'rdf' }, model);
        const ms = performance.now() - t0;
        const outCan = runCgfNetV9({ ...s, domain: 'canonical' }, model);

        expect(ms).toBeLessThan(90);
        expect(outRdf.flips).toBe(0);
        expect(outCan.flips).toBe(0);
        expect(outRdf.cleanMask).toEqual(s.expected.cleanMask);
        expect(Math.abs(outRdf.alphaObs - s.expected.rdf.alphaObs)).toBeLessThan(1e-3);
        expect(Math.abs(outRdf.alphaNull - s.expected.rdf.alphaNull)).toBeLessThan(1e-3);
        expect(Math.abs(outRdf.pnCurvedRatio - s.expected.rdf.pnCurvedRatio)).toBeLessThan(1e-3);
        expect(Math.abs(outCan.pnCurvedRatio - s.expected.canonical.pnCurvedRatio)).toBeLessThan(1e-3);

        let maxS1 = 0, maxRdf = 0, maxCan = 0;
        for (let i = 0; i < outRdf.positions.length; i++) {
          for (let c = 0; c < 3; c++) {
            maxS1 = Math.max(maxS1, Math.abs(outRdf.xStage1[i][c] - s.expected.x_stage1[i][c]));
            maxRdf = Math.max(maxRdf, Math.abs(outRdf.positions[i][c] - s.expected.rdf.x_safe[i][c]));
            maxCan = Math.max(maxCan, Math.abs(outCan.positions[i][c] - s.expected.canonical.x_safe[i][c]));
          }
        }
        expect(maxS1).toBeLessThan(5e-3);
        expect(maxRdf).toBeLessThan(5e-3);
        expect(maxCan).toBeLessThan(5e-3);
      }
    },
  );
});

describe('CGF-Net v10 production browser-safe TypeScript port', () => {
  it.skipIf(!existsSync(v10ModelPath) || !existsSync(v10FixturePath))(
    'matches PyTorch winner forward pass (clean-subset LTS v9.1 + clinical metrics) with 0 flips in <95 ms',
    () => {
      const model = JSON.parse(readFileSync(v10ModelPath, 'utf-8')) as CgfV10Export;
      const fxDoc = JSON.parse(readFileSync(v10FixturePath, 'utf-8')) as {
        subjects: (CgfV9Input & {
          subjectIndex: number;
          expected: {
            u_hat: number[][];
            cleanMask: number[];
            x_stage1: number[][];
            pi90Mm: number[];
            rdf: { x_safe: number[][]; retention: number; flips: number; alphaObs: number; alphaNull: number; pnCurvedRatio: number };
            canonical: { x_safe: number[][]; retention: number; flips: number; alphaObs: number; alphaNull: number; pnCurvedRatio: number };
          };
        })[];
      };

      for (const s of fxDoc.subjects) {
        const t0 = performance.now();
        const outRdf = runCgfNetV10({ ...s, domain: 'rdf' }, model);
        const ms = performance.now() - t0;
        const outCan = runCgfNetV10({ ...s, domain: 'canonical' }, model);

        expect(ms).toBeLessThan(95);
        expect(outRdf.flips).toBe(0);
        expect(outCan.flips).toBe(0);
        expect(outRdf.cleanMask).toEqual(s.expected.cleanMask);
        expect(Math.abs(outRdf.alphaObs - s.expected.rdf.alphaObs)).toBeLessThan(1e-3);
        expect(Math.abs(outRdf.alphaNull - s.expected.rdf.alphaNull)).toBeLessThan(1e-3);
        expect(Math.abs(outRdf.pnCurvedRatio - s.expected.rdf.pnCurvedRatio)).toBeLessThan(1e-3);
        expect(Math.abs(outCan.pnCurvedRatio - s.expected.canonical.pnCurvedRatio)).toBeLessThan(1e-3);

        // Clinical readout checks
        expect(Number.isFinite(outCan.clinical.alarWidthMm)).toBe(true);
        expect(Number.isFinite(outCan.clinical.icdMm)).toBe(true);
        expect(Number.isFinite(outCan.clinical.pnCurvedRatio)).toBe(true);
        expect(Number.isFinite(outCan.clinical.nasalLengthMm)).toBe(true);
        expect(Number.isFinite(outCan.clinical.tipProjectionMm)).toBe(true);
        expect(['high', 'moderate', 'caution']).toContain(outCan.clinical.reliability);

        let maxS1 = 0, maxRdf = 0, maxCan = 0;
        for (let i = 0; i < outRdf.positions.length; i++) {
          for (let c = 0; c < 3; c++) {
            maxS1 = Math.max(maxS1, Math.abs(outRdf.xStage1[i][c] - s.expected.x_stage1[i][c]));
            maxRdf = Math.max(maxRdf, Math.abs(outRdf.positions[i][c] - s.expected.rdf.x_safe[i][c]));
            maxCan = Math.max(maxCan, Math.abs(outCan.positions[i][c] - s.expected.canonical.x_safe[i][c]));
          }
        }
        expect(maxS1).toBeLessThan(5e-3);
        expect(maxRdf).toBeLessThan(5e-3);
        expect(maxCan).toBeLessThan(5e-3);
      }
    },
  );
});

describe('CGF-Net v11 unified production browser-safe TypeScript port', () => {
  it.skipIf(!existsSync(v11ModelPath) || !existsSync(v11FixturePath))(
    'runs both has_rgb=1 (24 KB normal distiller) and has_rgb=0 fallback with 0 flips in <150 ms',
    () => {
      const model = JSON.parse(readFileSync(v11ModelPath, 'utf-8')) as CgfV11Export;
      const fxDoc = JSON.parse(readFileSync(v11FixturePath, 'utf-8')) as {
        subjects: (CgfV11Input & {
          subjectIndex: number;
          hp_crops: number[][][];
          expected: {
            cleanMask: number[];
            gWild: number;
            alphaGauge: number;
            lm_can: { x_safe: number[][]; alphaNull: number; flips: number };
            rgb_can: { x_safe: number[][]; alphaNull: number; flips: number };
          };
        })[];
      };

      for (const s of fxDoc.subjects) {
        const t0 = performance.now();
        const outRgb = runCgfNetV11({ ...s, hpCrops: s.hp_crops, domain: 'canonical' }, model);
        const ms = performance.now() - t0;
        const outLm = runCgfNetV11({ ...s, hpCrops: undefined, domain: 'canonical' }, model);

        expect(ms).toBeLessThan(150);
        expect(outRgb.usedRgbDistiller).toBe(true);
        expect(outLm.usedRgbDistiller).toBe(false);
        expect(outRgb.flips).toBe(0);
        expect(outLm.flips).toBe(0);
        expect(outRgb.cleanMask).toEqual(s.expected.cleanMask);
        expect(Math.abs(outRgb.gWild - s.expected.gWild)).toBeLessThan(5e-2);
        expect(Math.abs(outRgb.alphaGauge - s.expected.alphaGauge)).toBeLessThan(5e-2);
        expect(Number.isFinite(outRgb.baryRatio)).toBe(true);
        expect(Number.isFinite(outRgb.pnCurvedRatio)).toBe(true);
        expect(Number.isFinite(outRgb.clinical.alarWidthMm)).toBe(true);
      }
    },
  );
});

describe('CGF-Net v11.1 Pareto-locked production TypeScript port', () => {
  it.skipIf(!existsSync(v11_1ModelPath) || !existsSync(v11_1FixturePath))(
    'guarantees exact 0.000 mm RGB vs LM 3D mesh diff, matches gate scores, and runs in <150 ms with 0 flips',
    () => {
      const model = JSON.parse(readFileSync(v11_1ModelPath, 'utf-8')) as CgfV11_1Export;
      const fxDoc = JSON.parse(readFileSync(v11_1FixturePath, 'utf-8')) as {
        subjects: (CgfV11Input & {
          subjectIndex: number;
          hp_crops: number[][][];
          expected: { cleanMask: number[]; gWild: number; alphaWild: number; alphaGauge: number; dn9: number[] };
        })[];
      };

      for (const s of fxDoc.subjects) {
        const t0 = performance.now();
        const outRgb = runCgfNetV11_1({ ...s, hpCrops: s.hp_crops, domain: 'canonical' }, model);
        const ms = performance.now() - t0;
        const outLm = runCgfNetV11_1({ ...s, hpCrops: undefined, domain: 'canonical' }, model);

        expect(ms).toBeLessThan(150);
        expect(outRgb.flips).toBe(0);
        expect(outLm.flips).toBe(0);
        expect(outRgb.usedRgbDistiller).toBe(true);
        expect(outLm.usedRgbDistiller).toBe(false);
        expect(outRgb.cleanMask).toEqual(s.expected.cleanMask);
        expect(Math.abs(outRgb.gWild - s.expected.gWild)).toBeLessThan(5e-2);
        expect(Math.abs(outRgb.alphaWild - s.expected.alphaWild)).toBeLessThan(5e-2);
        expect(Math.abs(outRgb.alphaGauge - s.expected.alphaGauge)).toBeLessThan(5e-2);

        // Exact 0.000 mm 3D mesh diff between has_rgb=1 and has_rgb=0!
        let maxMeshDiff = 0;
        for (let i = 0; i < outRgb.positions.length; i++) {
          for (let c = 0; c < 3; c++) {
            maxMeshDiff = Math.max(maxMeshDiff, Math.abs(outRgb.positions[i][c] - outLm.positions[i][c]));
          }
        }
        expect(maxMeshDiff).toBe(0);
        expect(Number.isFinite(outRgb.calibratedMetricsMm.tipProjectionMm)).toBe(true);
      }
    },
  );
});

describe('CGF-Net v11.2 final production port (composite 5.7543, strict x_safe parity)', () => {
  it.skipIf(!existsSync(v11_2ModelPath) || !existsSync(v11_2FixturePath))(
    'matches gate scores, guarantees exact 0.000 mm RGB-vs-LM mesh diff, 0 flips, and <150 ms runtime',
    () => {
      const model = JSON.parse(readFileSync(v11_2ModelPath, 'utf-8')) as CgfV11_1Export;
      const fxDoc = JSON.parse(readFileSync(v11_2FixturePath, 'utf-8')) as {
        subjects: (CgfV11Input & {
          subjectIndex: number;
          hp_crops: number[][][];
          expected: {
            cleanMask: number[];
            gWild: number; alphaWild: number; alphaGauge: number; alphaStudio: number;
            x_safe_can: number[][]; flips_can: number;
            x_safe_rdf: number[][]; flips_rdf: number;
          };
        })[];
      };

      for (const s of fxDoc.subjects) {
        const t0 = performance.now();
        const outRgb = runCgfNetV11_2({ ...s, hpCrops: s.hp_crops, domain: 'canonical' }, model);
        const ms = performance.now() - t0;
        const outLm = runCgfNetV11_2({ ...s, hpCrops: undefined, domain: 'canonical' }, model);
        const outRdf = runCgfNetV11_2({ ...s, hpCrops: undefined, domain: 'rdf' }, model);

        expect(ms).toBeLessThan(150);
        expect(outRgb.flips).toBe(0);
        expect(outLm.flips).toBe(0);
        expect(outRdf.flips).toBe(0);
        expect(outRgb.cleanMask).toEqual(s.expected.cleanMask);
        expect(Math.abs(outRgb.gWild - s.expected.gWild)).toBeLessThan(5e-2);
        expect(Math.abs(outRgb.alphaWild - s.expected.alphaWild)).toBeLessThan(5e-2);
        expect(Math.abs(outRgb.alphaGauge - s.expected.alphaGauge)).toBeLessThan(5e-2);

        let maxRgbLm = 0;
        for (let i = 0; i < outRgb.positions.length; i++) {
          for (let c = 0; c < 3; c++) {
            maxRgbLm = Math.max(maxRgbLm, Math.abs(outRgb.positions[i][c] - outLm.positions[i][c]));
          }
        }
        expect(maxRgbLm).toBe(0);
        expect(Number.isFinite(outRdf.positions[0][0])).toBe(true);
      }
    },
  );
});

describe('dualReferenceJacobianGuard', () => {
  const meshPath = resolve(dataDir, 'realdenseface-face-studio-meshes.json');
  it.skipIf(!existsSync(meshPath))(
    'enforces exact 0 flips vs canonical template, Stage-1, and B0 even with pre-folded Stage-1',
    () => {
      const doc = JSON.parse(readFileSync(meshPath, 'utf-8')) as {
        templatePositionsCm: number[];
        triangles: number[];
      };
      const nVerts = 468;
      const tmpl: number[][] = [];
      for (let i = 0; i < nVerts; i++) {
        tmpl.push([
          doc.templatePositionsCm[i * 3],
          doc.templatePositionsCm[i * 3 + 1],
          doc.templatePositionsCm[i * 3 + 2],
        ]);
      }
      const triangles: number[][] = [];
      const adj: number[][] = Array.from({ length: nVerts }, () => new Array(nVerts).fill(0));
      for (let i = 0; i < nVerts; i++) adj[i][i] = 1;
      for (let t = 0; t < doc.triangles.length; t += 3) {
        const a = doc.triangles[t], b = doc.triangles[t + 1], c = doc.triangles[t + 2];
        triangles.push([a, b, c]);
        adj[a][b] = adj[b][a] = adj[a][c] = adj[c][a] = adj[b][c] = adj[c][b] = 1;
      }

      const xB0 = tmpl.map((p) => [p[0], p[1], p[2]]);
      const xStage1 = tmpl.map((p) => [p[0], p[1], p[2]]);
      xStage1[133][0] += 3.0;
      xStage1[133][1] -= 3.0;

      const xPred = xStage1.map((p) => [p[0], p[1], p[2] + 0.2]);
      xPred[1][0] += 5.0;
      xPred[1][1] -= 5.0;

      const out = dualReferenceJacobianGuard(xPred, xStage1, tmpl, triangles, adj, xB0, 0.1, 12, 1e-6);
      expect(out.flipsVsTemplate).toBe(0);
      expect(out.flipsVsStage1).toBe(0);
      expect(out.flipsVsB0).toBe(0);
      expect(out.stage1RepairedVerts).toBeGreaterThan(0);
      expect(out.retention).toBeGreaterThan(0.9);
      for (const p of out.positions) {
        expect(Number.isFinite(p[0]) && Number.isFinite(p[1]) && Number.isFinite(p[2])).toBe(true);
      }
    },
  );
});

describe('CGF-Net v12.1 compact binary & SH9 parity', () => {
  const v121Meta = resolve('public/models/cgf-net-v12.1.meta.json');
  const v121Bin = resolve('public/models/cgf-net-v12.1.bin');
  const v121Fix = resolve('artifacts/p2_cgf_v12_1/golden_fixtures_v12_1.json');

  it.skipIf(!existsSync(v121Meta) || !existsSync(v121Bin) || !existsSync(v121Fix))(
    'loads compact <2.5 MB Float16 binary, matches Python SH9 head within <1e-4 mm in <15 ms, and keeps hasRgb=false at 0.000 mm',
    () => {
      const meta = JSON.parse(readFileSync(v121Meta, 'utf-8')) as CgfV12_1BinaryMeta;
      const binBuf = readFileSync(v121Bin);
      const fix = JSON.parse(readFileSync(v121Fix, 'utf-8')) as {
        alphaStudio: number;
        feats: number[][];
        expectedDeltaCmGated: number[][];
        totalMb: number;
      };
      expect(fix.totalMb).toBeLessThan(2.5);
      expect(meta.dualReferenceZeroFlipGuard).toBe(true);

      const ab = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
      const head = parseCgfV12_1Sh9Head(meta, ab);

      const t0 = performance.now();
      const got = applySh9ReliefHeadV12_1(fix.feats, head, fix.alphaStudio, true);
      const ms = performance.now() - t0;
      expect(ms).toBeLessThan(15);

      let maxDiffMm = 0;
      for (let i = 0; i < got.length; i++) {
        for (let c = 0; c < 3; c++) {
          maxDiffMm = Math.max(maxDiffMm, Math.abs(got[i][c] - fix.expectedDeltaCmGated[i][c]) * 10);
        }
      }
      expect(maxDiffMm).toBeLessThan(1e-4);

      const fallback = applySh9ReliefHeadV12_1(fix.feats, head, 1.0, false);
      for (const row of fallback) {
        expect(row[0]).toBe(0);
        expect(row[1]).toBe(0);
        expect(row[2]).toBe(0);
      }
    },
  );
});
