import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { runCgfNetV2, runCgfNetV3, runCgfNetV4, runCgfNetV5, type CgfV2Export, type CgfV2Input, type CgfV3Export, type CgfV3Input, type CgfV4Export, type CgfV4Input, type CgfV5Export, type CgfV5Input } from './cgfNet';

const dataDir = resolve('research-data');
const modelPath = resolve(dataDir, 'cgf-v2-model-export.json');
const fixturePath = resolve(dataDir, 'cgf-v2-ts-fixture.json');
const v3ModelPath = resolve(dataDir, 'cgf-v3-model-export.json');
const v3FixturePath = resolve(dataDir, 'cgf-v3-ts-fixture.json');
const v4ModelPath = resolve(dataDir, 'cgf-v4-model-export.json');
const v4FixturePath = resolve(dataDir, 'cgf-v4-ts-fixture.json');
const v5ModelPath = resolve(dataDir, 'cgf-v5-model-export.json');
const v5FixturePath = resolve(dataDir, 'cgf-v5-ts-fixture.json');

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
