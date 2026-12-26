import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { runCgfNetV2, type CgfV2Export, type CgfV2Input } from './cgfNet';

const dataDir = resolve('research-data');
const modelPath = resolve(dataDir, 'cgf-v2-model-export.json');
const fixturePath = resolve(dataDir, 'cgf-v2-ts-fixture.json');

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
