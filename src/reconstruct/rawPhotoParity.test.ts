import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { MESH_VERTEX_COUNT } from '../core/types';
import { parseCgfBinaryModel, type CgfBinaryMetaDoc } from '../research/cgfNetProd';
import {
  PHYSICAL_ALAR_SCALE,
  PHYSICAL_ICD_SCALE,
  buildCgfV10Input,
  computeConformalQ90Mm,
  maybeApplyCgfNetV10,
} from './cgfProduction';
import { fuseShape, type ViewObservation } from './fusion';

function makeSyntheticObs(
  yawDeg: number,
  width = 640,
  height = 640,
  pitchDeg = 0,
): ViewObservation {
  const yr = (yawDeg * Math.PI) / 180;
  const pr = (pitchDeg * Math.PI) / 180;
  const cy = Math.cos(yr), sy = Math.sin(yr);
  const cp = Math.cos(pr), sp = Math.sin(pr);
  const scalePx = 0.35 * Math.min(width, height) / 10;
  const lm = new Float32Array(MESH_VERTEX_COUNT * 3);
  for (let i = 0; i < MESH_VERTEX_COUNT; i++) {
    const x = CANONICAL_POSITIONS[i * 3];
    const y = CANONICAL_POSITIONS[i * 3 + 1];
    const z = CANONICAL_POSITIONS[i * 3 + 2];
    // Rotate canonical face by yaw (around Y) then pitch (around X)
    const x1 = cy * x + sy * z;
    const z1 = -sy * x + cy * z;
    const y2 = cp * y - sp * z1;
    const z2 = sp * y + cp * z1;
    lm[i * 3] = 0.5 + (x1 * scalePx) / width;
    lm[i * 3 + 1] = 0.5 - (y2 * scalePx) / height;
    lm[i * 3 + 2] = -(z2 * scalePx) / width;
  }
  return { landmarks: lm, width, height, weight: 1 };
}

describe('rawPhotoParity', () => {
  const metaPath = resolve('public/models/cgf-net-v11.2.meta.json');
  const binPath = resolve('public/models/cgf-net-v11.2.bin');

  it.skipIf(!existsSync(metaPath) || !existsSync(binPath))(
    'preserves W×H aspect ratio and produces consistent physical dimensions',
    async () => {
      const meta = JSON.parse(readFileSync(metaPath, 'utf-8')) as CgfBinaryMetaDoc;
      const binBuf = readFileSync(binPath);
      const model = parseCgfBinaryModel(
        meta,
        binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength),
      );
      expect(model).not.toBeNull();

      const yaws = [-35, -18, 0, 18, 35];
      const obsSquare = yaws.map((y) => makeSyntheticObs(y, 640, 640));
      const obsPortrait = yaws.map((y) => makeSyntheticObs(y, 667, 1024));

      const fusedSq = fuseShape(obsSquare, { perspective: false });
      const fusedPt = fuseShape(obsPortrait, { perspective: false });

      const resSq = await maybeApplyCgfNetV10(obsSquare, fusedSq, 2, false, model!, undefined, 'cgf-net-v10');
      const resPt = await maybeApplyCgfNetV10(obsPortrait, fusedPt, 2, false, model!, undefined, 'cgf-net-v10');

      expect(resSq.engine).toBe('cgf-net-v10');
      expect(resPt.engine).toBe('cgf-net-v10');

      const cmSq = resSq.statsPatch.clinicalMetrics!;
      const cmPt = resPt.statsPatch.clinicalMetrics!;
      expect(Math.abs(cmSq.icdMm - cmPt.icdMm)).toBeLessThan(0.25);
      expect(Math.abs(cmSq.alarWidthMm - cmPt.alarWidthMm)).toBeLessThan(0.5);
    },
  );

  it.skipIf(!existsSync(metaPath) || !existsSync(binPath))(
    'aligns camera rays d_ray = R[:, 2] with cache sign convention and z-scores continuous features',
    () => {
      const meta = JSON.parse(readFileSync(metaPath, 'utf-8')) as CgfBinaryMetaDoc;
      const binBuf = readFileSync(binPath);
      const model = parseCgfBinaryModel(
        meta,
        binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength),
      );
      expect(model).not.toBeNull();

      const yaws = [-35, -18, 0, 18, 35];
      const obs = yaws.map((y) => makeSyntheticObs(y, 667, 1024));
      const fused = fuseShape(obs, { perspective: false });
      const mLoo5 = obs.map((_, k) => {
        const sub = fuseShape(obs.filter((__, j) => j !== k), { perspective: false });
        return Array.from({ length: MESH_VERTEX_COUNT }, (__, i) => [
          sub.positions[i * 3],
          sub.positions[i * 3 + 1],
          sub.positions[i * 3 + 2],
        ]);
      });
      const input = buildCgfV10Input(obs, fused, mLoo5, model!);
      expect(input.d_rays).toHaveLength(5);
      // Center view ray points nearly along +Z
      expect(input.d_rays[2][2]).toBeGreaterThan(0.95);
      // Opposite yaw views have strictly opposite X ray signs matching R[:, 2]
      expect(input.d_rays[0][0] * input.d_rays[4][0]).toBeLessThan(-0.2);
      // Visibility stays bounded inside [0.03, 1.0]
      for (const row of input.vis) {
        for (const v of row) {
          expect(v).toBeGreaterThanOrEqual(0.03 - 1e-6);
          expect(v).toBeLessThanOrEqual(1.0 + 1e-6);
        }
      }
      // 20-D features stay finite and clamped within [-4, 4]
      for (const viewRegs of input.X) {
        for (const feat of viewRegs) {
          expect(feat).toHaveLength(20);
          for (const f of feat) {
            expect(Number.isFinite(f)).toBe(true);
            expect(Math.abs(f)).toBeLessThanOrEqual(4.0 + 1e-6);
          }
        }
      }
    },
  );

  it.skipIf(!existsSync(metaPath) || !existsSync(binPath))(
    'outputs realistic human physical clinical metrics and supports graceful N in {2, 3, 4, 5} coalitions',
    async () => {
      const meta = JSON.parse(readFileSync(metaPath, 'utf-8')) as CgfBinaryMetaDoc;
      const binBuf = readFileSync(binPath);
      const model = parseCgfBinaryModel(
        meta,
        binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength),
      );
      expect(model).not.toBeNull();

      expect(PHYSICAL_ICD_SCALE).toBeGreaterThan(0.7);
      expect(PHYSICAL_ICD_SCALE).toBeLessThan(0.85);
      expect(PHYSICAL_ALAR_SCALE).toBeGreaterThan(0.65);
      expect(PHYSICAL_ALAR_SCALE).toBeLessThan(0.82);

      const allObs = [-35, -18, 0, 18, 35].map((y) => makeSyntheticObs(y, 640, 640));
      for (const n of [2, 3, 4, 5]) {
        const sub = allObs.slice(0, n);
        const fused = fuseShape(sub, { perspective: false });
        const refIdx = Math.min(sub.length - 1, Math.floor(sub.length / 2));
        const res = await maybeApplyCgfNetV10(sub, fused, refIdx, false, model!, undefined, 'cgf-net-v10');

        expect(res.engine).toBe('cgf-net-v10');
        expect(res.positions.length).toBe(MESH_VERTEX_COUNT * 3);
        for (let i = 0; i < res.positions.length; i++) {
          expect(Number.isFinite(res.positions[i])).toBe(true);
        }
        const cm = res.statsPatch.clinicalMetrics!;
        expect(cm.icdMm).toBeGreaterThanOrEqual(26);
        expect(cm.icdMm).toBeLessThanOrEqual(38);
        // CANONICAL_POSITIONS has a narrower base alar width (35.72 mm vs 44.15 mm on RDF-232),
        // so after applying PHYSICAL_ALAR_SCALE (0.731608) the synthetic mesh reads ~26.7 mm.
        expect(cm.alarWidthMm).toBeGreaterThanOrEqual(25);
        expect(cm.alarWidthMm).toBeLessThanOrEqual(46);
      }

      // Baseline escape hatch still returns the untouched baseline mesh
      const fused5 = fuseShape(allObs, { perspective: false });
      const base = await maybeApplyCgfNetV10(allObs, fused5, 2, false, model!, undefined, 'baseline');
      expect(base.engine).toBe('baseline');
      expect(base.positions).toBe(fused5.positions);
    },
  );

  it('computes monotonic, bounded adaptive heteroscedastic conformalQ90Mm', () => {
    const qClean = computeConformalQ90Mm(0.95, 65, 5);
    const qOod = computeConformalQ90Mm(0.20, 65, 5);
    const qNarrow = computeConformalQ90Mm(0.95, 20, 5);
    const qDrop = computeConformalQ90Mm(0.95, 65, 3);
    for (const q of [qClean, qOod, qNarrow, qDrop]) {
      expect(Number.isFinite(q)).toBe(true);
      expect(q).toBeGreaterThanOrEqual(4.0);
      expect(q).toBeLessThanOrEqual(20.0);
    }
    expect(qOod).toBeGreaterThan(qClean);
    expect(qNarrow).toBeGreaterThan(qClean);
    expect(qDrop).toBeGreaterThan(qClean);
  });
});
