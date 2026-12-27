import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  _resetCgfModelCacheForTest,
  maybeApplyCgfNetV10,
  selectFivePoseDiverseViews,
} from './cgfProduction';
import { parseCgfBinaryModel, type CgfBinaryMetaDoc } from '../research/cgfNetProd';
import { fuseShape, type ViewObservation } from './fusion';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { MESH_VERTEX_COUNT } from '../core/types';

function makeSyntheticObs(yawDeg: number, count = MESH_VERTEX_COUNT): ViewObservation {
  const rad = (yawDeg * Math.PI) / 180;
  const c = Math.cos(rad), s = Math.sin(rad);
  const lm = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const x = CANONICAL_POSITIONS[i * 3];
    const y = CANONICAL_POSITIONS[i * 3 + 1];
    const z = CANONICAL_POSITIONS[i * 3 + 2];
    const rx = c * x + s * z;
    const rz = -s * x + c * z;
    lm[i * 3] = 0.5 + rx * 0.025;
    lm[i * 3 + 1] = 0.5 - y * 0.025;
    lm[i * 3 + 2] = -rz * 0.025;
  }
  return { landmarks: lm, width: 640, height: 640, weight: 1 };
}

describe('cgfProduction', () => {
  it('selects 5 pose-diverse views starting with the frontal reference', () => {
    const poses = [
      { yawDeg: 0, pitchDeg: 0 },
      { yawDeg: 2, pitchDeg: 0 },
      { yawDeg: -25, pitchDeg: 0 },
      { yawDeg: 25, pitchDeg: 0 },
      { yawDeg: -45, pitchDeg: 0 },
      { yawDeg: 45, pitchDeg: 0 },
      { yawDeg: 0, pitchDeg: 18 },
    ];
    const pick = selectFivePoseDiverseViews(poses, 0);
    expect(pick).toHaveLength(5);
    expect(pick[0]).toBe(0);
    expect(pick).toContain(4);
    expect(pick).toContain(5);
  });

  it('falls back cleanly to baseline when fewer than 5 views are supplied', async () => {
    const obs = [makeSyntheticObs(0), makeSyntheticObs(-20), makeSyntheticObs(20)];
    const fused = fuseShape(obs, { perspective: false });
    const res = await maybeApplyCgfNetV10(obs, fused, 0, false, null);
    expect(res.engine).toBe('baseline');
    expect(res.positions).toBe(fused.positions);
    expect(res.statsPatch.engine).toBe('baseline');
  });

  it('falls back cleanly to baseline when production weights are unavailable', async () => {
    _resetCgfModelCacheForTest(null);
    const obs = [-35, -18, 0, 18, 35].map((y) => makeSyntheticObs(y));
    const fused = fuseShape(obs, { perspective: false });
    const res = await maybeApplyCgfNetV10(obs, fused, 2, false, null);
    expect(res.engine).toBe('baseline');
    expect(res.positions).toBe(fused.positions);
  });

  const metaPath = resolve('public/models/cgf-net-v11.2.meta.json');
  const binPath = resolve('public/models/cgf-net-v11.2.bin');
  it.skipIf(!existsSync(metaPath) || !existsSync(binPath))(
    'runs real shipped CGF-Net v11.2 Float16 binary weights end-to-end and respects baseline override',
    async () => {
      const meta = JSON.parse(readFileSync(metaPath, 'utf-8')) as CgfBinaryMetaDoc;
      const binBuf = readFileSync(binPath);
      const ab = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
      const model = parseCgfBinaryModel(meta, ab);

      const obs = [-35, -18, 0, 18, 35].map((y) => makeSyntheticObs(y));
      const fused = fuseShape(obs, { perspective: false });

      const res = await maybeApplyCgfNetV10(obs, fused, 2, false, model, undefined, 'cgf-net-v10');
      expect(res.engine).toBe('cgf-net-v10');
      expect(res.positions.length).toBe(MESH_VERTEX_COUNT * 3);
      for (let i = 0; i < res.positions.length; i++) {
        expect(Number.isFinite(res.positions[i])).toBe(true);
      }
      const cm = res.statsPatch.clinicalMetrics;
      expect(cm).toBeDefined();
      expect(cm!.cleanViewsUsed).toBeGreaterThanOrEqual(3);
      expect(Number.isFinite(cm!.alarWidthMm)).toBe(true);
      expect(Number.isFinite(cm!.icdMm)).toBe(true);
      expect(Number.isFinite(cm!.tipProjectionMm)).toBe(true);
      expect(cm!.conformalQ90Mm).toBeGreaterThan(0);

      const base = await maybeApplyCgfNetV10(obs, fused, 2, false, model, undefined, 'baseline');
      expect(base.engine).toBe('baseline');
      expect(base.positions).toBe(fused.positions);
    },
  );
});
