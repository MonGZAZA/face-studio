import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  _resetCgfModelCacheForTest,
  maybeApplyCgfNetV10,
  selectFivePoseDiverseViews,
  type CgfV12_1Overlay,
} from './cgfProduction';
import { parseCgfV12_1Sh9Head } from '../research/cgfNet';
import { countTriangleFlips, parseCgfBinaryModel, type CgfBinaryMetaDoc } from '../research/cgfNetProd';
import { fuseShape, type ViewObservation } from './fusion';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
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

  const v121MetaPath = resolve('public/models/cgf-net-v12.1.meta.json');
  const v121BinPath = resolve('public/models/cgf-net-v12.1.bin');
  it.skipIf(!existsSync(metaPath) || !existsSync(binPath) || !existsSync(v121MetaPath) || !existsSync(v121BinPath))(
    'activates CGF-Net v12.1 overlay with dual-reference 0/0/0 triangle flips and conformal params',
    async () => {
      const meta = JSON.parse(readFileSync(metaPath, 'utf-8')) as CgfBinaryMetaDoc;
      const binBuf = readFileSync(binPath);
      const ab = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
      const model = parseCgfBinaryModel(meta, ab);

      const v121Meta = JSON.parse(readFileSync(v121MetaPath, 'utf-8')) as CgfV12_1Overlay['meta'];
      const v121Buf = readFileSync(v121BinPath);
      const v121Ab = v121Buf.buffer.slice(v121Buf.byteOffset, v121Buf.byteOffset + v121Buf.byteLength);
      expect(v121Meta.dualReferenceZeroFlipGuard).toBe(true);
      expect(v121Meta.conformalParams).toBeDefined();
      const sh9Head = parseCgfV12_1Sh9Head(v121Meta, v121Ab);
      const overlay: CgfV12_1Overlay = {
        meta: v121Meta,
        sh9Head,
        conformalParams: v121Meta.conformalParams
          ? {
              beta0: v121Meta.conformalParams.beta0,
              betaOodShift: v121Meta.conformalParams.beta_ood_shift,
              betaYawDeficit: v121Meta.conformalParams.beta_yaw_deficit,
              betaLtsDrop: v121Meta.conformalParams.beta_lts_drop,
              q90Mult: v121Meta.conformalParams.q90_mult,
              clipMinMm: v121Meta.conformalParams.clip_min_mm,
              clipMaxMm: v121Meta.conformalParams.clip_max_mm,
            }
          : undefined,
      };

      const obs = [-35, -18, 0, 18, 35].map((y) => makeSyntheticObs(y));
      const fused = fuseShape(obs, { perspective: false });
      const res = await maybeApplyCgfNetV10(obs, fused, 2, false, model, undefined, 'cgf-net-v10', overlay);
      expect(res.engine).toBe('cgf-net-v10');

      const tris: number[][] = [];
      for (let f = 0; f < CANONICAL_TRIANGLES.length; f += 3) {
        tris.push([CANONICAL_TRIANGLES[f], CANONICAL_TRIANGLES[f + 1], CANONICAL_TRIANGLES[f + 2]]);
      }
      const canon: number[][] = [];
      const b0: number[][] = [];
      const pred: number[][] = [];
      for (let i = 0; i < MESH_VERTEX_COUNT; i++) {
        canon.push([CANONICAL_POSITIONS[i * 3], CANONICAL_POSITIONS[i * 3 + 1], CANONICAL_POSITIONS[i * 3 + 2]]);
        b0.push([fused.positions[i * 3], fused.positions[i * 3 + 1], fused.positions[i * 3 + 2]]);
        pred.push([res.positions[i * 3], res.positions[i * 3 + 1], res.positions[i * 3 + 2]]);
      }
      expect(countTriangleFlips(pred, canon, tris)).toBe(0);
      expect(countTriangleFlips(pred, b0, tris)).toBe(0);
      expect(res.statsPatch.conformalQ90Mm).toBeGreaterThanOrEqual(4.0);
      expect(res.statsPatch.conformalQ90Mm).toBeLessThanOrEqual(20.0);
    },
  );
});
