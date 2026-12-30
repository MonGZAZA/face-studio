import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  parseCgfV13_2GlrTensors,
  runCgfNetV13_2ForwardCore,
  runCgfNetV13_2WithTopologyGuard,
  type CgfV13_2TensorSpecDoc,
} from '../cgfNetV13_2Glr';
import { localJacobianTopologyGuard, localJacobianTopologyGuardWithRingLists } from '../cgfNet';
import { decodeFloat16 } from '../cgfNetProd';

interface InputSupplement {
  samples: Array<{ subjectId: number; xGeom: number[]; sh9Summary: number[]; x0CmFlat: number[] }>;
}

interface TorchReference {
  tensorCountVerifiedAgainstCheckpoint: number;
  device: string;
  cudaOperationsInvoked: boolean;
  samples: Array<{ subjectId: number; rawMeshCmFlat: number[]; alphaGauge: number; zRrr: number[]; nasalDelta: number[] }>;
}

interface FinalGoldenFixture {
  samples: Array<{ subjectId: number; expectedMeshCmFlat: number[] }>;
}

interface PublicTopologyMeta {
  tensors: Record<string, { offset: number; length: number; shape: number[]; dtype: string }>;
  model: { triangles: number[][] };
}

describe('CGF-Net v13.2 exported Float16 core', () => {
  const root = process.cwd();
  const ready = resolve(root, 'artifacts/cgf_v13_2_glr/READY_FOR_BROWSER');
  const referencePath = resolve(root, 'artifacts/agent2_fp16_litert/v13_2_torch_core_reference.json');
  const supplementPath = resolve(root, 'artifacts/agent2_fp16_litert/v13_2_golden_inputs_supplement.json');
  const hasLocalParityInputs = [
    resolve(ready, 'tensor_spec.json'),
    resolve(ready, 'cgf-net-v13.2-glr.bin'),
    resolve(ready, 'golden_parity_fixture.json'),
    referencePath,
    supplementPath,
  ].every(existsSync);

  it.skipIf(!hasLocalParityInputs)('matches an independent CPU PyTorch forward core before postprocessing', () => {
    const spec = JSON.parse(readFileSync(resolve(ready, 'tensor_spec.json'), 'utf8')) as CgfV13_2TensorSpecDoc;
    const bin = readFileSync(resolve(ready, 'cgf-net-v13.2-glr.bin'));
    const weights = parseCgfV13_2GlrTensors(spec, new Uint8Array(bin.buffer, bin.byteOffset, bin.byteLength).slice().buffer);
    const inputs = JSON.parse(readFileSync(supplementPath, 'utf8')) as InputSupplement;
    const torch = JSON.parse(readFileSync(referencePath, 'utf8')) as TorchReference;
    const finalGolden = JSON.parse(readFileSync(resolve(ready, 'golden_parity_fixture.json'), 'utf8')) as FinalGoldenFixture;

    expect(torch.tensorCountVerifiedAgainstCheckpoint).toBe(24);
    expect(torch.device).toBe('cpu');
    expect(torch.cudaOperationsInvoked).toBe(false);
    expect(torch.samples).toHaveLength(inputs.samples.length);

    const sampleErrorsMm: Array<{
      subjectId: number;
      maxVertexErrorMm: number;
      rmsVertexErrorMm: number;
      alphaGaugeAbsDelta: number;
      zRrrMaxAbsDelta: number;
      nasalDeltaMaxAbsDelta: number;
      rawCoreVsFinalGoldenMaxVertexMm: number;
      rawCoreVsFinalGoldenRmsVertexMm: number;
    }> = [];
    for (const input of inputs.samples) {
      const expected = torch.samples.find((row) => row.subjectId === input.subjectId);
      expect(expected).toBeDefined();
      const actual = runCgfNetV13_2ForwardCore(input, weights);
      let maxVertexErrorMm = 0;
      let sumSqMm = 0;
      let rawCoreVsFinalGoldenMaxVertexMm = 0;
      let rawCoreVsFinalGoldenSumSqMm = 0;
      const finalExpected = finalGolden.samples.find((row) => row.subjectId === input.subjectId);
      expect(finalExpected).toBeDefined();
      let zRrrMaxAbsDelta = 0;
      let nasalDeltaMaxAbsDelta = 0;
      for (let i = 0; i < actual.zRrr.length; i += 1) {
        zRrrMaxAbsDelta = Math.max(zRrrMaxAbsDelta, Math.abs(actual.zRrr[i]! - expected!.zRrr[i]!));
      }
      for (let i = 0; i < actual.nasalDelta.length; i += 1) {
        nasalDeltaMaxAbsDelta = Math.max(nasalDeltaMaxAbsDelta, Math.abs(actual.nasalDelta[i]! - expected!.nasalDelta[i]!));
      }
      for (let vertex = 0; vertex < 468; vertex += 1) {
        let distanceSqCm = 0;
        for (let axis = 0; axis < 3; axis += 1) {
          const index = vertex * 3 + axis;
          const deltaCm = actual.meshCmFlat[index]! - expected!.rawMeshCmFlat[index]!;
          distanceSqCm += deltaCm * deltaCm;
        }
        const distanceMm = Math.sqrt(distanceSqCm) * 10;
        maxVertexErrorMm = Math.max(maxVertexErrorMm, distanceMm);
        sumSqMm += distanceMm * distanceMm;

        let finalDistanceSqCm = 0;
        for (let axis = 0; axis < 3; axis += 1) {
          const index = vertex * 3 + axis;
          const deltaCm = actual.meshCmFlat[index]! - finalExpected!.expectedMeshCmFlat[index]!;
          finalDistanceSqCm += deltaCm * deltaCm;
        }
        const finalDistanceMm = Math.sqrt(finalDistanceSqCm) * 10;
        rawCoreVsFinalGoldenMaxVertexMm = Math.max(rawCoreVsFinalGoldenMaxVertexMm, finalDistanceMm);
        rawCoreVsFinalGoldenSumSqMm += finalDistanceMm * finalDistanceMm;
      }
      sampleErrorsMm.push({
        subjectId: input.subjectId,
        maxVertexErrorMm,
        rmsVertexErrorMm: Math.sqrt(sumSqMm / 468),
        alphaGaugeAbsDelta: Math.abs(actual.alphaGauge - expected!.alphaGauge),
        zRrrMaxAbsDelta,
        nasalDeltaMaxAbsDelta,
        rawCoreVsFinalGoldenMaxVertexMm,
        rawCoreVsFinalGoldenRmsVertexMm: Math.sqrt(rawCoreVsFinalGoldenSumSqMm / 468),
      });
      expect(Math.abs(actual.alphaGauge - expected!.alphaGauge)).toBeLessThan(1e-6);
    }

    const maxErrorMm = Math.max(...sampleErrorsMm.map((row) => row.maxVertexErrorMm));
    writeFileSync(resolve(root, 'artifacts/agent2_fp16_litert/v13_2_ts_core_parity_metrics.json'), `${JSON.stringify({
      comparison: 'TypeScript raw v13.2 forward core vs independent CPU PyTorch raw forward core',
      modelBundleSha256: '194b7f18f45d5014d670cab4f9d73d65354f7aa04eabbb61a5be1c5f937aab59',
      device: 'cpu',
      cudaOperationsInvoked: false,
      sampleCount: sampleErrorsMm.length,
      maxVertexErrorMm: maxErrorMm,
      finalFixtureStage: 'final fixture includes EIV calibration and localized topology guard; the TS output below is raw core only',
      samples: sampleErrorsMm,
    }, null, 2)}\n`);
    expect(maxErrorMm, JSON.stringify({ sampleErrorsMm, maxErrorMm })).toBeLessThan(1e-4);
  });

  it.skipIf(!hasLocalParityInputs)('applies the documented localized topology guard to all three golden subjects', () => {
    const spec = JSON.parse(readFileSync(resolve(ready, 'tensor_spec.json'), 'utf8')) as CgfV13_2TensorSpecDoc;
    const bin = readFileSync(resolve(ready, 'cgf-net-v13.2-glr.bin'));
    const weights = parseCgfV13_2GlrTensors(spec, new Uint8Array(bin.buffer, bin.byteOffset, bin.byteLength).slice().buffer);
    const inputs = JSON.parse(readFileSync(supplementPath, 'utf8')) as InputSupplement;
    const finalGolden = JSON.parse(readFileSync(resolve(ready, 'golden_parity_fixture.json'), 'utf8')) as FinalGoldenFixture;
    const topologyMeta = JSON.parse(readFileSync(resolve(root, 'public/models/cgf-net-v11.2.meta.json'), 'utf8')) as PublicTopologyMeta;
    const topologyBin = readFileSync(resolve(root, 'public/models/cgf-net-v11.2.bin'));
    const adjMeta = topologyMeta.tensors.adj1Ring;
    expect(topologyMeta.model.triangles).toHaveLength(898);
    expect(adjMeta.shape).toEqual([468, 468]);
    const adjView = new DataView(topologyBin.buffer, topologyBin.byteOffset, topologyBin.byteLength);
    const adj1Ring = Array.from({ length: 468 }, (_, row) => Array.from({ length: 468 }, (_, col) =>
      decodeFloat16(adjView.getUint16(adjMeta.offset + (row * 468 + col) * 2, true))));
    const topology = { triangles: topologyMeta.model.triangles, adj1Ring };
    const ringLists = adj1Ring.map((row) => {
      const neighbors: number[] = [];
      for (let vertex = 0; vertex < row.length; vertex++) if (row[vertex]! > 0) neighbors.push(vertex);
      return neighbors;
    });

    const sampleMetrics: Array<{
      subjectId: number;
      guardRetention: number;
      guardFlipsVsStage1: number;
      rawCoreVsFinalRmsVertexMm: number;
      guardedCoreVsFinalRmsVertexMm: number;
      guardedCoreVsFinalMaxVertexMm: number;
      measuredRuns: number;
      forwardCoreP50Ms: number;
      forwardCoreP95Ms: number;
      guardFromMatrixP50Ms: number;
      guardFromMatrixP95Ms: number;
      guardWithCompiledRingsP50Ms: number;
      guardWithCompiledRingsP95Ms: number;
      forwardPlusGuardP50Ms: number;
      forwardPlusGuardP95Ms: number;
    }> = [];
    for (const input of inputs.samples) {
      const expected = finalGolden.samples.find((row) => row.subjectId === input.subjectId);
      expect(expected).toBeDefined();
      for (let warmup = 0; warmup < 3; warmup++) runCgfNetV13_2WithTopologyGuard(input, weights, topology);
      const base = Array.from({ length: 468 }, (_, vertex) => [
        input.x0CmFlat[vertex * 3]!, input.x0CmFlat[vertex * 3 + 1]!, input.x0CmFlat[vertex * 3 + 2]!,
      ]);
      const deltaFor = (mesh: Float32Array) => Array.from({ length: 468 }, (_, vertex) => [
        mesh[vertex * 3]! - base[vertex]![0]!,
        mesh[vertex * 3 + 1]! - base[vertex]![1]!,
        mesh[vertex * 3 + 2]! - base[vertex]![2]!,
      ]);
      const forwardTimingsMs: number[] = [];
      const guardFromMatrixTimingsMs: number[] = [];
      const guardCompiledTimingsMs: number[] = [];
      const totalTimingsMs: number[] = [];
      let output: ReturnType<typeof runCgfNetV13_2WithTopologyGuard> | undefined;
      for (let run = 0; run < 30; run++) {
        let start = performance.now();
        const coreOutput = runCgfNetV13_2ForwardCore(input, weights);
        forwardTimingsMs.push(performance.now() - start);
        const delta = deltaFor(coreOutput.meshCmFlat);
        start = performance.now();
        const matrixGuard = localJacobianTopologyGuard(base, delta, topology.triangles, topology.adj1Ring, 0.1, 12);
        guardFromMatrixTimingsMs.push(performance.now() - start);
        start = performance.now();
        const compiledGuard = localJacobianTopologyGuardWithRingLists(base, delta, topology.triangles, ringLists, 0.1, 12);
        guardCompiledTimingsMs.push(performance.now() - start);
        expect(compiledGuard.positions).toEqual(matrixGuard.positions);
        expect(compiledGuard.retention).toBe(matrixGuard.retention);
        expect(compiledGuard.flips).toBe(matrixGuard.flips);
        start = performance.now();
        const guardedOutput = runCgfNetV13_2WithTopologyGuard(input, weights, topology);
        totalTimingsMs.push(performance.now() - start);
        output = guardedOutput;
      }
      expect(output).toBeDefined();
      const sortedForward = [...forwardTimingsMs].sort((a, b) => a - b);
      const sortedGuardFromMatrix = [...guardFromMatrixTimingsMs].sort((a, b) => a - b);
      const sortedGuardCompiled = [...guardCompiledTimingsMs].sort((a, b) => a - b);
      const sortedTotal = [...totalTimingsMs].sort((a, b) => a - b);
      let rawSqSumMm = 0;
      let guardedSqSumMm = 0;
      let guardedMaxVertexMm = 0;
      for (let vertex = 0; vertex < 468; vertex++) {
        let rawSqCm = 0;
        let guardedSqCm = 0;
        for (let axis = 0; axis < 3; axis++) {
          const index = vertex * 3 + axis;
          const rawDeltaCm = output!.meshCmFlat[index]! - expected!.expectedMeshCmFlat[index]!;
          const guardedDeltaCm = output!.guardedMeshCmFlat[index]! - expected!.expectedMeshCmFlat[index]!;
          rawSqCm += rawDeltaCm * rawDeltaCm;
          guardedSqCm += guardedDeltaCm * guardedDeltaCm;
        }
        const rawMm = Math.sqrt(rawSqCm) * 10;
        const guardedMm = Math.sqrt(guardedSqCm) * 10;
        rawSqSumMm += rawMm * rawMm;
        guardedSqSumMm += guardedMm * guardedMm;
        guardedMaxVertexMm = Math.max(guardedMaxVertexMm, guardedMm);
      }
      sampleMetrics.push({
        subjectId: input.subjectId,
        guardRetention: output!.guardRetention,
        guardFlipsVsStage1: output!.guardFlips,
        rawCoreVsFinalRmsVertexMm: Math.sqrt(rawSqSumMm / 468),
        guardedCoreVsFinalRmsVertexMm: Math.sqrt(guardedSqSumMm / 468),
        guardedCoreVsFinalMaxVertexMm: guardedMaxVertexMm,
        measuredRuns: forwardTimingsMs.length,
        forwardCoreP50Ms: sortedForward[Math.floor(sortedForward.length * 0.5)]!,
        forwardCoreP95Ms: sortedForward[Math.ceil(sortedForward.length * 0.95) - 1]!,
        guardFromMatrixP50Ms: sortedGuardFromMatrix[Math.floor(sortedGuardFromMatrix.length * 0.5)]!,
        guardFromMatrixP95Ms: sortedGuardFromMatrix[Math.ceil(sortedGuardFromMatrix.length * 0.95) - 1]!,
        guardWithCompiledRingsP50Ms: sortedGuardCompiled[Math.floor(sortedGuardCompiled.length * 0.5)]!,
        guardWithCompiledRingsP95Ms: sortedGuardCompiled[Math.ceil(sortedGuardCompiled.length * 0.95) - 1]!,
        forwardPlusGuardP50Ms: sortedTotal[Math.floor(sortedTotal.length * 0.5)]!,
        forwardPlusGuardP95Ms: sortedTotal[Math.ceil(sortedTotal.length * 0.95) - 1]!,
      });
      expect(output!.guardFlips, `subject ${input.subjectId} must have zero Stage-1-relative flips`).toBe(0);
    }
    writeFileSync(resolve(root, 'artifacts/agent2_fp16_litert/v13_2_ts_guard_metrics.json'), `${JSON.stringify({
      guard: 'repository localJacobianTopologyGuard; minRatio=0.1, steps=12, fallback=64',
      topologySource: 'public/models/cgf-net-v11.2 meta triangles + adj1Ring; canonical 468 topology',
      comparison: 'guarded raw v13.2 TS core vs final golden fixture; EIV is not applied',
      timing: '30 synchronous local Node CPU runs per subject after 3 combined warmups; reports forward, matrix-built guard, precompiled-ring guard, and combined p50/p95; excludes file read and tensor decode',
      samples: sampleMetrics,
    }, null, 2)}\n`);
  });
});
