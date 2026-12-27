/**
 * Face fixtures for the naturalness review: different people, sizes and shapes the edit engine must
 * handle without producing a weird result.
 */
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import type { CapturedView, FaceModel, ScanResult } from '../core/types';
import { createSampleFace } from '../reconstruct';
import { reconstruct } from '../reconstruct/reconstruct';
import { mulberry32 } from '../reconstruct/math';
import { makeTrueFace, renderImage, renderLandmarks, uvPattern } from '../reconstruct/testing/synth';
import { asymmetricCanonical, makeModel, scaledCanonical } from './naturalnessHarness';

const IDENTITY = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

/** Synthetic 7-view phone scan of the synthetic "true" face (same recipe as src/integration.test.ts). */
export function syntheticScan(): ScanResult {
  const W = 480, H = 640;
  const face = makeTrueFace();
  const rand = mulberry32(77);
  const poses: [number, number][] = [[0, 0], [-30, 0], [-15, 0], [15, 0], [30, 0], [0, 12], [0, -10]];
  const views: CapturedView[] = poses.map(([yaw, pitch], k) => {
    const v = renderLandmarks(face, yaw, pitch, { width: W, height: H, pxPerCm: 26, noiseXYpx: 0.4, noiseZpx: 6, rand });
    return {
      id: `v${k}`, image: renderImage(face, v.sim, W, H, uvPattern), landmarks: v.landmarks, transform: IDENTITY,
      yawDeg: yaw, pitchDeg: pitch, rollDeg: 0, sharpness: 120 - k, brightness: 140, timestamp: k * 100,
    };
  });
  return { views, frontalIndex: 0, source: 'scan' };
}

export interface NamedFace { name: string; model: FaceModel; symmetric: boolean }

/** Faces that need no async work. */
export function staticFaces(): NamedFace[] {
  return [
    { name: 'canonical', model: makeModel(new Float32Array(CANONICAL_POSITIONS)), symmetric: true },
    { name: 'sample', model: createSampleFace(), symmetric: false },
    { name: 'synthetic-true', model: makeModel(Float32Array.from(makeTrueFace()), 'scan'), symmetric: false },
    { name: 'canonical-0.8x', model: makeModel(scaledCanonical(0.8)), symmetric: true },
    { name: 'canonical-1.25x', model: makeModel(scaledCanonical(1.25)), symmetric: true },
    { name: 'asymmetric', model: makeModel(asymmetricCanonical()), symmetric: false },
  ];
}

/** All faces including one produced by the real reconstruction pipeline from a synthetic scan. */
export async function allFaces(): Promise<NamedFace[]> {
  const reconstructed = await reconstruct(syntheticScan());
  return [...staticFaces(), { name: 'reconstructed', model: reconstructed, symmetric: false }];
}
