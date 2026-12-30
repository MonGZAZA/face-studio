/**
 * Clean typed adapter layer over Agent 4's verified `src/modules_v2/` toolkit.
 * Keeps `src/modules_v2/*` and `src/reconstruct/*` completely untouched while
 * exposing off-main-thread reconstruction, watertight .GLB/.OBJ export,
 * upper-cranium trimmed ICP scan comparison, and seamless TextureBakeWorker.
 */
import type { RGBAImage } from '../core/image';
import type { FaceModel, ScanResult } from '../core/types';
import type { EngineMode } from '../reconstruct/cgfProduction';
import { reconstruct } from '../reconstruct/reconstruct';
import {
  transferableScanCopy,
  type ReconstructionRequest,
  type WorkerResponse,
} from '../modules_v2/autoCapture/reconstructWorker';
import { exportGlb, exportObj } from '../modules_v2/exporters';
import {
  registerStableCranium,
  surfaceChange,
  upperCraniumStableMask,
} from '../modules_v2/scanCompare';
import {
  approximateViewFromPose,
  type TextureView,
} from '../modules_v2/textureBaker';
import { TextureBakeWorker } from '../modules_v2/textureBaker/workerClient';

/** Zero-copy off-main-thread reconstruction via `modules_v2/autoCapture/reconstructWorker.ts`. */
export function reconstructViaV2Worker(
  scan: ScanResult,
  onProgress?: (stage: string, fraction: number) => void,
  engine?: EngineMode,
): Promise<FaceModel> {
  if (typeof Worker === 'undefined' || typeof document === 'undefined') {
    return reconstruct(scan, onProgress, { engine });
  }
  return new Promise<FaceModel>((resolve, reject) => {
    let worker: Worker | null = null;
    try {
      worker = new Worker(
        new URL('../modules_v2/autoCapture/reconstructWorker.ts', import.meta.url),
        { type: 'module' },
      );
    } catch {
      reconstruct(scan, onProgress, { engine }).then(resolve, reject);
      return;
    }

    const cleanup = () => {
      if (worker) {
        worker.terminate();
        worker = null;
      }
    };

    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      if (msg.type === 'progress') {
        onProgress?.(msg.stage, msg.fraction);
      } else if (msg.type === 'reconstructed') {
        cleanup();
        resolve(msg.model);
      } else if (msg.type === 'error') {
        cleanup();
        reconstruct(scan, onProgress, { engine }).then(resolve, reject);
      }
    };

    worker.onerror = () => {
      cleanup();
      reconstruct(scan, onProgress, { engine }).then(resolve, reject);
    };

    void transferableScanCopy(scan).then(
      ({ scan: copied, transfer }) => {
        if (!worker) return;
        const req: ReconstructionRequest = {
          id: Date.now(),
          type: 'reconstruct',
          scan: copied,
          engine,
        };
        worker.postMessage(req, transfer);
      },
      () => {
        cleanup();
        reconstruct(scan, onProgress, { engine }).then(resolve, reject);
      },
    );
  });
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Export watertight binary `.GLB` via `src/modules_v2/exporters`. */
export function exportWatertightGlbBytes(
  positions: ArrayLike<number>,
  triangles: ArrayLike<number>,
): { buffer: ArrayBuffer; elapsedMs: number } {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const buffer = exportGlb({ positions, triangles });
  const elapsedMs = Math.round(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) * 10) / 10;
  return { buffer, elapsedMs };
}

export function downloadWatertightGlb(
  positions: ArrayLike<number>,
  triangles: ArrayLike<number>,
  filename = 'face-studio-watertight.glb',
): { bytes: number; elapsedMs: number } {
  const { buffer, elapsedMs } = exportWatertightGlbBytes(positions, triangles);
  triggerBlobDownload(new Blob([buffer], { type: 'model/gltf-binary' }), filename);
  return { bytes: buffer.byteLength, elapsedMs };
}

/** Export watertight ASCII `.OBJ` via `src/modules_v2/exporters`. */
export function exportWatertightObjText(
  positions: ArrayLike<number>,
  triangles: ArrayLike<number>,
): { text: string; elapsedMs: number } {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const text = exportObj({ positions, triangles });
  const elapsedMs = Math.round(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) * 10) / 10;
  return { text, elapsedMs };
}

export function downloadWatertightObj(
  positions: ArrayLike<number>,
  triangles: ArrayLike<number>,
  filename = 'face-studio-watertight.obj',
): { bytes: number; elapsedMs: number } {
  const { text, elapsedMs } = exportWatertightObjText(positions, triangles);
  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
  triggerBlobDownload(blob, filename);
  return { bytes: blob.size, elapsedMs };
}

function computeVertexNormalsFlat(positions: ArrayLike<number>, triangles: ArrayLike<number>): Float64Array {
  const n = Math.floor(positions.length / 3);
  const out = new Float64Array(n * 3);
  for (let i = 0; i < triangles.length; i += 3) {
    const a = triangles[i];
    const b = triangles[i + 1];
    const c = triangles[i + 2];
    const ax = positions[a * 3], ay = positions[a * 3 + 1], az = positions[a * 3 + 2];
    const ux = positions[b * 3] - ax, uy = positions[b * 3 + 1] - ay, uz = positions[b * 3 + 2] - az;
    const vx = positions[c * 3] - ax, vy = positions[c * 3 + 1] - ay, vz = positions[c * 3 + 2] - az;
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    for (const idx of [a, b, c]) {
      out[idx * 3] += nx;
      out[idx * 3 + 1] += ny;
      out[idx * 3 + 2] += nz;
    }
  }
  for (let i = 0; i < n; i++) {
    const len = Math.hypot(out[i * 3], out[i * 3 + 1], out[i * 3 + 2]) || 1;
    out[i * 3] /= len;
    out[i * 3 + 1] /= len;
    out[i * 3 + 2] /= len;
  }
  return out;
}

export interface ScanComparisonSummary {
  rmsMm: number;
  meanAbsMm: number;
  bridgeDeltaMm: number;
  tipDeltaMm: number;
  alarDeltaMm: number;
  signedMm: Float32Array;
}

/**
 * Align `prevPositionsCm` onto `currPositionsCm` via Upper-Cranium Trimmed ICP
 * (`src/modules_v2/scanCompare`) and return signed millimeter deltas.
 */
export function compareScansUpperCranium(
  prevPositionsCm: ArrayLike<number>,
  currPositionsCm: ArrayLike<number>,
  triangles: ArrayLike<number>,
): ScanComparisonSummary {
  const n = Math.floor(currPositionsCm.length / 3);
  const prevMm = new Float64Array(n * 3);
  const currMm = new Float64Array(n * 3);
  for (let i = 0; i < n * 3; i++) {
    prevMm[i] = prevPositionsCm[i] * 10;
    currMm[i] = currPositionsCm[i] * 10;
  }
  const mask = upperCraniumStableMask(n, {
    forehead: [10, 151, 9],
    nasion: [6, 168],
    orbitalRim: [33, 133, 263, 362],
  });
  const normals = computeVertexNormalsFlat(currMm, triangles);
  const icp = registerStableCranium(
    { points: prevMm, stable: mask },
    { points: currMm, stable: mask, normals },
    { iterations: 20, trimFraction: 0.2 },
  );
  const diff = surfaceChange(icp.aligned, { points: currMm, normals });
  const distPair = (pts: ArrayLike<number>, a: number, b: number) =>
    Math.hypot(
      pts[a * 3] - pts[b * 3],
      pts[a * 3 + 1] - pts[b * 3 + 1],
      pts[a * 3 + 2] - pts[b * 3 + 2],
    );
  const alarDeltaMm = distPair(currMm, 129, 358) - distPair(icp.aligned, 129, 358);
  return {
    rmsMm: Math.round(icp.rmsMm * 1000) / 1000,
    meanAbsMm: Math.round(diff.meanAbsoluteMm * 1000) / 1000,
    bridgeDeltaMm: Math.round(-diff.signedMm[6] * 100) / 100,
    tipDeltaMm: Math.round(-diff.signedMm[1] * 100) / 100,
    alarDeltaMm: Math.round(alarDeltaMm * 100) / 100,
    signedMm: diff.signedMm,
  };
}

function pitchRadFromSimR(R: ArrayLike<number> | undefined): number {
  if (!R || R.length < 9) return 0;
  const r12 = Number(R[5]);
  const r22 = Number(R[8]);
  if (!Number.isFinite(r12) || !Number.isFinite(r22)) return 0;
  const pitch = Math.atan2(r12, Math.max(Math.abs(r22), 1e-4));
  return Number.isFinite(pitch) ? Math.max(-0.9, Math.min(0.9, pitch)) : 0;
}

/**
 * Build up to 5 pose-diverse calibrated pinhole `TextureView`s for `TextureBakeWorker`
 * from `model.hairViews`, falling back cleanly to the single frontal frame.
 */
export function buildTextureBakeViews(model: FaceModel): TextureView[] {
  const hairViews = model.hairViews ?? [];
  if (hairViews.length > 0) {
    // Pick up to 5 pose-diverse views sorted by yaw spread, keeping the most frontal first.
    const sorted = [...hairViews].sort((a, b) => Math.abs(a.yawDeg) - Math.abs(b.yawDeg));
    const chosen: typeof hairViews = [sorted[0]];
    const remaining = sorted.slice(1);
    while (chosen.length < 5 && remaining.length > 0) {
      let bestIdx = 0;
      let bestDist = -1;
      for (let i = 0; i < remaining.length; i++) {
        let minD = Infinity;
        for (const c of chosen) {
          minD = Math.min(minD, Math.abs(remaining[i].yawDeg - c.yawDeg));
        }
        if (minD > bestDist) {
          bestDist = minD;
          bestIdx = i;
        }
      }
      chosen.push(remaining.splice(bestIdx, 1)[0]);
    }
    return chosen.map((v, idx) => {
      const yawRad = (v.yawDeg * Math.PI) / 180;
      const pitchRad = pitchRadFromSimR(v.sim?.R);
      const distance =
        v.distanceCm !== undefined && Number.isFinite(v.distanceCm) && v.distanceCm > 5
          ? v.distanceCm
          : 50;
      const confidence = idx === 0 ? 1.0 : Math.max(0.4, 0.9 - Math.abs(v.yawDeg) / 180);
      return approximateViewFromPose(
        v.image.width,
        v.image.height,
        v.image.data,
        yawRad,
        pitchRad,
        { distance, confidence },
      );
    });
  }
  if (!model.frontal?.image) return [];
  return [
    approximateViewFromPose(
      model.frontal.image.width,
      model.frontal.image.height,
      model.frontal.image.data,
      0,
      0,
      { distance: 50, confidence: 1.0 },
    ),
  ];
}

/**
 * Attempt seamless multi-view Spherical-Harmonics UV bake via `TextureBakeWorker`
 * using up to 5 pose-diverse views from `model.hairViews` (with frontal fallback).
 * Cleanly falls back to `model.texture` when worker APIs are unavailable.
 */
export async function bakeSeamlessSkinTexture(
  model: FaceModel,
): Promise<{ texture: RGBAImage; elapsedMs: number; usedV2Worker: boolean; viewsUsed: number }> {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const views = buildTextureBakeViews(model);
  if (typeof Worker === 'undefined' || views.length === 0) {
    return { texture: model.texture, elapsedMs: 0, usedV2Worker: false, viewsUsed: views.length };
  }
  const worker = new TextureBakeWorker();
  try {
    const normals = computeVertexNormalsFlat(model.positions, model.triangles);
    const size = Math.min(model.texture.width, 512);
    const res = await worker.bake({
      textureSize: size,
      positions: model.positions,
      normals,
      triangles: model.triangles,
      uvs: model.uvs,
      views,
    });
    const elapsedMs = Math.round(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) * 10) / 10;
    return {
      texture: { width: res.width, height: res.height, data: new Uint8ClampedArray(res.rgba) },
      elapsedMs,
      usedV2Worker: true,
      viewsUsed: views.length,
    };
  } catch {
    return {
      texture: model.texture,
      elapsedMs: Math.round(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) * 10) / 10,
      usedV2Worker: false,
      viewsUsed: views.length,
    };
  } finally {
    worker.dispose();
  }
}
