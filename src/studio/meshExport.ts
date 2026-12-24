import type { FaceModel } from '../core/types';
import type { Metric } from '../analysis/metrics';

/** Stable pair identifier for the exact position and triangle arrays in both exports (not a security hash). */
function geometryFingerprint(positions: ArrayLike<number>, triangles: ArrayLike<number>): string {
  const values: string[] = [`v${positions.length / 3}`, `f${triangles.length / 3}`];
  for (let i = 0; i < positions.length; i++) {
    if (!Number.isFinite(positions[i])) throw new Error('Face mesh contains a non-finite coordinate');
    values.push(String(positions[i]));
  }
  for (let i = 0; i < triangles.length; i++) values.push(String(triangles[i]));
  const canonical = values.join('\n');
  let hash = 0xcbf29ce484222325n;
  for (let i = 0; i < canonical.length; i++) {
    hash ^= BigInt(canonical.charCodeAt(i));
    hash = BigInt.asUintN(64, hash * 0x100000001b3n);
  }
  return hash.toString(16).padStart(16, '0');
}

/** ASCII PLY export of one Face Studio mesh. Coordinates remain in centimetres. */
export function faceMeshPly(positions: ArrayLike<number>, triangles: ArrayLike<number>): string {
  if (positions.length % 3 !== 0 || triangles.length % 3 !== 0) throw new Error('Invalid face mesh arrays');
  const vertices = positions.length / 3;
  for (let i = 0; i < triangles.length; i++) if (triangles[i] >= vertices) throw new Error('Face mesh triangle index is out of bounds');
  const fingerprint = geometryFingerprint(positions, triangles);
  const lines = [
    'ply', 'format ascii 1.0', 'comment Face Studio mesh; xyz units are centimetres',
    `element vertex ${vertices}`, 'property float x', 'property float y', 'property float z',
    `element face ${triangles.length / 3}`, 'property list uchar int vertex_indices',
    `comment geometry-fingerprint fnv1a64:${fingerprint}`, 'end_header',
  ];
  for (let i = 0; i < positions.length; i += 3) lines.push(`${positions[i]} ${positions[i + 1]} ${positions[i + 2]}`);
  for (let i = 0; i < triangles.length; i += 3) lines.push(`3 ${triangles[i]} ${triangles[i + 1]} ${triangles[i + 2]}`);
  return `${lines.join('\n')}\n`;
}

export function faceMeasurementsJson(model: FaceModel, metrics: Metric[]): string {
  return JSON.stringify({
    format: 'Face Studio measurements v1',
    source: model.source,
    meshFile: 'face-studio-mesh.ply',
    measurementsDerivedFrom: 'the exported face-studio-mesh.ply vertex coordinates',
    geometryFingerprint: `fnv1a64:${geometryFingerprint(model.positions, model.triangles)}`,
    geometry: { vertices: model.positions.length / 3, triangles: model.triangles.length / 3, coordinateUnit: 'cm' },
    measurements: metrics.map(({ id, en, value, unit, range, approx }) => ({ id, name: en, value, unit, typicalRange: range, approximate: !!approx })),
    note: 'These are estimates from the reconstructed mesh. Reference ranges are descriptive and are not diagnostic targets.',
  }, null, 2) + '\n';
}

export function downloadText(text: string, filename: string, mime: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 4000);
}
