/**
 * Research runner: reconstruct Face Studio meshes from the exact two photos
 * used by UVFaceFusion/VGGTFace in the iBUG 3dMDLab external scan pilot.
 * The 3D references are loaded only by the separate evaluator.
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { fuseShape, type ViewObservation } from '../reconstruct/fusion';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { LM } from '../core/landmarks';

const ROOT = path.resolve(__dirname, '../..');
const INPUT = path.join(ROOT, 'research-data/3dmdlab-face-studio-landmarks.json');
const OUTPUT = path.join(ROOT, 'research-data/3dmdlab-face-studio-meshes.json');
const enabled = process.env.FACE_STUDIO_3DMD_BENCHMARK === '1' && fs.existsSync(INPUT);
type Row = { subject: number; view: number; imageSha256: string; width: number; height: number; landmarks: number[][] };

function distance(p: ArrayLike<number>, a: number, b: number): number {
  return Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1], p[a * 3 + 2] - p[b * 3 + 2]);
}

describe.runIf(enabled)('research: Face Studio on exact 3dMDLab photos', () => {
  it('writes two-view meshes and mesh-derived measurements for the external scan cohort', () => {
    const data = JSON.parse(fs.readFileSync(INPUT, 'utf8')) as { inputsSha256: string; rows: Row[] };
    const groups = new Map<number, Row[]>();
    for (const row of data.rows) groups.set(row.subject, [...(groups.get(row.subject) ?? []), row]);
    const subjects = [...groups.keys()].sort((a, b) => a - b);
    if (subjects.length !== 4 || data.rows.length !== 8) throw new Error('expected four complete two-view subjects');
    const results = subjects.map(subject => {
      const views = groups.get(subject)!.sort((a, b) => a.view - b.view);
      if (views.length !== 2 || views.some(row => row.landmarks.length < 468)) throw new Error(`bad landmarks for ${subject}`);
      const observations: ViewObservation[] = views.map(row => ({
        landmarks: Float32Array.from(row.landmarks.flat()), width: row.width, height: row.height, weight: 1,
      }));
      const mesh = fuseShape(observations, { perspective: false });
      const positions = mesh.positions;
      const alarWidthCm = distance(positions, LM.alaRight, LM.alaLeft);
      const innerCanthalCm = distance(positions, LM.eyeInnerRight, LM.eyeInnerLeft);
      return {
        subject, inputSha256: views.map(row => row.imageSha256),
        geometry: { positionsCm: Array.from(positions), triangles: Array.from(CANONICAL_TRIANGLES), vertices: positions.length / 3 },
        measurements: { alarWidthCm, innerCanthalDistanceCm: innerCanthalCm, alarWidthOverInnerCanthal: alarWidthCm / innerCanthalCm,
          noseLengthCm: distance(positions, LM.noseBridgeTop, LM.noseTipLower),
          nasalHeightCm: distance(positions, LM.noseBridgeTop, LM.subnasale) },
        capture: { views: views.length, meanResidualCm: mesh.meanResidualCm, scaleSource: mesh.scaleSource, perspectiveCorrection: false },
      };
    });
    const output = { dataset: 'iBUG 3dMDLab real', protocol: 'Two exact baseline photos per subject; MediaPipe detector then Face Studio fuseShape; scan excluded from reconstruction',
      detectorInputManifestSha256: data.inputsSha256, subjects: results.length, rows: results };
    Object.assign(output, { canonicalTemplatePositionsCm: Array.from(CANONICAL_POSITIONS), canonicalTemplateTriangles: Array.from(CANONICAL_TRIANGLES) });
    fs.writeFileSync(OUTPUT, JSON.stringify(output, null, 2) + '\n');
    console.info(`[Face Studio 3dMDLab] ${JSON.stringify({ subjects: results.length, ratios: results.map(row => row.measurements.alarWidthOverInnerCanthal), output: OUTPUT })}`);
    expect(results.every(row => row.geometry.vertices === 468 && row.geometry.positionsCm.length === 468 * 3)).toBe(true);
  });
});
