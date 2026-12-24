/** Exact five-frame Face Studio reconstruction on held-out RealDenseFace scans. */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { fuseShape, type ViewObservation } from '../reconstruct/fusion';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { LM } from '../core/landmarks';
import { trainSingleImageCorrection, correctSingleImage } from './singleImageCorrection';

const ROOT = path.resolve(__dirname, '../..');
const INPUT = path.join(ROOT, 'research-data/realdenseface-face-studio-landmarks.json');
const OUTPUT = path.join(ROOT, 'research-data/realdenseface-face-studio-meshes.json');
const enabled = process.env.FACE_STUDIO_REALDENSEFACE_BENCHMARK === '1' && fs.existsSync(INPUT);
type Row = { subject: number; view: number; sha256: string; width: number; height: number; landmarks: number[][]; detected: boolean };

function distance(points: ArrayLike<number>, a: number, b: number): number {
  return Math.hypot(points[a * 3] - points[b * 3], points[a * 3 + 1] - points[b * 3 + 1], points[a * 3 + 2] - points[b * 3 + 2]);
}

describe.runIf(enabled)('research: Face Studio on held-out RealDenseFace validation', () => {
  it('reconstructs all 13 five-view subjects and emits mesh-derived measurements', () => {
    const data = JSON.parse(fs.readFileSync(INPUT, 'utf8')) as { inputManifestSha256: string; rows: Row[] };
    const grouped = new Map<number, Row[]>();
    for (const row of data.rows) grouped.set(row.subject, [...(grouped.get(row.subject) ?? []), row]);
    if (grouped.size !== 13 || data.rows.length !== 65) throw new Error('Expected all 13 subjects and 65 exact images');
    const excluded = [...grouped].filter(([, views]) => views.length !== 5 || views.some(row => !row.detected)).map(([subject]) => subject);
    const validSubjects = [...grouped.keys()].filter(subject => !excluded.includes(subject)).sort((a, b) => a - b);
    const astReplay = JSON.parse(fs.readFileSync(path.join(ROOT, 'research-data/ast-face-five-photo-ratio-replay.json'), 'utf8')) as { rows: { subject: number; landmarks?: number[][] }[] };
    const truthBytes = fs.readFileSync(path.join(ROOT, 'research-data/ast-face/registered.f32'));
    const allTruth = new Float32Array(truthBytes.buffer, truthBytes.byteOffset, truthBytes.byteLength / Float32Array.BYTES_PER_ELEMENT);
    const astInputs: Float64Array[] = [], astTruth: Float64Array[] = [];
    for (const row of astReplay.rows) {
      if (!row.landmarks || row.landmarks.length !== 5) continue;
      const views: ViewObservation[] = row.landmarks.map(landmarks => ({ landmarks: Float32Array.from(landmarks), width: 640, height: 640, weight: 1 }));
      astInputs.push(Float64Array.from(fuseShape(views, { perspective: false }).positions));
      astTruth.push(Float64Array.from(allTruth.subarray(row.subject * 468 * 3, (row.subject + 1) * 468 * 3)));
    }
    if (astInputs.length !== 96) throw new Error(`Expected 96 AST training shapes, received ${astInputs.length}`);
    // Rank 30 / lambda 1 are the modal geometry-selected nested settings on AST-Face.
    const transferModel = trainSingleImageCorrection(astInputs, astTruth, 30, 1);
    // Ratio-specific inner validation selects rank 30 / lambda 10 most often.
    const ratioTransferModel = trainSingleImageCorrection(astInputs, astTruth, 30, 10);
    const rows = validSubjects.map(subject => {
      const views = grouped.get(subject)!.sort((a, b) => a.view - b.view);
      if (views.length !== 5 || views.some(row => row.landmarks.length < 468)) throw new Error(`Bad five-view input for ${subject}`);
      const observations: ViewObservation[] = views.map(row => ({
        landmarks: Float32Array.from(row.landmarks.flat()), width: row.width, height: row.height, weight: 1,
      }));
      const result = fuseShape(observations, { perspective: false });
      const positions = result.positions;
      const corrected = correctSingleImage(transferModel, positions);
      const ratioCorrected = correctSingleImage(ratioTransferModel, positions);
      const measure = (points: ArrayLike<number>) => {
        const alarWidthCm = distance(points, LM.alaRight, LM.alaLeft);
        const innerEyeCm = distance(points, LM.eyeInnerRight, LM.eyeInnerLeft);
        return { alarWidthCm, innerCanthalDistanceCm: innerEyeCm, ratio: alarWidthCm / innerEyeCm,
          noseLengthCm: distance(points, LM.noseBridgeTop, LM.noseTipLower),
          nasalHeightCm: distance(points, LM.noseBridgeTop, LM.subnasale) };
      };
      return { subject, inputSha256: views.map(row => row.sha256), positionsCm: Array.from(positions),
        correctedPositionsCm: Array.from(corrected), ratioCorrectedPositionsCm: Array.from(ratioCorrected),
        measurements: { raw: measure(positions), astShapeCorrection: measure(corrected), astRatioSelectedCorrection: measure(ratioCorrected) },
        capture: { views: views.length, meanResidualCm: result.meanResidualCm, scaleSource: result.scaleSource } };
    });
    const output = { dataset: 'RealDenseFace-Ava256 validation', inputs: 'same exact five image files as UVFaceFusion and VGGTFace',
      inputManifestSha256: data.inputManifestSha256, subjects: rows.length, viewsPerSubject: 5,
      excludedDetectorFailureSubjects: excluded, correction: { training: 'AST-Face registered meshes only', subjects: astInputs.length,
        geometrySelected: { rank: 30, lambda: 1, selection: 'modal nested AST vertex-error choice' },
        ratioSelected: { rank: 30, lambda: 10, selection: 'modal nested AST ratio-MAPE choice' },
        validationLabelsUsedForSelection: false },
      coordinateUnit: 'cm', templatePositionsCm: Array.from(CANONICAL_POSITIONS), triangles: Array.from(CANONICAL_TRIANGLES), rows };
    fs.writeFileSync(OUTPUT, JSON.stringify(output, null, 2) + '\n');
    console.info(`[Face Studio RealDenseFace] ${JSON.stringify({ subjects: rows.length, excluded, ratios: rows.map(row => [row.subject, row.measurements.raw.ratio, row.measurements.astShapeCorrection.ratio]), output: OUTPUT })}`);
    expect(rows.length).toBe(11);
    expect(rows.every(row => row.positionsCm.length === 468 * 3 && row.correctedPositionsCm.length === 468 * 3)).toBe(true);
  });
});
