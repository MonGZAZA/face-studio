/** Exact-frame five-view Face Studio ratios for scan-supervised RealDenseFace transfer. */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { fuseShape, type ViewObservation } from '../reconstruct/fusion';
import { LM } from '../core/landmarks';
import { trainSingleImageCorrection, correctSingleImage } from './singleImageCorrection';

const ROOT = path.resolve(__dirname, '../..');
const TRAIN = path.join(ROOT, 'research-data/realdenseface-train-face-studio-landmarks.json');
const VALIDATION = path.join(ROOT, 'research-data/realdenseface-face-studio-landmarks.json');
const OUTPUT = path.join(ROOT, 'research-data/realdenseface-face-studio-all-ratios.json');
const enabled = process.env.FACE_STUDIO_REALDENSEFACE_RATIO_TRAIN === '1' && fs.existsSync(TRAIN) && fs.existsSync(VALIDATION);
type Row = { subject: number; view: number; sha256: string; width: number; height: number; landmarks: number[][]; detected: boolean };

function measure(points: ArrayLike<number>) {
  const dist = (a: number, b: number) => Math.hypot(points[a * 3] - points[b * 3], points[a * 3 + 1] - points[b * 3 + 1], points[a * 3 + 2] - points[b * 3 + 2]);
  const alarWidth = dist(LM.alaRight, LM.alaLeft);
  const innerEyeDistance = dist(LM.eyeInnerRight, LM.eyeInnerLeft);
  const noseLength = dist(LM.noseBridgeTop, LM.noseTipLower);
  const nasalHeight = dist(LM.noseBridgeTop, LM.subnasale);
  const noseDepth = Math.abs(points[LM.noseTipLower * 3 + 2] - points[LM.noseBridgeTop * 3 + 2]);
  return { alarWidthCm: alarWidth, innerCanthalDistanceCm: innerEyeDistance, ratio: alarWidth / innerEyeDistance,
    noseLengthCm: noseLength, nasalHeightCm: nasalHeight, noseDepthCm: noseDepth,
    noseLengthOverInnerCanthal: noseLength / innerEyeDistance,
    nasalHeightOverInnerCanthal: nasalHeight / innerEyeDistance,
    noseDepthOverInnerCanthal: noseDepth / innerEyeDistance };
}

function reconstruct(label: string, filename: string) {
  const data = JSON.parse(fs.readFileSync(filename, 'utf8')) as { inputManifestSha256: string; rows: Row[] };
  const grouped = new Map<number, Row[]>();
  for (const row of data.rows) grouped.set(row.subject, [...(grouped.get(row.subject) ?? []), row]);
  const complete = [...grouped].filter(([, views]) => views.length === 5 && views.every(row => row.detected && row.landmarks.length >= 468));
  const rows = complete.map(([subject, unsorted]) => {
    const views = unsorted.sort((a, b) => a.view - b.view);
    const observations: ViewObservation[] = views.map(row => ({ landmarks: Float32Array.from(row.landmarks.flat()), width: row.width, height: row.height, weight: 1 }));
    const result = fuseShape(observations, { perspective: false });
    const perViewRatios = observations.map(observation => measure(fuseShape([observation], { perspective: false }).positions).ratio);
    return { subject, inputSha256: views.map(row => row.sha256), positionsCm: Array.from(result.positions), measurements: measure(result.positions), perViewRatios, views: views.length };
  });
  return { label, inputManifestSha256: data.inputManifestSha256, availableSubjects: grouped.size,
    completeFiveViewSubjects: rows.length, excludedSubjects: [...grouped.keys()].filter(subject => !rows.some(row => row.subject === subject)).sort((a, b) => a - b), rows };
}

function trainAstRatioCorrection() {
  const replay = JSON.parse(fs.readFileSync(path.join(ROOT, 'research-data/ast-face-five-photo-ratio-replay.json'), 'utf8')) as { rows: { subject: number; landmarks?: number[][] }[] };
  const bytes = fs.readFileSync(path.join(ROOT, 'research-data/ast-face/registered.f32'));
  const truth = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / Float32Array.BYTES_PER_ELEMENT);
  const observed: Float64Array[] = [], references: Float64Array[] = [];
  for (const row of replay.rows) {
    if (!row.landmarks || row.landmarks.length !== 5) continue;
    const views: ViewObservation[] = row.landmarks.map(landmarks => ({ landmarks: Float32Array.from(landmarks), width: 640, height: 640, weight: 1 }));
    observed.push(Float64Array.from(fuseShape(views, { perspective: false }).positions));
    references.push(Float64Array.from(truth.subarray(row.subject * 468 * 3, (row.subject + 1) * 468 * 3)));
  }
  if (observed.length !== 96) throw new Error(`Expected 96 AST correction samples, got ${observed.length}`);
  return trainSingleImageCorrection(observed, references, 30, 10);
}

describe.runIf(enabled)('research: RealDenseFace same-domain Face Studio ratio transfer', () => {
  it('reconstructs exact five-view train and held-out validation inputs', () => {
    const train = reconstruct('official 243-subject train split', TRAIN);
    const validation = reconstruct('official 13-subject validation split', VALIDATION);
    if (train.availableSubjects !== 243 || train.completeFiveViewSubjects < 220) throw new Error('RealDenseFace train detector coverage changed');
    if (validation.availableSubjects !== 13 || validation.completeFiveViewSubjects !== 11) throw new Error('RealDenseFace validation detector intersection changed');
    const astModel = trainAstRatioCorrection();
    for (const cohort of [train, validation]) for (const row of cohort.rows) {
      Object.assign(row.measurements, { astRatioSelectedCorrection: measure(correctSingleImage(astModel, row.positionsCm)) });
    }
    const output = { dataset: 'RealDenseFace-Ava256', inputProtocol: 'exact five-view images from the matched UVFaceFusion/VGGTFace benchmark inputs',
      inference: 'Face Studio pinned MediaPipe landmarks; five-view fuseShape; perspective correction disabled', train, validation };
    fs.writeFileSync(OUTPUT, JSON.stringify(output, null, 2) + '\n');
    console.info(`[RealDenseFace Face Studio ratio records] train=${train.completeFiveViewSubjects}/${train.availableSubjects} validation=${validation.completeFiveViewSubjects}/${validation.availableSubjects}; output=${OUTPUT}`);
    expect(train.rows.length).toBe(train.completeFiveViewSubjects);
    expect(validation.rows.length).toBe(11);
  });
});
