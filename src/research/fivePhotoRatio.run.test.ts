import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { it } from 'vitest';
import { measureOverlay } from '../analysis/metrics';
import { LANDMARK_COUNT, MESH_VERTEX_COUNT } from '../core/types';
import { fuseShape, type ViewObservation } from '../reconstruct/fusion';

const dataDir = path.resolve(__dirname, '../../research-data');
const viewTags = ['0_98', 'yaw35_0_98', 'yawm35_0_98', 'yaw60_0_98', 'yawm60_0_98'];
const targetYawDegrees = [0, 35, -35, 60, -60];
const coordinatesPerMesh = MESH_VERTEX_COUNT * 3;
// Match the renderer and the encoding used by the existing AST-Face detector exports.
const imageSize = 640;
const distanceCm = 35;
const verticalFovDeg = 45;
const pixelsPerCm = (imageSize / 2) / (Math.tan(verticalFovDeg * Math.PI / 360) * distanceCm);

interface RenderMetadata {
  face: number;
  yaw: number;
  pitch: number;
  tone: number;
}

function measurements(positions: ArrayLike<number>) {
  const { widths } = measureOverlay(positions);
  const noseWidthMm = widths.find(({ id }) => id === 'alar')!.mm;
  const innerEyeDistanceMm = widths.find(({ id }) => id === 'icd')!.mm;
  if (![noseWidthMm, innerEyeDistanceMm].every((value) => Number.isFinite(value) && value > 0)) {
    throw new Error('Invalid nose width or inner-eye distance');
  }
  return { noseWidthMm, innerEyeDistanceMm, ratio: noseWidthMm / innerEyeDistanceMm };
}

function percentile(sorted: number[], fraction: number) {
  const index = fraction * (sorted.length - 1);
  const lower = Math.floor(index);
  return sorted[lower] + (sorted[Math.ceil(index)] - sorted[lower]) * (index - lower);
}

it.runIf(process.env.FACE_STUDIO_RATIO_EVAL === '1')('evaluates the AST-Face five-view nasal ratio baseline', () => {
  const inputHashes: Record<string, string> = {};
  function readInput(file: string) {
    const content = readFileSync(path.join(dataDir, file));
    inputHashes[file] = createHash('sha256').update(content).digest('hex');
    return content;
  }
  function readMeshes(file: string) {
    const buffer = readInput(file);
    if (!buffer.length || buffer.length % (coordinatesPerMesh * Float32Array.BYTES_PER_ELEMENT) !== 0) {
      throw new Error(`Invalid mesh data length in ${file}`);
    }
    return new Float32Array(buffer.buffer, buffer.byteOffset, buffer.length / Float32Array.BYTES_PER_ELEMENT);
  }

  const references = readMeshes('ast-face/registered.f32');
  const subjectCount = references.length / coordinatesPerMesh;
  const batches = viewTags.map((tag, viewIndex) => {
    const metadata = JSON.parse(readInput(`detector_meta_${tag}.json`).toString('utf8')) as RenderMetadata[];
    const points = readMeshes(`detector_samples_${tag}.f32`);
    if (metadata.length * coordinatesPerMesh !== points.length) throw new Error(`Sample count mismatch in ${tag}`);
    const indices = new Map<number, number>();
    const poseDistance = ({ yaw, pitch }: RenderMetadata) => Math.hypot(yaw - targetYawDegrees[viewIndex], pitch);
    metadata.forEach((sample, index) => {
      if (!Number.isInteger(sample.face) || sample.face < 0 || sample.face >= subjectCount ||
          ![sample.yaw, sample.pitch, sample.tone].every(Number.isFinite)) {
        throw new Error(`Invalid render metadata in ${tag}, row ${index}`);
      }
      const previous = indices.get(sample.face);
      if (previous === undefined || poseDistance(sample) < poseDistance(metadata[previous])) indices.set(sample.face, index);
    });
    return { tag, metadata, points, indices };
  });

  // The batches were rendered separately. Select by pose metadata before measuring any error.
  const subjects = Array.from({ length: subjectCount }, (_, index) => index);
  const completeSubjects = subjects.filter((subject) => batches.every(({ indices }) => indices.has(subject)));
  if (!completeSubjects.length) throw new Error('No subjects have a complete set of five detector samples');

  const fusionAndMeasurementMs: number[] = [];
  const regionalScores: Record<string, number[]> = {};
  const rows = completeSubjects.map((subject) => {
    const views = batches.map(({ tag, indices, metadata }) => {
      const index = indices.get(subject)!;
      const { yaw, pitch, tone } = metadata[index];
      return { tag, index, yawDeg: yaw, pitchDeg: pitch, toneIndex: tone };
    });
    const observations = views.map(({ index }, viewIndex): ViewObservation => {
      const points = batches[viewIndex].points.subarray(index * coordinatesPerMesh, (index + 1) * coordinatesPerMesh);
      const landmarks = new Float32Array(LANDMARK_COUNT * 3);
      for (let i = 0; i < points.length; i += 3) {
        landmarks[i] = points[i] * pixelsPerCm / imageSize;
        landmarks[i + 1] = -points[i + 1] * pixelsPerCm / imageSize;
        landmarks[i + 2] = -points[i + 2] * pixelsPerCm / imageSize;
      }
      return { landmarks, width: imageSize, height: imageSize, distanceCm, weight: viewIndex === 0 ? 1.5 : 1 };
    });
    const start = performance.now();
    const predicted = measurements(fuseShape(observations).positions);
    for (const [noseWeight, eyeWeight] of [[0.5, 1], [0.75, 1], [1.25, 1], [1.5, 1], [1, 0.5], [1, 0.75], [1, 1.25], [1, 1.5], [0.75, 1.25], [1.25, 0.75]]) {
      const key = `nose=${noseWeight},eyes=${eyeWeight}`;
      const weighted = observations.map((view) => {
        const landmarkWeights = new Float32Array(LANDMARK_COUNT).fill(1);
        for (const index of [129, 358]) landmarkWeights[index] = noseWeight;
        for (const index of [133, 362]) landmarkWeights[index] = eyeWeight;
        return { ...view, landmarkWeights };
      });
      const ratio = measurements(fuseShape(weighted).positions).ratio;
      (regionalScores[key] ??= []).push(Math.abs(ratio / measurements(references.subarray(subject * coordinatesPerMesh, (subject + 1) * coordinatesPerMesh)).ratio - 1) * 100);
    }
    fusionAndMeasurementMs.push(performance.now() - start);
    const reference = measurements(references.subarray(subject * coordinatesPerMesh, (subject + 1) * coordinatesPerMesh));
    const relativeErrorPercent = 100 * (predicted.ratio - reference.ratio) / reference.ratio;
    return { subject, views, predicted, reference, relativeErrorPercent, absoluteRelativeErrorPercent: Math.abs(relativeErrorPercent) };
  });

  const errors = rows.map(({ absoluteRelativeErrorPercent }) => absoluteRelativeErrorPercent).sort((a, b) => a - b);
  const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
  const summary = {
    evaluatedSubjects: rows.length,
    availableSubjects: subjectCount,
    excludedSubjects: subjects.filter((subject) => !completeSubjects.includes(subject)),
    meanAbsoluteRelativeErrorPercent: mean(errors),
    medianAbsoluteRelativeErrorPercent: percentile(errors, 0.5),
    p90AbsoluteRelativeErrorPercent: percentile(errors, 0.9),
    meanSignedRelativeErrorPercent: mean(rows.map(({ relativeErrorPercent }) => relativeErrorPercent)),
    within5Percent: errors.filter((value) => value <= 5).length,
  };
  const regionalFolds = rows.map(({ subject }) => subject % 7);
  const nestedSelected: number[] = [];
  const regionalKeys = Object.keys(regionalScores);
  for (let fold = 0; fold < 7; fold++) {
    const trainIndices = regionalFolds.map((value, i) => value !== fold ? i : -1).filter((i) => i >= 0);
    const testIndices = regionalFolds.map((value, i) => value === fold ? i : -1).filter((i) => i >= 0);
    if (!testIndices.length) continue;
    const selected = regionalKeys.reduce((best, key) => mean(trainIndices.map((i) => regionalScores[key][i])) < mean(trainIndices.map((i) => regionalScores[best][i])) ? key : best);
    nestedSelected.push(...testIndices.map((i) => regionalScores[selected][i]));
  }
  const report = path.join(dataDir, 'ast-face-five-photo-ratio-baseline.json');
  writeFileSync(report, JSON.stringify({
    metric: '3D nose width / inner-eye distance',
    input: 'Cached MediaPipe detections on AST-Face renders',
    reference: 'Face Studio landmark indices on the registered AST-Face meshes',
    settings: { viewTags, targetYawDegrees, imageSize, distanceCm, verticalFovDeg, weights: [1.5, 1, 1, 1, 1] },
    regionalLandmarkWeightMapePercent: Object.fromEntries(Object.entries(regionalScores).map(([key, values]) => [key, mean(values)])),
    regionalLandmarkWeightNestedSelectedMapePercent: mean(nestedSelected),
    inputHashes,
    summary,
    rows,
  }, null, 2) + '\n');
  writeFileSync(path.join(dataDir, 'ast-face-five-photo-ratio-timing.json'), JSON.stringify({
    subjects: completeSubjects,
    stage: 'Fusion and ratio measurement only, excluding landmark detection',
    medianMs: percentile(fusionAndMeasurementMs.slice().sort((a, b) => a - b), 0.5),
    perSubjectMs: fusionAndMeasurementMs,
  }, null, 2) + '\n');
  console.info(JSON.stringify(summary, null, 2), `\nReport: ${report}`);
});

