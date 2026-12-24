/**
 * Frozen AST-Face-to-3dMDLab shape-correction transfer.
 * The 3dMD scans are never used for training, hyperparameter selection, or
 * correction; this runner only writes corrected predictions for later scoring.
 *
 * Run explicitly with:
 *   $env:FACE_STUDIO_3DMD_AST_SHAPE_TRANSFER='1'; npx vitest run src/research/astShapeTransfer3dmdlab.run.test.ts --reporter=verbose
 */
import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { fuseShape, type ViewObservation } from '../reconstruct/fusion';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';
import { correctSingleImage, trainSingleImageCorrection } from './singleImageCorrection';
import { LM } from '../core/landmarks';

const ROOT = path.resolve(__dirname, '../..');
const DATA = path.join(ROOT, 'research-data');
const AST_REPLAY = path.join(DATA, 'ast-face-five-photo-ratio-replay.json');
const AST_TRUTH = path.join(DATA, 'ast-face/registered.f32');
const THREE_DM = path.join(DATA, '3dmdlab-face-studio-meshes.json');
const OUTPUT = path.join(DATA, '3dmdlab-face-studio-ast-shape-transfer.json');
const N3 = 468 * 3;
const ENABLED = process.env.FACE_STUDIO_3DMD_AST_SHAPE_TRANSFER === '1';

type ReplayRow = { subject: number; sha256: string[]; landmarks?: number[][]; missing?: number[] };
type Replay = { rows: ReplayRow[] };
type MeshRow = { subject: number; geometry: { positionsCm: number[] } };

function distance(p: ArrayLike<number>, a: number, b: number): number {
  return Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1], p[a * 3 + 2] - p[b * 3 + 2]);
}

function blendNasal(raw: ArrayLike<number>, corrected: ArrayLike<number>, alpha: number): Float64Array {
  const ids = [...LM.noseDorsum, LM.subnasale, LM.alaRight, LM.alaLeft, LM.nostrilRight, LM.nostrilLeft];
  const out = Float64Array.from(corrected);
  for (let vertex = 0; vertex < 468; vertex++) {
    let d2 = Infinity;
    for (const id of ids) {
      d2 = Math.min(d2,
        (CANONICAL_POSITIONS[vertex * 3] - CANONICAL_POSITIONS[id * 3]) ** 2 +
        (CANONICAL_POSITIONS[vertex * 3 + 1] - CANONICAL_POSITIONS[id * 3 + 1]) ** 2 +
        (CANONICAL_POSITIONS[vertex * 3 + 2] - CANONICAL_POSITIONS[id * 3 + 2]) ** 2);
    }
    const rawWeight = (1 - alpha) * Math.exp(-d2 / (2 * 0.45 ** 2));
    for (let axis = 0; axis < 3; axis++) {
      const i = vertex * 3 + axis;
      out[i] += rawWeight * (raw[i] - corrected[i]);
    }
  }
  return out;
}

describe.runIf(ENABLED)('research: frozen AST-Face shape transfer to 3dMDLab', () => {
  it('trains only on AST-Face and writes unchanged corrections for four scan subjects', () => {
    const replay = JSON.parse(fs.readFileSync(AST_REPLAY, 'utf8')) as Replay;
    const bytes = fs.readFileSync(AST_TRUTH);
    const truthArray = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / Float32Array.BYTES_PER_ELEMENT);
    if (truthArray.length % N3 !== 0) throw new Error('AST-Face reference buffer has invalid length');
    const usable = replay.rows.filter(row => row.landmarks?.length === 5 && row.landmarks.every(view => view.length === N3));
    const subjectIds = usable.map(row => row.subject);
    if (usable.length !== 96 || new Set(subjectIds).size !== usable.length) throw new Error('expected 96 unique AST-Face five-view training subjects');
    const observed: Float64Array[] = [];
    const truth: Float64Array[] = [];
    for (const row of usable) {
      if (row.subject < 0 || row.subject >= truthArray.length / N3 || row.sha256.length !== 5) throw new Error(`invalid AST-Face replay row ${row.subject}`);
      const views: ViewObservation[] = row.landmarks!.map((landmarks, index) => ({
        landmarks: Float32Array.from(landmarks), width: 640, height: 640, distanceCm: 35,
        weight: index === 0 ? 1.5 : 1,
      }));
      observed.push(Float64Array.from(fuseShape(views).positions));
      truth.push(Float64Array.from(truthArray.subarray(row.subject * N3, (row.subject + 1) * N3)));
    }
    // rank=30, lambda=1 is the modal selection in the existing nested AST-Face
    // benchmark, selected without seeing 3dMDLab outcomes.
    const model = trainSingleImageCorrection(observed, truth, 30, 1);
    const external = JSON.parse(fs.readFileSync(THREE_DM, 'utf8')) as { rows: MeshRow[] };
    if (external.rows.length !== 4) throw new Error('expected four 3dMDLab Face Studio meshes');
    const rows = external.rows.map(row => {
      const raw = Float64Array.from(row.geometry.positionsCm);
      if (raw.length !== N3) throw new Error(`bad 3dMDLab mesh size for subject ${row.subject}`);
      const corrected = correctSingleImage(model, raw);
      const nasalBlend = blendNasal(raw, corrected, 0.75);
      const ratio = (positions: ArrayLike<number>) => distance(positions, LM.alaRight, LM.alaLeft) /
        distance(positions, LM.eyeInnerRight, LM.eyeInnerLeft);
      return { subject: row.subject, rawPositionsCm: Array.from(raw), correctedPositionsCm: Array.from(corrected),
        nasalBlendPositionsCm: Array.from(nasalBlend), ratios: { raw: ratio(raw), corrected: ratio(corrected), nasalBlend: ratio(nasalBlend) } };
    });
    const result = {
      dataset: 'iBUG 3dMDLab real',
      method: 'AST-Face-train-only full-shape ridge correction transferred without 3dMDLab adaptation',
      trainingDataset: 'AST-Face registered 468-point meshes and exact five-view Face Studio fusions',
      trainingSubjects: usable.length,
      excludedAstReplayRows: replay.rows.filter(row => !usable.includes(row)).map(row => ({ subject: row.subject, missingViews: row.missing ?? [] })),
      trainingHyperparameters: { rank: 30, lambda: 1, selection: 'modal setting among subject-held-out nested geometry-CV folds' },
      nasalBlendAlpha: 0.75,
      nasalBlendAlphaSelection: 'modal setting among AST-Face inner subject folds; no 3dMDLab labels used',
      testSubjects: rows.map(row => row.subject),
      astReplaySha256: require('node:crypto').createHash('sha256').update(fs.readFileSync(AST_REPLAY)).digest('hex'),
      astTruthSha256: require('node:crypto').createHash('sha256').update(bytes).digest('hex'),
      externalMeshSourceSha256: require('node:crypto').createHash('sha256').update(fs.readFileSync(THREE_DM)).digest('hex'),
      scanUse: 'scans excluded from training and correction; reserved for separate scoring only',
      rows,
    };
    fs.writeFileSync(OUTPUT, JSON.stringify(result, null, 2) + '\n');
    console.info(`[AST -> 3dMDLab] ${JSON.stringify({ subjects: rows.length, trainingSubjects: usable.length, output: OUTPUT })}`);
    expect(rows.every(row => row.correctedPositionsCm.length === N3 && row.nasalBlendPositionsCm.length === N3)).toBe(true);
  });
});
