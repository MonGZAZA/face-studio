import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { it } from 'vitest';
import { measureOverlay } from '../analysis/metrics';
import { fuseShape, type ViewObservation } from '../reconstruct/fusion';

const root = path.resolve(__dirname, '../../research-data/pan-shot-final');
const settings = [[.5, 1], [.75, 1], [1.25, 1], [1.5, 1], [1, .5], [1, .75], [1, 1.25], [1, 1.5], [.75, 1.25], [1.25, .75]];
const ratio = (landmarks: ArrayLike<number>) => {
  const widths = measureOverlay(landmarks).widths;
  return widths.find(({ id }) => id === 'alar')!.mm / widths.find(({ id }) => id === 'icd')!.mm;
};

it.runIf(process.env.FACE_STUDIO_PAN_REGIONAL_EVAL === '1')('scores regional landmark weights on saved Pan Shot replays', () => {
  const replay = JSON.parse(readFileSync(path.join(root, 'face-studio-replay.json'), 'utf8')) as { rows: { subject: number; landmarks: number[][] }[] };
  const references = JSON.parse(readFileSync(path.join(root, 'contour-results.json'), 'utf8')) as { rows: { subject: number; truth_ratio: number }[] };
  const production = JSON.parse(readFileSync(path.join(root, 'ratio-results.json'), 'utf8')) as { subjects: Record<string, { predictions: Record<string, number> }> };
  const truth = new Map(references.rows.map((row) => [row.subject, row.truth_ratio]));
  const errors = Object.fromEntries(settings.map(([nose, eyes]) => [`nose=${nose},eyes=${eyes}`, [] as number[]])) as Record<string, number[]>;
  const productionErrors: number[] = [];
  const subjectRows: { subject: number; truth: number; production: number; regional: Record<string, number> }[] = [];
  for (const row of replay.rows) {
    const target = truth.get(row.subject);
    const baseline = production.subjects[String(row.subject)]?.predictions['Original Face Studio'];
    if (target === undefined || baseline === undefined || row.landmarks.length !== 5) continue;
    productionErrors.push(Math.abs(baseline / target - 1) * 100);
    const regional: Record<string, number> = {};
    for (const [nose, eyes] of settings) {
      const views: ViewObservation[] = row.landmarks.map((landmarks, i) => {
        const landmarkWeights = new Float32Array(468).fill(1);
        for (const index of [129, 358]) landmarkWeights[index] = nose;
        for (const index of [133, 362]) landmarkWeights[index] = eyes;
        return { landmarks: Float32Array.from(landmarks), width: 640, height: 640, distanceCm: 35,
          weight: i === 0 ? 1.5 : 1, landmarkWeights };
      });
      const estimate = ratio(fuseShape(views).positions);
      errors[`nose=${nose},eyes=${eyes}`].push(Math.abs(estimate / target - 1) * 100);
      regional[`nose=${nose},eyes=${eyes}`] = estimate;
    }
    subjectRows.push({ subject: row.subject, truth: target, production: baseline, regional });
  }
  const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
  const frozenKey = 'nose=0.5,eyes=1'; // selected on AST-Face before this Pan Shot evaluation
  const pairedDelta = subjectRows.map((row) => Math.abs(row.regional[frozenKey] / row.truth - 1) * 100 - Math.abs(row.production / row.truth - 1) * 100);
  let randomState = 0x5f3759df;
  const nextRandom = () => {
    randomState ^= randomState << 13;
    randomState ^= randomState >>> 17;
    randomState ^= randomState << 5;
    return (randomState >>> 0) / 0x1_0000_0000;
  };
  const bootstrapMeans = Array.from({ length: 20_000 }, () => {
    let sum = 0;
    for (let i = 0; i < pairedDelta.length; i++) sum += pairedDelta[Math.floor(nextRandom() * pairedDelta.length)];
    return sum / pairedDelta.length;
  }).sort((a, b) => a - b);
  const result = {
    subjects: productionErrors.length,
    frozen_setting_selected_on: 'AST-Face',
    frozen_setting: frozenKey,
    production_mape_percent: mean(productionErrors),
    frozen_regional_mape_percent: mean(subjectRows.map((row) => Math.abs(row.regional[frozenKey] / row.truth - 1) * 100)),
    frozen_paired_delta_pp: mean(pairedDelta),
    frozen_paired_bootstrap_95ci_pp: [bootstrapMeans[499], bootstrapMeans[19_499]],
    frozen_subject_wins: pairedDelta.filter((value) => value < 0).length,
    regional_mape_percent: Object.fromEntries(Object.entries(errors).map(([key, values]) => [key, mean(values)])),
    subject_rows: subjectRows,
  };
  writeFileSync(path.join(root, 'regional-weight-results.json'), JSON.stringify(result, null, 2) + '\n');
  console.info(JSON.stringify(result));

  // Frozen external replication on the separately collected Pan Shot fresh cohort.
  const freshRoot = path.resolve(__dirname, '../../research-data/pan-shot-fresh');
  const freshReplay = JSON.parse(readFileSync(path.join(freshRoot, 'face-studio-replay.json'), 'utf8')) as { rows: { subject: number; landmarks: number[][] }[] };
  const freshReferences = JSON.parse(readFileSync(path.join(freshRoot, 'depth-eye-results.json'), 'utf8')) as Record<string, { reference_ratio: number }>;
  const freshProduction = JSON.parse(readFileSync(path.join(freshRoot, 'face-studio-production.json'), 'utf8')) as { rows: { subject: number; estimates: Record<string, { ratio: number }> }[] };
  const freshBaseline = new Map(freshProduction.rows.map((row) => [row.subject, row.estimates['Five views, photo settings']?.ratio]));
  const freshRows: { subject: number; truth: number; production: number; regional: number }[] = [];
  for (const row of freshReplay.rows) {
    const truth = freshReferences[String(row.subject)]?.reference_ratio;
    const baseline = freshBaseline.get(row.subject);
    if (truth === undefined || baseline === undefined || row.landmarks.length !== 5) continue;
    const views: ViewObservation[] = row.landmarks.map((landmarks, i) => {
      const landmarkWeights = new Float32Array(468).fill(1);
      for (const index of [129, 358]) landmarkWeights[index] = 0.5;
      return { landmarks: Float32Array.from(landmarks), width: 640, height: 640, distanceCm: 35,
        weight: i === 0 ? 1.5 : 1, landmarkWeights };
    });
    freshRows.push({ subject: row.subject, truth, production: baseline, regional: ratio(fuseShape(views).positions) });
  }
  const freshDelta = freshRows.map((row) => Math.abs(row.regional / row.truth - 1) * 100 - Math.abs(row.production / row.truth - 1) * 100);
  randomState = 0x5f3759df;
  const freshBootstrap = Array.from({ length: 20_000 }, () => {
    let sum = 0;
    for (let i = 0; i < freshDelta.length; i++) sum += freshDelta[Math.floor(nextRandom() * freshDelta.length)];
    return sum / freshDelta.length;
  }).sort((a, b) => a - b);
  const freshResult = {
    subjects: freshRows.length,
    frozen_setting_selected_on: 'AST-Face; locked before Pan Shot scoring',
    frozen_setting: frozenKey,
    production_mape_percent: mean(freshRows.map((row) => Math.abs(row.production / row.truth - 1) * 100)),
    frozen_regional_mape_percent: mean(freshRows.map((row) => Math.abs(row.regional / row.truth - 1) * 100)),
    frozen_paired_delta_pp: mean(freshDelta),
    frozen_paired_bootstrap_95ci_pp: [freshBootstrap[499], freshBootstrap[19_499]],
    frozen_subject_wins: freshDelta.filter((value) => value < 0).length,
    subject_rows: freshRows,
  };
  writeFileSync(path.join(freshRoot, 'regional-weight-results.json'), JSON.stringify(freshResult, null, 2) + '\n');
  console.info(JSON.stringify({ fresh: { ...freshResult, subject_rows: undefined } }));
});
