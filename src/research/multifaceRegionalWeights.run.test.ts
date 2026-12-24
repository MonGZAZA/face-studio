import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { it } from 'vitest';
import { measureOverlay } from '../analysis/metrics';
import { fuseShape, type ViewObservation } from '../reconstruct/fusion';

const dataRoot = path.resolve(__dirname, '../../research-data');
const cohorts = ['multiface-holdout', 'multiface-expansion', 'multiface-fresh-v1', 'multiface-fresh-v2'];
const ratio = (landmarks: ArrayLike<number>) => {
  const widths = measureOverlay(landmarks).widths;
  return widths.find(({ id }) => id === 'alar')!.mm / widths.find(({ id }) => id === 'icd')!.mm;
};

it.runIf(process.env.FACE_STUDIO_MULTIFACE_REGIONAL_EVAL === '1')('scores the AST-selected regional weights on Multiface holdout', () => {
  const cohortResults: Record<string, { subjects: number; production_mape_percent: number; regional_mape_percent: number; paired_delta_pp: number }> = {};
  const predictions: { cohort: string; subject: number; truth: number; production: number; regional: number }[] = [];
  for (const cohort of cohorts) {
   const root = path.join(dataRoot, cohort);
   const replay = JSON.parse(readFileSync(path.join(root, 'face-studio-replay.json'), 'utf8')) as { rows: { subject: number; landmarks: number[][] }[] };
   const references = JSON.parse(readFileSync(path.join(root, 'depth-eye-results.json'), 'utf8')) as Record<string, { reference_ratio: number }>;
   const production = JSON.parse(readFileSync(path.join(root, 'face-studio-production.json'), 'utf8')) as { rows: { subject: number; estimates: Record<string, { ratio: number }> }[] };
   const estimates = new Map(production.rows.map((r) => [r.subject, r.estimates['Five views, photo settings']?.ratio]));
   const cohortPredictions: typeof predictions = [];
   for (const row of replay.rows) {
    const truth = references[String(row.subject)]?.reference_ratio;
    const baseline = estimates.get(row.subject);
    if (truth === undefined || baseline === undefined || row.landmarks.length !== 5) continue;
    const views: ViewObservation[] = row.landmarks.map((landmarks, i) => {
      const landmarkWeights = new Float32Array(468).fill(1);
      for (const index of [129, 358]) landmarkWeights[index] = .5;
      for (const index of [133, 362]) landmarkWeights[index] = 1;
      return { landmarks: Float32Array.from(landmarks), width: 640, height: 640, distanceCm: 35, weight: i === 0 ? 1.5 : 1, landmarkWeights };
    });
    const regional = ratio(fuseShape(views).positions);
    cohortPredictions.push({ cohort, subject: row.subject, truth, production: baseline, regional });
   }
   predictions.push(...cohortPredictions);
   const productionErrors = cohortPredictions.map((r) => Math.abs(r.production / r.truth - 1) * 100);
   const regionalErrors = cohortPredictions.map((r) => Math.abs(r.regional / r.truth - 1) * 100);
   cohortResults[cohort] = { subjects: cohortPredictions.length,
    production_mape_percent: productionErrors.reduce((s, x) => s + x, 0) / productionErrors.length,
    regional_mape_percent: regionalErrors.reduce((s, x) => s + x, 0) / regionalErrors.length,
    paired_delta_pp: regionalErrors.reduce((s, x, i) => s + x - productionErrors[i], 0) / regionalErrors.length };
  }
  const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
  const prodErrors = predictions.map((r) => Math.abs(r.production / r.truth - 1) * 100);
  const regErrors = predictions.map((r) => Math.abs(r.regional / r.truth - 1) * 100);
  writeFileSync(path.join(dataRoot, 'multiface-regional-weight-results.json'), JSON.stringify({ subjects: predictions.length,
    production_mape_percent: mean(prodErrors), regional_mape_percent: mean(regErrors), paired_delta_pp: mean(predictions.map((r) => (Math.abs(r.regional / r.truth - 1) - Math.abs(r.production / r.truth - 1)) * 100)),
    cohorts: cohortResults, subject_rows: predictions }, null, 2) + '\n');
  console.info(JSON.stringify({ subjects: predictions.length, cohorts: cohortResults }));
});
