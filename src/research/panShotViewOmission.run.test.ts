import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { it } from 'vitest';
import { measureOverlay } from '../analysis/metrics';
import { fuseShape, type ViewObservation } from '../reconstruct/fusion';

const root = path.resolve(__dirname, '../../research-data');
type SubjectRow = { subject: number; truth: number; interval?: [number, number]; baseline: number; predictions: Record<string, number> };

function ratio(positions: ArrayLike<number>): number {
  const widths = measureOverlay(positions).widths;
  return widths.find(({ id }) => id === 'alar')!.mm / widths.find(({ id }) => id === 'icd')!.mm;
}

function mean(values: number[]): number { return values.reduce((sum, value) => sum + value, 0) / values.length; }
function mape(rows: SubjectRow[], key: 'baseline' | string): number {
  return mean(rows.map((row) => Math.abs((key === 'baseline' ? row.baseline : row.predictions[key]) / row.truth - 1) * 100));
}

function summarize(rows: SubjectRow[], key: string, seed: number) {
  const central = rows.map((row) => Math.abs(row.predictions[key] / row.truth - 1) * 100 - Math.abs(row.baseline / row.truth - 1) * 100);
  let state = seed >>> 0;
  const random = () => {
    state ^= state << 13; state ^= state >>> 17; state ^= state << 5;
    return (state >>> 0) / 0x1_0000_0000;
  };
  const subjectSamples = Array.from({ length: 20_000 }, () => mean(Array.from({ length: rows.length }, () => central[Math.floor(random() * rows.length)]))).sort((a, b) => a - b);
  const intervalSamples = rows.every((row) => row.interval !== undefined)
    ? Array.from({ length: 20_000 }, () => {
      let delta = 0;
      for (const row of rows) {
        const truth = row.interval![0] + random() * (row.interval![1] - row.interval![0]);
        delta += (Math.abs(row.predictions[key] / truth - 1) - Math.abs(row.baseline / truth - 1)) * 100;
      }
      return delta / rows.length;
    }).sort((a, b) => a - b)
    : null;
  return {
    subjects: rows.length,
    baseline_mape_percent: mape(rows, 'baseline'),
    method_mape_percent: mape(rows, key),
    midpoint_delta_pp: mean(central),
    midpoint_subject_bootstrap_ci95_pp: [subjectSamples[499], subjectSamples[19_499]],
    midpoint_subject_wins: central.filter((value) => value < 0).length,
    reference_interval_delta_mean_pp: intervalSamples ? mean(intervalSamples) : null,
    reference_interval_delta_ci95_pp: intervalSamples ? [intervalSamples[499], intervalSamples[19_499]] : null,
  };
}

it.runIf(process.env.FACE_STUDIO_PAN_VIEW_OMISSION_EVAL === '1')('scores frozen one-view omissions on both Pan Shot phone cohorts', () => {
  const readJson = <T,>(file: string) => JSON.parse(readFileSync(file, 'utf8')) as T;
  const groups: Record<string, SubjectRow[]> = {};
  for (const capture of ['pan-shot-final', 'pan-shot-fresh']) {
    const dir = path.join(root, capture);
    const replay = readJson<{ rows: { subject: number; landmarks: number[][] }[] }>(path.join(dir, 'face-studio-replay.json'));
    let refs: Record<string, { ratio?: number; ratio_interval?: [number, number]; reference?: { ratio: number; ratio_interval: [number, number] } }>;
    let productionMap: Map<number, number | undefined>;
    if (capture === 'pan-shot-final') {
      const final = readJson<{ subjects: Record<string, { reference: { ratio: number; ratio_interval: [number, number] }; predictions: Record<string, number> }> }>(path.join(dir, 'ratio-results.json'));
      refs = final.subjects;
      productionMap = new Map(Object.entries(final.subjects).map(([subject, row]) => [Number(subject), row.predictions['Original Face Studio']]));
    } else {
      refs = readJson<{ subjects: Record<string, { ratio?: number; ratio_interval?: [number, number] }> }>(path.join(dir, 'reference-results.json')).subjects;
      const production = readJson<{ rows: { subject: number; estimates: Record<string, { ratio: number }> }[] }>(path.join(dir, 'face-studio-production.json'));
      productionMap = new Map(production.rows.map((row) => [row.subject, row.estimates['Five views, photo settings']?.ratio]));
    }
    const scored: SubjectRow[] = [];
    for (const row of replay.rows) {
      const ref = refs[String(row.subject)] as { ratio?: number; ratio_interval?: [number, number]; reference?: { ratio: number; ratio_interval: [number, number] } } | undefined;
      const truth = capture === 'pan-shot-final' ? ref?.reference?.ratio : ref?.ratio;
      const interval = capture === 'pan-shot-final' ? ref?.reference?.ratio_interval : ref?.ratio_interval;
      const baseline = productionMap.get(row.subject);
      if (truth === undefined || interval === undefined || baseline === undefined || row.landmarks.length !== 5) continue;
      const observations: ViewObservation[] = row.landmarks.map((landmarks, i) => ({
        landmarks: Float32Array.from(landmarks), width: 640, height: 640, distanceCm: 35, weight: i === 0 ? 1.5 : 1,
      }));
      const predictions: Record<string, number> = { all_five: ratio(fuseShape(observations).positions) };
      for (let omitted = 0; omitted < 5; omitted++) {
        predictions[`omit_view_${omitted}`] = ratio(fuseShape(observations.filter((_, i) => i !== omitted)).positions);
      }
      scored.push({ subject: row.subject, truth, interval, baseline, predictions });
    }
    groups[capture] = scored;
  }

  for (const capture of ['multiface-holdout', 'multiface-expansion', 'multiface-fresh-v1', 'multiface-fresh-v2']) {
    const dir = path.join(root, capture);
    const replay = readJson<{ rows: { subject: number; landmarks: number[][] }[] }>(path.join(dir, 'face-studio-replay.json'));
    const refs = readJson<Record<string, { reference_ratio: number }>>(path.join(dir, 'depth-eye-results.json'));
    const production = readJson<{ rows: { subject: number; estimates: Record<string, { ratio: number }> }[] }>(path.join(dir, 'face-studio-production.json'));
    const productionMap = new Map(production.rows.map((row) => [row.subject, row.estimates['Five views, photo settings']?.ratio]));
    const scored: SubjectRow[] = [];
    for (const row of replay.rows) {
      const truth = refs[String(row.subject)]?.reference_ratio;
      const baseline = productionMap.get(row.subject);
      if (truth === undefined || baseline === undefined || row.landmarks.length !== 5) continue;
      const observations: ViewObservation[] = row.landmarks.map((landmarks, i) => ({
        landmarks: Float32Array.from(landmarks), width: 640, height: 640, distanceCm: 35, weight: i === 0 ? 1.5 : 1,
      }));
      const predictions: Record<string, number> = { all_five: ratio(fuseShape(observations).positions) };
      for (let omitted = 0; omitted < 5; omitted++) {
        predictions[`omit_view_${omitted}`] = ratio(fuseShape(observations.filter((_, i) => i !== omitted)).positions);
      }
      scored.push({ subject: row.subject, truth, baseline, predictions });
    }
    groups[capture] = scored;
  }

  const combined = [...groups['pan-shot-final'], ...groups['pan-shot-fresh']];
  const combinedMultiface = ['multiface-holdout', 'multiface-expansion', 'multiface-fresh-v1', 'multiface-fresh-v2']
    .flatMap((capture) => groups[capture]);
  const methods = ['all_five', 'omit_view_0', 'omit_view_1', 'omit_view_2', 'omit_view_3', 'omit_view_4'];
  const result = {
    protocol: 'All five single-view omissions are reported; no omission was selected on Pan Shot or Multiface labels. Scan-reference interval sampling is available for Pan Shot only.',
    yaw_offsets_degrees: { pan_shot_final: [0, 22.5, -22.5, 45, -45], pan_shot_fresh: [0, 22.5, -22.5, 45, -45] },
    cohorts: Object.fromEntries([...Object.entries(groups), ['combined-multiface', combinedMultiface], ['combined-disjoint-pan-shot', combined]].map(([name, rows]) => [
      name, Object.fromEntries(methods.map((method, i) => [method, summarize(rows as SubjectRow[], method, 20261222 + i)])),
    ])),
    subject_rows: Object.fromEntries(Object.entries(groups).map(([name, rows]) => [name, rows])),
  };
  const output = path.join(root, 'view-omission-ablation.json');
  writeFileSync(output, JSON.stringify(result, null, 2) + '\n');
  console.info(JSON.stringify({ output, cohorts: result.cohorts }, null, 2));
});
