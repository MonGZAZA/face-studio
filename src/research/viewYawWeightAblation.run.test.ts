import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { it } from 'vitest';
import { measureOverlay } from '../analysis/metrics';
import { fuseShape, type ViewObservation } from '../reconstruct/fusion';

const root = path.resolve(__dirname, '../../research-data');
type Row = { subject: number; truth: number; interval?: [number, number]; baseline: number; predictions: Record<string, number> };
type Reference = { ratio?: number; ratio_interval?: [number, number]; reference?: { ratio: number; ratio_interval: [number, number] }; reference_ratio?: number };
const factors = [0, 0.25, 0.5, 0.75, 1];
const methods = factors.map((factor) => `outer_${factor}`);

function ratio(positions: ArrayLike<number>): number {
  const widths = measureOverlay(positions).widths;
  return widths.find(({ id }) => id === 'alar')!.mm / widths.find(({ id }) => id === 'icd')!.mm;
}
function mean(xs: number[]): number { return xs.reduce((a, b) => a + b, 0) / xs.length; }
function mape(rows: Row[], key: string): number {
  return mean(rows.map((r) => Math.abs(((key === 'baseline' ? r.baseline : r.predictions[key]) / r.truth) - 1) * 100));
}
function summarize(rows: Row[], key: string, seed: number) {
  const delta = rows.map((r) => Math.abs(r.predictions[key] / r.truth - 1) * 100 - Math.abs(r.baseline / r.truth - 1) * 100);
  let state = seed >>> 0;
  const rand = () => { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return (state >>> 0) / 0x1_0000_0000; };
  const subject = Array.from({ length: 20_000 }, () => mean(Array.from({ length: rows.length }, () => delta[Math.floor(rand() * rows.length)]))).sort((a, b) => a - b);
  const ref = rows.every((r) => r.interval) ? Array.from({ length: 20_000 }, () => {
    let d = 0;
    for (const r of rows) {
      const t = r.interval![0] + rand() * (r.interval![1] - r.interval![0]);
      d += (Math.abs(r.predictions[key] / t - 1) - Math.abs(r.baseline / t - 1)) * 100;
    }
    return d / rows.length;
  }).sort((a, b) => a - b) : null;
  return { subjects: rows.length, baseline_mape_percent: mape(rows, 'baseline'), method_mape_percent: mape(rows, key),
    delta_pp: mean(delta), subject_bootstrap_ci95_pp: [subject[499], subject[19499]],
    subject_wins: delta.filter((d) => d < 0).length,
    reference_interval_delta_ci95_pp: ref ? [ref[499], ref[19499]] : null };
}

it.runIf(process.env.FACE_STUDIO_YAW_WEIGHT_EVAL === '1')('evaluates a frozen symmetric outer-view weight sweep', () => {
  const json = <T,>(file: string) => JSON.parse(readFileSync(file, 'utf8')) as T;
  const groups: Record<string, Row[]> = {};
  const captures = ['pan-shot-final', 'pan-shot-fresh', 'multiface-holdout', 'multiface-expansion', 'multiface-fresh-v1', 'multiface-fresh-v2'];
  for (const capture of captures) {
    const dir = path.join(root, capture);
    const replay = json<{ rows: { subject: number; landmarks: number[][] }[] }>(path.join(dir, 'face-studio-replay.json'));
    let refs: Record<string, Reference>;
    let production: Map<number, number | undefined>;
    if (capture.startsWith('pan-shot')) {
      if (capture === 'pan-shot-final') {
        const final = json<{ subjects: Record<string, Reference & { predictions: Record<string, number> }> }>(path.join(dir, 'ratio-results.json'));
        refs = final.subjects;
        production = new Map(Object.entries(final.subjects).map(([s, r]) => [Number(s), r.predictions['Original Face Studio']]));
      } else {
        refs = json<{ subjects: Record<string, Reference> }>(path.join(dir, 'reference-results.json')).subjects;
        const p = json<{ rows: { subject: number; estimates: Record<string, { ratio: number }> }[] }>(path.join(dir, 'face-studio-production.json'));
        production = new Map(p.rows.map((r) => [r.subject, r.estimates['Five views, photo settings']?.ratio]));
      }
    } else {
      refs = json<Record<string, Reference>>(path.join(dir, 'depth-eye-results.json'));
      const p = json<{ rows: { subject: number; estimates: Record<string, { ratio: number }> }[] }>(path.join(dir, 'face-studio-production.json'));
      production = new Map(p.rows.map((r) => [r.subject, r.estimates['Five views, photo settings']?.ratio]));
    }
    const rows: Row[] = [];
    for (const item of replay.rows) {
      const ref = refs[String(item.subject)];
      const truth = capture === 'pan-shot-final' ? ref?.reference?.ratio : capture.startsWith('pan-shot') ? ref?.ratio : ref?.reference_ratio;
      const interval = capture === 'pan-shot-final' ? ref?.reference?.ratio_interval : capture === 'pan-shot-fresh' ? ref?.ratio_interval : undefined;
      const baseline = production.get(item.subject);
      if (truth === undefined || baseline === undefined || item.landmarks.length !== 5) continue;
      const predictions: Record<string, number> = {};
      for (const factor of factors) {
        const observations: ViewObservation[] = item.landmarks.map((landmarks, i) => ({
          landmarks: Float32Array.from(landmarks), width: 640, height: 640, distanceCm: 35,
          weight: (i === 0 ? 1.5 : 1) * (i >= 3 ? factor : 1),
        }));
        predictions[`outer_${factor}`] = ratio(fuseShape(observations).positions);
      }
      rows.push({ subject: item.subject, truth, interval, baseline, predictions });
    }
    groups[capture] = rows;
  }
  const pan = [...groups['pan-shot-final'], ...groups['pan-shot-fresh']];
  const multiface = ['multiface-holdout', 'multiface-expansion', 'multiface-fresh-v1', 'multiface-fresh-v2'].flatMap((c) => groups[c]);
  const combined = [...pan, ...multiface];
  const cohorts = { ...groups, 'combined-pan-shot': pan, 'combined-multiface': multiface, 'all-phone-photo': combined };
  const result = {
    protocol: 'All prespecified symmetric multipliers for the two outer ±45-degree slots are reported; no multiplier was selected on held-out labels. Existing frontal weight remains 1.5 and both intermediate weights remain 1.',
    outer_view_weight_multipliers: factors,
    cohorts: Object.fromEntries(Object.entries(cohorts).map(([name, rows]) => [name,
      Object.fromEntries(methods.map((method, i) => [method, summarize(rows, method, 20261223 + i)]))])),
    subject_rows: groups,
  };
  const output = path.join(root, 'view-yaw-weight-ablation.json');
  writeFileSync(output, JSON.stringify(result, null, 2) + '\n');
  console.info(JSON.stringify({ output, cohorts: result.cohorts }, null, 2));
});
