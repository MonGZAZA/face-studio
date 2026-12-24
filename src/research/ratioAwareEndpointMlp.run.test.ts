import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { predictRatioAwareOffsets, type RatioAwareEndpointEnsemble } from './ratioAwareEndpointMlp';

const checkpointPath = resolve(process.cwd(), 'research-data/ratio-aware-endpoint-mlp-checkpoint.json');

describe('ratio-aware endpoint MLP inference', () => {
  it('runs finite offsets for a tiny analytic checkpoint', () => {
    const member = {
      featureMean: new Array(53).fill(0), featureScale: new Array(53).fill(1),
      targetMean: new Array(12).fill(0), targetScale: new Array(12).fill(1),
      hiddenWeights: [new Array(53).fill(0)], hiddenBias: [0],
      outputWeights: Array.from({ length: 12 }, () => [0]), outputBias: new Array(12).fill(0),
    };
    expect(predictRatioAwareOffsets(member, new Array(53).fill(0))).toEqual(new Array(12).fill(0));
  });

  it.skipIf(!existsSync(checkpointPath))('matches every Python Pan Shot prediction from the exported five-seed checkpoint', () => {
    const checkpoint = JSON.parse(readFileSync(checkpointPath, 'utf8')) as {
      members: RatioAwareEndpointEnsemble['members'];
      pan_features: number[][];
      pan_initial_endpoints: number[][][];
      pan_predictions_by_seed: number[][];
      pan_truth: number[];
      pan_mean_prediction_mape_percent: number;
    };
    const seedPredictions = checkpoint.members.map((member, seed) => checkpoint.pan_features.map((features, subject) => {
      const offsets = predictRatioAwareOffsets(member, features);
      const points = checkpoint.pan_initial_endpoints[subject];
      const eye = Math.hypot(points[2][0] - points[3][0], points[2][1] - points[3][1], points[2][2] - points[3][2]);
      const corrected = points.map((point, index) => point.map((value, axis) => value + offsets[index * 3 + axis] * eye));
      const distance = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
      const ratio = distance(corrected[0], corrected[1]) / distance(corrected[2], corrected[3]);
      expect(ratio).toBeCloseTo(checkpoint.pan_predictions_by_seed[seed][subject], 5);
      return ratio;
    }));
    const meanPredictions = checkpoint.pan_truth.map((_, subject) =>
      seedPredictions.reduce((sum, row) => sum + row[subject], 0) / seedPredictions.length);
    const mape = meanPredictions.reduce((sum, prediction, subject) =>
      sum + Math.abs(prediction / checkpoint.pan_truth[subject] - 1) * 100, 0) / meanPredictions.length;
    expect(mape).toBeCloseTo(checkpoint.pan_mean_prediction_mape_percent, 5);
  });
});
