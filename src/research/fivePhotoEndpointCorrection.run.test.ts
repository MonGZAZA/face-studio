import { describe, expect, it } from 'vitest';
import {
  endpointResidualFeatures,
  trainFourEndpointCorrection,
  correctEndpoint,
  nasalToInnerEyeRatio,
  type EndpointName,
  type EndpointTrainingSample,
} from './fivePhotoEndpointCorrection';

const names: EndpointName[] = ['alarRight', 'alarLeft', 'endocanthionRight', 'endocanthionLeft'];

function sample(offset: number): EndpointTrainingSample {
  const views = [0, 1, 2, 3, 4].map(index => ({
    observed: [100 + offset + index, 200 - offset + index * 0.5] as [number, number],
    projected: [100, 200] as [number, number],
    imageSize: [1000, 1000] as [number, number],
  }));
  // Ground truth is deliberately generated from a simple residual-dependent
  // offset so the test checks the actual fit/predict path, not a fixed output.
  return { initial: [0, 0, 0], truth: [offset / 100, -offset / 200, offset / 300], views };
}

describe('five-photo endpoint correction', () => {
  it('is invariant to the order of input views', () => {
    const views = sample(10).views;
    const forward = endpointResidualFeatures(views);
    const reverse = endpointResidualFeatures([...views].reverse());
    expect(forward).toHaveLength(reverse.length);
    forward.forEach((value, index) => expect(value).toBeCloseTo(reverse[index], 12));
  });

  it('learns scan-supervised endpoint offsets without changing the input point', () => {
    const training = Object.fromEntries(names.map(name => [name, [sample(2), sample(5), sample(10), sample(20), sample(30)]])) as Record<EndpointName, EndpointTrainingSample[]>;
    const model = trainFourEndpointCorrection(training, 1e-6);
    const prediction = correctEndpoint(model.models.alarRight, [0, 0, 0], sample(15).views);
    expect(prediction[0]).toBeCloseTo(0.15, 2);
    expect(prediction[1]).toBeCloseTo(-0.075, 2);
    expect(prediction[2]).toBeCloseTo(0.05, 2);
  });

  it('measures the ratio from corrected 3-D endpoints, not a scalar multiplier', () => {
    const ratio = nasalToInnerEyeRatio({
      alarRight: [1, 0, 0],
      alarLeft: [-1, 0, 0],
      endocanthionRight: [0.5, 0, 0],
      endocanthionLeft: [-0.5, 0, 0],
    });
    expect(ratio).toBeCloseTo(2, 12);
  });

  it('rejects a degenerate inner-eye baseline', () => {
    expect(() => nasalToInnerEyeRatio({
      alarRight: [1, 0, 0],
      alarLeft: [-1, 0, 0],
      endocanthionRight: [0, 0, 0],
      endocanthionLeft: [0, 0, 0],
    })).toThrow(/positive separation/);
  });
});
