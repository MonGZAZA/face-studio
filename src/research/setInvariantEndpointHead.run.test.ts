import { describe, expect, it } from 'vitest';
import {
  correctSetInvariantEndpoints,
  measureSetInvariantRatio,
  setInvariantEndpointFeatures,
  setEndpointNames,
  trainSetInvariantEndpointHead,
  type EndpointViews,
  type FourEndpoints,
  type SetEndpointTrainingSample,
} from './setInvariantEndpointHead';

function makeSample(value: number): SetEndpointTrainingSample {
  const initial: FourEndpoints = {
    alarRight: [0.6, 0.1, 0.2], alarLeft: [-0.6, 0.1, 0.2],
    endocanthionRight: [1, 0, 0], endocanthionLeft: [-1, 0, 0],
  };
  const truth: FourEndpoints = {
    alarRight: [0.6 + value * 0.002, 0.1 - value * 0.001, 0.2],
    alarLeft: [-0.6 - value * 0.002, 0.1 - value * 0.001, 0.2],
    endocanthionRight: [1, value * 0.0005, 0],
    endocanthionLeft: [-1, value * 0.0005, 0],
  };
  const views = Object.fromEntries(setEndpointNames.map((endpoint, endpointIndex) => [endpoint,
    Array.from({ length: 5 }, (_, viewIndex) => ({
      projected: [320 + endpointIndex * 11, 310 + endpointIndex * 7] as [number, number],
      observed: [320 + endpointIndex * 11 + value + viewIndex * 0.5,
        310 + endpointIndex * 7 - value + viewIndex * 0.25] as [number, number],
      faceSpan: 200,
    })),
  ])) as unknown as EndpointViews;
  return { initial, truth, views };
}

describe('set-invariant four-endpoint correction', () => {
  it('builds the same 53 features regardless of the five-photo order', () => {
    const sample = makeSample(4);
    expect(setInvariantEndpointFeatures(sample.initial, sample.views)).toHaveLength(53);
    const reversed = Object.fromEntries(setEndpointNames.map(name => [name, [...sample.views[name]].reverse()])) as unknown as EndpointViews;
    const forward = setInvariantEndpointFeatures(sample.initial, sample.views);
    const reverse = setInvariantEndpointFeatures(sample.initial, reversed);
    forward.forEach((value, index) => expect(reverse[index]).toBeCloseTo(value, 12));
  });

  it('trains one standardized ridge head and measures the corrected 3-D ratio', () => {
    const training = [1, 2, 3, 4, 5, 6, 7].map(makeSample);
    const model = trainSetInvariantEndpointHead(training, 0.1);
    expect(model.featureMean).toHaveLength(53);
    expect(model.featureScale).toHaveLength(53);
    expect(model.weights).toHaveLength(54);
    expect(model.weights[0]).toHaveLength(12);
    const target = makeSample(4.5);
    const corrected = correctSetInvariantEndpoints(model, target.initial, target.views);
    expect(Object.values(corrected).flat().every(Number.isFinite)).toBe(true);
    expect(measureSetInvariantRatio(corrected)).toBeGreaterThan(0);
    expect(measureSetInvariantRatio(corrected)).not.toBeCloseTo(measureSetInvariantRatio(target.initial), 8);
    // Generated independently with the Python ridge solver used by the benchmark.
    expect(measureSetInvariantRatio(corrected)).toBeCloseTo(0.6090025870282963, 10);
  });

  it('rejects incomplete view sets and invalid face scales', () => {
    const sample = makeSample(2);
    const incomplete = { ...sample.views, alarRight: sample.views.alarRight.slice(0, 4) };
    expect(() => setInvariantEndpointFeatures(sample.initial, incomplete)).toThrow(/exactly 5 views/);
    const invalid = { ...sample.views, alarRight: sample.views.alarRight.map(view => ({ ...view, faceSpan: 0 })) };
    expect(() => setInvariantEndpointFeatures(sample.initial, invalid)).toThrow(/positive/);
  });
});
