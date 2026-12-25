import { describe, expect, it } from 'vitest';
import fixture from '../../research-data/graph-refiner-zero-fixture.json';
import { applyCounterfactualGraphRefiner } from './counterfactualGraphRefiner';
import { counterfactualGraphRefinerModel } from './counterfactualGraphRefinerModel';

describe('counterfactual graph refiner export', () => {
  it('matches the Python checkpoint on a deterministic zero-mesh fixture', () => {
    const delta = applyCounterfactualGraphRefiner(fixture.mesh, counterfactualGraphRefinerModel);
    let maxError = 0;
    for (let i = 0; i < delta.length; i++) maxError = Math.max(maxError, Math.abs(delta[i] - fixture.delta[i]));
    expect(maxError).toBeLessThan(2e-6);
  });

  it('rejects meshes with the wrong registered topology', () => {
    expect(() => applyCounterfactualGraphRefiner(new Float64Array(3), counterfactualGraphRefinerModel)).toThrow(/expected 1404/);
  });
});
