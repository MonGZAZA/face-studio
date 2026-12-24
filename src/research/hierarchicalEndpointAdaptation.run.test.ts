import { describe, expect, it } from 'vitest';
import {
  fitHierarchicalEndpointAdapter,
  predictHierarchicalLogCorrection,
  predictHierarchicalRatio,
} from './hierarchicalEndpointAdaptation';

const astFeatures = Array.from({ length: 40 }, (_, row) => [row / 10, (row % 7) / 10, (row % 5) / 10]);
const astTargets = astFeatures.map(([a, b, c]) => 0.2 * a - 0.1 * b + 0.05 * c);

describe('hierarchical endpoint adaptation', () => {
  it('keeps the AST head unchanged without target labels', () => {
    const model = fitHierarchicalEndpointAdapter(astFeatures, astTargets);
    expect(model.mode).toBe('ast_only');
    expect(model.intercept).toBe(0);
  });

  it('adapts only an intercept below the full-head threshold', () => {
    const targetFeatures = astFeatures.slice(0, 2);
    const targetTargets = targetFeatures.map((row) => 0.2 * row[0] - 0.1 * row[1] + 0.05 * row[2] + 0.4);
    const model = fitHierarchicalEndpointAdapter(astFeatures, astTargets, targetFeatures, targetTargets, 10, 4);
    expect(model.mode).toBe('target_intercept');
    const residuals = targetFeatures.map((row, index) => predictHierarchicalLogCorrection(model, row) - targetTargets[index]);
    expect(residuals.reduce((sum, value) => sum + value, 0) / residuals.length).toBeCloseTo(0, 10);
  });

  it('switches to a pooled full head at the threshold and predicts ratios', () => {
    const targetFeatures = astFeatures.slice(0, 4);
    const targetTargets = targetFeatures.map((row) => 0.2 * row[0] - 0.1 * row[1] + 0.05 * row[2] + 0.4);
    const model = fitHierarchicalEndpointAdapter(astFeatures, astTargets, targetFeatures, targetTargets, 10, 4);
    expect(model.mode).toBe('full_mixed_head');
    expect(predictHierarchicalRatio(model, 1.2, targetFeatures[0])).toBeGreaterThan(1.2);
  });

  it('rejects a non-positive raw ratio', () => {
    const model = fitHierarchicalEndpointAdapter(astFeatures, astTargets);
    expect(() => predictHierarchicalRatio(model, 0, astFeatures[0])).toThrow(/positive/);
  });
});
