/**
 * Low-shot domain adaptation for the five-view endpoint correction head.
 *
 * With zero target labels, the AST-trained ridge head is used unchanged. With
 * one to (threshold - 1) target subjects, only a scalar log-ratio intercept is
 * adapted. Once the threshold is reached, the head is refit on the pooled AST
 * and target labels. This mirrors the evaluated Python adapter and keeps the
 * low-shot regime from fitting unstable feature slopes.
 */

export type AdaptationMode = 'ast_only' | 'target_intercept' | 'full_mixed_head';

export interface HierarchicalEndpointAdapterModel {
  weights: number[];
  intercept: number;
  mode: AdaptationMode;
  lambda: number;
  featureCount: number;
}

function solve(matrix: number[][], rhs: number[]): number[] {
  const n = matrix.length;
  const a = matrix.map((row, i) => [...row, rhs[i]]);
  for (let col = 0; col < n; col += 1) {
    let pivot = col;
    for (let row = col + 1; row < n; row += 1) {
      if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row;
    }
    if (Math.abs(a[pivot][col]) < 1e-12) continue;
    [a[col], a[pivot]] = [a[pivot], a[col]];
    const divisor = a[col][col];
    for (let j = col; j <= n; j += 1) a[col][j] /= divisor;
    for (let row = 0; row < n; row += 1) {
      if (row === col) continue;
      const factor = a[row][col];
      if (!factor) continue;
      for (let j = col; j <= n; j += 1) a[row][j] -= factor * a[col][j];
    }
  }
  return a.map(row => row[n]);
}

function ridgeFit(features: readonly number[][], targets: readonly number[], lambda: number): number[] {
  if (!features.length || features.length !== targets.length) throw new Error('adapter training rows and targets must match');
  const featureCount = features[0].length;
  if (!featureCount || features.some(row => row.length !== featureCount)) throw new Error('adapter feature widths must match');
  const width = featureCount + 1;
  const xtx = Array.from({ length: width }, () => new Array(width).fill(0));
  const xty = new Array(width).fill(0);
  for (let row = 0; row < features.length; row += 1) {
    const x = [1, ...features[row]];
    for (let i = 0; i < width; i += 1) {
      xty[i] += x[i] * targets[row];
      for (let j = 0; j < width; j += 1) xtx[i][j] += x[i] * x[j];
    }
  }
  for (let i = 1; i < width; i += 1) xtx[i][i] += lambda;
  return solve(xtx, xty);
}

function predict(model: readonly number[], features: readonly number[]): number {
  if (model.length !== features.length + 1) throw new Error('adapter feature width does not match model');
  return model[0] + features.reduce((sum, value, index) => sum + value * model[index + 1], 0);
}

function validateTargetRows(features: readonly number[][], targets: readonly number[], expectedWidth: number): void {
  if (features.length !== targets.length) throw new Error('target rows and targets must match');
  if (features.some(row => row.length !== expectedWidth)) throw new Error('target feature width does not match AST features');
}

export function fitHierarchicalEndpointAdapter(
  astFeatures: readonly number[][],
  astLogCorrections: readonly number[],
  targetFeatures: readonly number[][] = [],
  targetLogCorrections: readonly number[] = [],
  lambda = 10,
  fullHeadMinSubjects = 4,
): HierarchicalEndpointAdapterModel {
  if (!astFeatures.length) throw new Error('AST adapter training requires at least one row');
  if (astFeatures.length !== astLogCorrections.length) throw new Error('AST rows and targets must match');
  const featureCount = astFeatures[0].length;
  if (!featureCount || astFeatures.some(row => row.length !== featureCount)) throw new Error('AST feature widths must match');
  validateTargetRows(targetFeatures, targetLogCorrections, featureCount);
  if (!Number.isInteger(fullHeadMinSubjects) || fullHeadMinSubjects < 1) throw new Error('full-head threshold must be positive');
  const base = ridgeFit(astFeatures, astLogCorrections, lambda);
  if (!targetFeatures.length) return { weights: base, intercept: 0, mode: 'ast_only', lambda, featureCount };
  if (targetFeatures.length < fullHeadMinSubjects) {
    const residual = targetFeatures.reduce((sum, row, index) => sum + targetLogCorrections[index] - predict(base, row), 0) / targetFeatures.length;
    return { weights: base, intercept: residual, mode: 'target_intercept', lambda, featureCount };
  }
  return {
    weights: ridgeFit([...astFeatures, ...targetFeatures], [...astLogCorrections, ...targetLogCorrections], lambda),
    intercept: 0,
    mode: 'full_mixed_head',
    lambda,
    featureCount,
  };
}

export function predictHierarchicalLogCorrection(model: HierarchicalEndpointAdapterModel, features: readonly number[]): number {
  if (features.length !== model.featureCount) throw new Error('adapter feature width does not match model');
  return predict(model.weights, features) + model.intercept;
}

export function predictHierarchicalRatio(model: HierarchicalEndpointAdapterModel, rawRatio: number, features: readonly number[]): number {
  if (!(rawRatio > 0)) throw new Error('raw ratio must be positive');
  return rawRatio * Math.exp(predictHierarchicalLogCorrection(model, features));
}

