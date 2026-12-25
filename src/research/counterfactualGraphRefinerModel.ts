import exportedModel from './counterfactualGraphRefinerModel.json';
import type { GraphRefinerModel } from './counterfactualGraphRefiner';

/** Frozen research checkpoint exported from the Python training run. */
export const counterfactualGraphRefinerModel = exportedModel as GraphRefinerModel;
