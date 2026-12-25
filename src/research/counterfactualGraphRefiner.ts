/**
 * Browser-safe forward pass for the research graph refiner.
 *
 * The weights are exported from research/train_counterfactual_graph_refiner.py.
 * This module intentionally has no torch/runtime dependency; it operates on a
 * registered 468x3 mesh in centimetres and returns the learned displacement.
 */
export interface GraphRefinerLayer {
  weight: number[][];
  bias: number[];
}

export interface GraphRefinerNorm {
  weight: number[];
  bias: number[];
  eps: number;
}

export interface GraphRefinerModel {
  format: string;
  vertexCount: number;
  hidden: number;
  coordinateUnit: string;
  adjacency: Array<{ indices: number[]; weights: number[] }>;
  layers: {
    in: GraphRefinerLayer;
    mid: GraphRefinerLayer;
    norm: GraphRefinerNorm;
    out: GraphRefinerLayer;
  };
}

const relu = (value: number): number => value > 0 ? value : 0;

function assertMesh(mesh: ArrayLike<number>, model: GraphRefinerModel): void {
  const expected = model.vertexCount * 3;
  if (mesh.length !== expected) throw new Error(`Graph refiner expected ${expected} coordinates, got ${mesh.length}`);
  if (model.vertexCount !== 468 || model.hidden <= 0) throw new Error('Unsupported graph-refiner model dimensions');
}

function project(input: ArrayLike<number>, weight: number[][], bias: number[], rows: number, inputWidth: number): Float64Array {
  const output = new Float64Array(rows);
  for (let row = 0; row < rows; row++) {
    let value = bias[row] ?? 0;
    const weights = weight[row];
    for (let column = 0; column < inputWidth; column++) value += (weights[column] ?? 0) * input[column];
    output[row] = value;
  }
  return output;
}

function propagate(features: Float64Array, model: GraphRefinerModel): Float64Array {
  const output = new Float64Array(features.length);
  for (let vertex = 0; vertex < model.vertexCount; vertex++) {
    const neighbours = model.adjacency[vertex];
    const destination = vertex * model.hidden;
    for (let n = 0; n < neighbours.indices.length; n++) {
      const source = neighbours.indices[n] * model.hidden;
      const scale = neighbours.weights[n] ?? 0;
      for (let channel = 0; channel < model.hidden; channel++) output[destination + channel] += scale * features[source + channel];
    }
  }
  return output;
}

/** Return the learned 468x3 displacement, in the model's coordinate unit. */
export function applyCounterfactualGraphRefiner(mesh: ArrayLike<number>, model: GraphRefinerModel): Float64Array {
  assertMesh(mesh, model);
  const hidden = model.hidden;
  const first = new Float64Array(model.vertexCount * hidden);
  for (let vertex = 0; vertex < model.vertexCount; vertex++) {
    const input = [mesh[vertex * 3], mesh[vertex * 3 + 1], mesh[vertex * 3 + 2]];
    first.set(project(input, model.layers.in.weight, model.layers.in.bias, hidden, 3).map(relu), vertex * hidden);
  }
  const propagated = propagate(first, model);
  const mixed = new Float64Array(propagated.length);
  for (let vertex = 0; vertex < model.vertexCount; vertex++) {
    const input = propagated.subarray(vertex * hidden, (vertex + 1) * hidden);
    mixed.set(project(input, model.layers.mid.weight, model.layers.mid.bias, hidden, hidden).map(relu), vertex * hidden);
  }
  const normalized = new Float64Array(mixed.length);
  for (let vertex = 0; vertex < model.vertexCount; vertex++) {
    const offset = vertex * hidden;
    let mean = 0;
    for (let channel = 0; channel < hidden; channel++) mean += first[offset + channel] + mixed[offset + channel];
    mean /= hidden;
    let variance = 0;
    for (let channel = 0; channel < hidden; channel++) {
      const centered = first[offset + channel] + mixed[offset + channel] - mean;
      variance += centered * centered;
    }
    const scale = 1 / Math.sqrt(variance / hidden + model.layers.norm.eps);
    for (let channel = 0; channel < hidden; channel++) {
      const value = (first[offset + channel] + mixed[offset + channel] - mean) * scale;
      normalized[offset + channel] = value * model.layers.norm.weight[channel] + model.layers.norm.bias[channel];
    }
  }
  const second = propagate(normalized, model);
  const delta = new Float64Array(model.vertexCount * 3);
  for (let vertex = 0; vertex < model.vertexCount; vertex++) {
    const input = second.subarray(vertex * hidden, (vertex + 1) * hidden).map(relu);
    delta.set(project(input, model.layers.out.weight, model.layers.out.bias, 3, hidden), vertex * 3);
  }
  return delta;
}

export function applyCounterfactualGraphRefinerToMesh(mesh: ArrayLike<number>, model: GraphRefinerModel): Float64Array {
  const delta = applyCounterfactualGraphRefiner(mesh, model);
  const output = Float64Array.from(mesh);
  for (let index = 0; index < output.length; index++) output[index] += delta[index];
  return output;
}
