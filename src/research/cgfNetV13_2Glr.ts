/**
 * Research-only pure-TS forward core for the archived CGF-Net v13.2-GLR
 * Float16 tensor bundle. This implements the tensor-defined network forward
 * pass before EIV tip-slope calibration and the localized zero-flip guard.
 * Those postprocessing contracts are not present in the browser handoff.
 */
import { decodeFloat16 } from './cgfNetProd';
import { localJacobianTopologyGuardWithRingLists } from './cgfNet';

export interface CgfV13_2TensorSpec {
  name: string;
  shape: number[];
  dtype: 'float16';
  byteOffset: number;
  byteLength: number;
}

export interface CgfV13_2TensorSpecDoc {
  totalBytes: number;
  tensors: CgfV13_2TensorSpec[];
}

export interface CgfV13_2ForwardInput {
  /** concat(flat(P663 - canon663), log eigenvalues, nasalObs, zCam), 2,676 values. */
  xGeom: ArrayLike<number>;
  sh9Summary: ArrayLike<number>;
  /** Stage-1 GLR mesh in cm, 468 vertices in xyz order. */
  x0CmFlat: ArrayLike<number>;
}

export interface CgfV13_2ForwardOutput {
  /** Raw mesh before EIV tip-slope calibration and localized topology guard. */
  meshCmFlat: Float32Array;
  alphaGauge: number;
  zRrr: Float32Array;
  nasalDelta: Float32Array;
}

export interface CgfV13_2Topology {
  triangles: number[][];
  adj1Ring: number[][];
}

export interface CgfV13_2GuardedForwardOutput extends CgfV13_2ForwardOutput {
  guardedMeshCmFlat: Float32Array;
  guardRetention: number;
  guardFlips: number;
}

export type CgfV13_2Weights = ReadonlyMap<string, Float32Array>;

const v13_2RingListCache = new WeakMap<number[][], number[][]>();

function getV13_2RingLists(adj1Ring: number[][]): number[][] {
  const cached = v13_2RingListCache.get(adj1Ring);
  if (cached) return cached;
  const ringLists = adj1Ring.map((row) => {
    const neighbors: number[] = [];
    for (let vertex = 0; vertex < row.length; vertex++) if (row[vertex]! > 0) neighbors.push(vertex);
    return neighbors;
  });
  v13_2RingListCache.set(adj1Ring, ringLists);
  return ringLists;
}

export function parseCgfV13_2GlrTensors(spec: CgfV13_2TensorSpecDoc, buffer: ArrayBuffer): CgfV13_2Weights {
  if (buffer.byteLength !== spec.totalBytes) throw new Error(`v13.2 bin length ${buffer.byteLength} != ${spec.totalBytes}`);
  const view = new DataView(buffer);
  const tensors = new Map<string, Float32Array>();
  for (const tensor of spec.tensors) {
    if (tensor.dtype !== 'float16' || tensor.byteLength % 2 !== 0 || tensor.byteLength / 2 !== tensor.shape.reduce((a, b) => a * b, 1)) {
      throw new Error(`invalid v13.2 tensor spec for ${tensor.name}`);
    }
    if (tensor.byteOffset < 0 || tensor.byteOffset + tensor.byteLength > buffer.byteLength) {
      throw new Error(`v13.2 tensor ${tensor.name} is outside the binary`);
    }
    const values = new Float32Array(tensor.byteLength / 2);
    for (let i = 0; i < values.length; i++) values[i] = decodeFloat16(view.getUint16(tensor.byteOffset + i * 2, true));
    tensors.set(tensor.name, values);
  }
  return tensors;
}

function tensor(weights: CgfV13_2Weights, name: string, length: number): Float32Array {
  const value = weights.get(name);
  if (!value || value.length !== length) throw new Error(`missing or invalid v13.2 tensor ${name}: expected ${length}`);
  return value;
}

function clamp(value: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, value));
}

function erf(x: number): number {
  // Abramowitz-Stegun 7.1.26; maximum absolute error is below 1.5e-7.
  const sign = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return sign * y;
}

function geluExactApprox(x: number): number {
  return 0.5 * x * (1 + erf(x * 0.7071067811865476));
}

function dense(x: ArrayLike<number>, weight: Float32Array, bias: Float32Array, rows: number, cols: number): Float32Array {
  if (x.length !== cols || weight.length !== rows * cols || bias.length !== rows) throw new Error('v13.2 dense layer shape mismatch');
  const output = new Float32Array(rows);
  for (let row = 0; row < rows; row++) {
    let sum = bias[row];
    const offset = row * cols;
    for (let col = 0; col < cols; col++) sum += weight[offset + col] * x[col];
    output[row] = Math.fround(sum);
  }
  return output;
}

function matVec(x: ArrayLike<number>, matrix: Float32Array, rows: number, cols: number): Float32Array {
  if (x.length !== rows || matrix.length !== rows * cols) throw new Error('v13.2 matrix-vector shape mismatch');
  const output = new Float32Array(cols);
  for (let col = 0; col < cols; col++) {
    let sum = 0;
    for (let row = 0; row < rows; row++) sum += x[row] * matrix[row * cols + col];
    output[col] = Math.fround(sum);
  }
  return output;
}

/** Tensor-defined network inference only; postprocessing is deliberately separate. */
export function runCgfNetV13_2ForwardCore(input: CgfV13_2ForwardInput, weights: CgfV13_2Weights): CgfV13_2ForwardOutput {
  if (input.xGeom.length !== 2676 || input.sh9Summary.length !== 36 || input.x0CmFlat.length !== 1404) {
    throw new Error('v13.2 forward input dimensions must be 2676 / 36 / 1404');
  }
  const xMu = tensor(weights, 'x_mu', 2676), xSd = tensor(weights, 'x_sd', 2676);
  const xNorm = new Float32Array(2676);
  for (let i = 0; i < xNorm.length; i++) xNorm[i] = Math.fround(clamp((input.xGeom[i] - xMu[i]) / xSd[i], -6, 6));
  const z = matVec(xNorm, tensor(weights, 'U_rrr', 2676 * 48), 2676, 48);
  const zRrr = new Float32Array(z);

  const nMu = tensor(weights, 'n_mu', 16), nSd = tensor(weights, 'n_sd', 16);
  const nNorm = new Float32Array(16);
  for (let i = 0; i < 16; i++) nNorm[i] = Math.fround(clamp((input.xGeom[2652 + i] - nMu[i]) / nSd[i], -5, 5));
  const sMu = tensor(weights, 's_mu', 36), sSd = tensor(weights, 's_sd', 36);
  const sNorm = new Float32Array(36);
  for (let i = 0; i < 36; i++) sNorm[i] = Math.fround(clamp((input.sh9Summary[i] - sMu[i]) / sSd[i], -5, 5));

  const physIn = new Float32Array(64 + 36);
  physIn.set(z, 0); physIn.set(nNorm, 48); physIn.set(sNorm, 64);
  let hidden = dense(physIn,
    tensor(weights, 'net.res_phys.0.weight', 64 * 100),
    tensor(weights, 'net.res_phys.0.bias', 64), 64, 100);
  for (let i = 0; i < hidden.length; i++) hidden[i] = Math.fround(geluExactApprox(hidden[i]));
  const dz = dense(hidden,
    tensor(weights, 'net.res_phys.3.weight', 48 * 64),
    tensor(weights, 'net.res_phys.3.bias', 48), 48, 64);
  for (let i = 0; i < 48; i++) zRrr[i] = Math.fround(z[i] + dz[i]);

  const physical = matVec(zRrr, tensor(weights, 'V_rrr', 48 * 1404), 48, 1404);
  const b = tensor(weights, 'b_rrr', 1404);
  for (let i = 0; i < 1404; i++) physical[i] = Math.fround(physical[i] + b[i]);

  const nasalIn = new Float32Array(52); nasalIn.set(nNorm, 0); nasalIn.set(sNorm, 16);
  hidden = dense(nasalIn,
    tensor(weights, 'net.nasal_head.0.weight', 32 * 52),
    tensor(weights, 'net.nasal_head.0.bias', 32), 32, 52);
  for (let i = 0; i < hidden.length; i++) hidden[i] = Math.fround(geluExactApprox(hidden[i]));
  const nasalRaw = dense(hidden,
    tensor(weights, 'net.nasal_head.2.weight', 3 * 32),
    tensor(weights, 'net.nasal_head.2.bias', 3), 3, 32);
  const nasalDelta = new Float32Array(3);
  for (let i = 0; i < 3; i++) nasalDelta[i] = Math.fround(0.55 * Math.tanh(nasalRaw[i]));
  const nasalW = tensor(weights, 'nasal_w', 468);

  const zGauge = matVec(z, tensor(weights, 'net.gauge_u', 48 * 16), 48, 16);
  const gaugeLatent = matVec(zGauge, tensor(weights, 'net.gauge_v', 16 * 1404), 16, 1404);
  const zCam = Float32Array.from({ length: 8 }, (_, i) => input.xGeom[2668 + i]);
  let gate = dense(zCam,
    tensor(weights, 'net.alpha_gate.0.weight', 16 * 8),
    tensor(weights, 'net.alpha_gate.0.bias', 16), 16, 8);
  for (let i = 0; i < gate.length; i++) gate[i] = Math.fround(geluExactApprox(gate[i]));
  const gateOut = dense(gate,
    tensor(weights, 'net.alpha_gate.2.weight', 16),
    tensor(weights, 'net.alpha_gate.2.bias', 1), 1, 16);
  const alphaGauge = 1 / (1 + Math.exp(-gateOut[0]));

  const mesh = new Float32Array(1404);
  for (let vertex = 0; vertex < 468; vertex++) {
    const weight = nasalW[vertex];
    for (let axis = 0; axis < 3; axis++) {
      const i = vertex * 3 + axis;
      mesh[i] = Math.fround(input.x0CmFlat[i] + physical[i] + alphaGauge * gaugeLatent[i] + weight * nasalDelta[axis]);
    }
  }
  return { meshCmFlat: mesh, alphaGauge, zRrr, nasalDelta };
}

/**
 * Apply the repository's documented localized 1-ring Jacobian guard to the
 * v13.2 raw mesh, using the supplied Stage-1 GLR mesh as the guard base.
 * EIV tip-slope calibration is a separate upstream/downstream postprocess and
 * is intentionally not implied by this helper.
 */
export function runCgfNetV13_2WithTopologyGuard(
  input: CgfV13_2ForwardInput,
  weights: CgfV13_2Weights,
  topology: CgfV13_2Topology,
): CgfV13_2GuardedForwardOutput {
  const forward = runCgfNetV13_2ForwardCore(input, weights);
  if (topology.triangles.length === 0 || topology.adj1Ring.length !== 468 || topology.adj1Ring.some((row) => row.length !== 468)) {
    throw new Error('v13.2 topology must contain triangles and a 468x468 one-ring matrix');
  }
  const base: number[][] = Array.from({ length: 468 }, (_, vertex) => [
    input.x0CmFlat[vertex * 3]!, input.x0CmFlat[vertex * 3 + 1]!, input.x0CmFlat[vertex * 3 + 2]!,
  ]);
  const delta: number[][] = Array.from({ length: 468 }, (_, vertex) => [
    forward.meshCmFlat[vertex * 3]! - base[vertex]![0]!,
    forward.meshCmFlat[vertex * 3 + 1]! - base[vertex]![1]!,
    forward.meshCmFlat[vertex * 3 + 2]! - base[vertex]![2]!,
  ]);
  const guarded = localJacobianTopologyGuardWithRingLists(base, delta, topology.triangles, getV13_2RingLists(topology.adj1Ring), 0.1, 12);
  const guardedMeshCmFlat = new Float32Array(1404);
  for (let vertex = 0; vertex < 468; vertex++) {
    guardedMeshCmFlat[vertex * 3] = guarded.positions[vertex]![0]!;
    guardedMeshCmFlat[vertex * 3 + 1] = guarded.positions[vertex]![1]!;
    guardedMeshCmFlat[vertex * 3 + 2] = guarded.positions[vertex]![2]!;
  }
  return { ...forward, guardedMeshCmFlat, guardRetention: guarded.retention, guardFlips: guarded.flips };
}
