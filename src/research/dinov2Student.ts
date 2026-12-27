/**
 * Pure TypeScript inference for the distilled five-view 64x64 research student.
 * Input is five RGB crops, already bicubic-resized and ImageNet-normalized,
 * concatenated in view-major RGB order into 15x64x64 NCHW Float32 layout.
 * Output is a 468x3 residual in model training units (divide by 10 for cm mesh
 * coordinates, then apply the documented 1.5 mm proposal cap and topology guard).
 */
import {
  dinov2StudentWeightBytes,
  dinov2StudentWeights as w,
} from './dinov2StudentWeights.js';

export const DINOV2_STUDENT_INPUT_FLOATS = 15 * 64 * 64;
export const DINOV2_STUDENT_OUTPUT_FLOATS = 468 * 3;
export const DINOV2_STUDENT_PARAMETER_COUNT = 50_443;
export const DINOV2_STUDENT_WEIGHT_BYTES = dinov2StudentWeightBytes;

function conv2d(
  input: Float32Array,
  inputChannels: number,
  inputSize: number,
  outputChannels: number,
  kernel: number,
  stride: number,
  padding: number,
  groups: number,
  weight: Float32Array,
  bias?: Float32Array,
): Float32Array {
  const outputSize = Math.floor((inputSize + 2 * padding - kernel) / stride) + 1;
  const output = new Float32Array(outputChannels * outputSize * outputSize);
  const inputPerGroup = inputChannels / groups;
  const outputPerGroup = outputChannels / groups;
  const kernelArea = kernel * kernel;
  for (let oc = 0; oc < outputChannels; oc += 1) {
    const group = Math.floor(oc / outputPerGroup);
    const inputStart = group * inputPerGroup;
    const weightStart = oc * inputPerGroup * kernelArea;
    const outputStart = oc * outputSize * outputSize;
    for (let oy = 0; oy < outputSize; oy += 1) {
      const iy0 = oy * stride - padding;
      for (let ox = 0; ox < outputSize; ox += 1) {
        const ix0 = ox * stride - padding;
        let sum = bias ? bias[oc] : 0;
        for (let icg = 0; icg < inputPerGroup; icg += 1) {
          const inputStartForChannel = (inputStart + icg) * inputSize * inputSize;
          const kernelStart = weightStart + icg * kernelArea;
          for (let ky = 0; ky < kernel; ky += 1) {
            const iy = iy0 + ky;
            if (iy < 0 || iy >= inputSize) continue;
            const row = inputStartForChannel + iy * inputSize;
            const kernelRow = kernelStart + ky * kernel;
            for (let kx = 0; kx < kernel; kx += 1) {
              const ix = ix0 + kx;
              if (ix >= 0 && ix < inputSize) {
                sum += input[row + ix] * weight[kernelRow + kx];
              }
            }
          }
        }
        output[outputStart + oy * outputSize + ox] = sum;
      }
    }
  }
  return output;
}

function batchNormRelu(
  input: Float32Array,
  channels: number,
  size: number,
  prefix: 'encoder.2' | 'encoder.6' | 'encoder.10',
): Float32Array {
  const gamma = w[`${prefix}.weight`];
  const beta = w[`${prefix}.bias`];
  const mean = w[`${prefix}.running_mean`];
  const variance = w[`${prefix}.running_var`];
  const plane = size * size;
  for (let channel = 0; channel < channels; channel += 1) {
    const scale = gamma[channel] / Math.sqrt(variance[channel] + 1e-5);
    const shift = beta[channel] - mean[channel] * scale;
    const start = channel * plane;
    for (let i = 0; i < plane; i += 1) {
      const value = input[start + i] * scale + shift;
      input[start + i] = value > 0 ? value : 0;
    }
  }
  return input;
}

function linear(input: Float32Array, outputSize: number, prefix: 'encoder.14' | 'encoder.16'): Float32Array {
  const weight = w[`${prefix}.weight`];
  const bias = w[`${prefix}.bias`];
  const inputSize = input.length;
  const output = new Float32Array(outputSize);
  for (let row = 0; row < outputSize; row += 1) {
    let value = bias[row];
    const offset = row * inputSize;
    for (let column = 0; column < inputSize; column += 1) value += weight[offset + column] * input[column];
    output[row] = value;
  }
  return output;
}

/** Runs one sample; input must contain exactly 15*64*64 normalized floats. */
export function inferDinoStudent(input: Float32Array): Float32Array {
  if (input.length !== DINOV2_STUDENT_INPUT_FLOATS) {
    throw new RangeError(`Expected ${DINOV2_STUDENT_INPUT_FLOATS} input floats; received ${input.length}`);
  }
  let x = conv2d(input, 15, 64, 15, 3, 2, 1, 15, w['encoder.0.weight']);
  x = conv2d(x, 15, 32, 24, 1, 1, 0, 1, w['encoder.1.weight'], w['encoder.1.bias']);
  x = batchNormRelu(x, 24, 32, 'encoder.2');
  x = conv2d(x, 24, 32, 24, 3, 2, 1, 24, w['encoder.4.weight']);
  x = conv2d(x, 24, 16, 32, 1, 1, 0, 1, w['encoder.5.weight'], w['encoder.5.bias']);
  x = batchNormRelu(x, 32, 16, 'encoder.6');
  x = conv2d(x, 32, 16, 32, 3, 2, 1, 32, w['encoder.8.weight']);
  x = conv2d(x, 32, 8, 32, 1, 1, 0, 1, w['encoder.9.weight'], w['encoder.9.bias']);
  x = batchNormRelu(x, 32, 8, 'encoder.10');
  const pooled = new Float32Array(32);
  for (let channel = 0; channel < 32; channel += 1) {
    let sum = 0;
    const start = channel * 64;
    for (let i = 0; i < 64; i += 1) sum += x[start + i];
    pooled[channel] = sum / 64;
  }
  const hidden = linear(pooled, 32, 'encoder.14');
  for (let i = 0; i < hidden.length; i += 1) if (hidden[i] < 0) hidden[i] = 0;
  const output = linear(hidden, DINOV2_STUDENT_OUTPUT_FLOATS, 'encoder.16');
  return output;
}
