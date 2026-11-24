/**
 * Synthetic data for reconstruction tests: a perturbed "true" face and MediaPipe-format observations of it.
 * Test-only support code (pure, deterministic, seeded PRNG).
 */
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES, CANONICAL_UVS, VERTEX_COUNT } from '../../data/canonicalFace';
import { createImage, type RGBAImage } from '../../core/image';
import { LM } from '../../core/landmarks';
import { applySim, type Similarity } from '../align';
import { expSO3, gaussianSampler, mat3Mul, smoothstep, type Mat3 } from '../math';
import { vertexNormals } from '../mesh';

const N = VERTEX_COUNT;

/**
 * Canonical face with a smooth, deterministic, non-uniform perturbation (cm):
 * wider nose (+30% around the nose), higher nose bridge/tip (+5 mm), longer chin (+11 mm), wider jaw (+10%).
 * The whole head is then scaled by `headScale` (true faces are not canonical-sized).
 */
export function makeTrueFace(headScale = 1.07): Float64Array {
  const p = Float64Array.from(CANONICAL_POSITIONS);
  for (let i = 0; i < N; i++) {
    let x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
    const dn = Math.hypot(x / 2.6, (y + 0.8) / 2.6);
    const nose = Math.exp(-dn * dn * 1.5);
    x *= 1 + 0.3 * nose;
    const dorsum = Math.exp(-(x * x) / 1.2) * smoothstep(-3.2, -1.0, y) * (1 - smoothstep(3.5, 5.5, y));
    z += 0.5 * dorsum;
    y -= 1.1 * smoothstep(-5.0, -9.4, y);
    x *= 1 + 0.1 * smoothstep(-2, -7, y) * smoothstep(2.5, 6, Math.abs(x));
    p[i * 3] = x * headScale; p[i * 3 + 1] = y * headScale; p[i * 3 + 2] = z * headScale;
  }
  return p;
}

/** Iris centres (left, right) for a face: eye-corner midpoints, nudged forward onto the cornea. */
export function irisCentres(face: Float64Array): { left: [number, number, number]; right: [number, number, number] } {
  const mid = (a: number, b: number): [number, number, number] => [
    0.5 * (face[a * 3] + face[b * 3]), 0.5 * (face[a * 3 + 1] + face[b * 3 + 1]), 0.5 * (face[a * 3 + 2] + face[b * 3 + 2]) + 0.25,
  ];
  return { left: mid(LM.eyeOuterLeft, LM.eyeInnerLeft), right: mid(LM.eyeOuterRight, LM.eyeInnerRight) };
}

/** Face->camera rotation for a head pose (yaw > 0 turns toward subject's left, pitch > 0 chin up). */
export function poseRotation(yawDeg: number, pitchDeg: number, rollDeg = 0): Mat3 {
  const r = Math.PI / 180;
  const Ry = expSO3(0, yawDeg * r, 0);
  const Rx = expSO3(-pitchDeg * r, 0, 0);
  const Rz = expSO3(0, 0, rollDeg * r);
  return mat3Mul(Rz, mat3Mul(Ry, Rx));
}

export interface SynthViewOptions {
  width: number;
  height: number;
  pxPerCm: number;
  noiseXYpx: number;
  noiseZpx: number;
  rand: () => number;
  /** Offset of the face centre from the image centre, pixels. */
  offset?: [number, number];
  /** Replace camera-facing-away vertices with the mean-shape guess (default true). */
  hallucinate?: boolean;
}

export interface SynthView {
  landmarks: Float32Array;
  /** True face -> raw observation frame (x*W, -y*H, -z*W) similarity. */
  sim: Similarity;
}

/**
 * Projects a face into MediaPipe landmark format (weak perspective, like MediaPipe's own z convention).
 * Image-plane noise is small, depth noise large. Vertices facing away from the camera are replaced by the
 * canonical mean-shape guess (what a real landmark regressor does for points it cannot see), plus noise.
 */
export function renderLandmarks(face: Float64Array, yawDeg: number, pitchDeg: number, opts: SynthViewOptions, rollDeg = 0): SynthView {
  const gauss = gaussianSampler(opts.rand);
  const R = poseRotation(yawDeg, pitchDeg, rollDeg);
  const [ox, oy] = opts.offset ?? [0, 0];
  const sim: Similarity = { s: opts.pxPerCm, R, t: [opts.width / 2 + ox, -opts.height / 2 - oy, 0] };
  const normals = vertexNormals(face, CANONICAL_TRIANGLES, N);
  // The mean-shape guess is the canonical face scaled to the subject's size, placed with the same pose.
  const canon = Float64Array.from(CANONICAL_POSITIONS);
  const sizeRatio = Math.hypot(face[LM.eyeOuterLeft * 3] - face[LM.eyeOuterRight * 3], 0) / Math.hypot(canon[LM.eyeOuterLeft * 3] - canon[LM.eyeOuterRight * 3], 0);
  for (let j = 0; j < canon.length; j++) canon[j] *= sizeRatio;
  const lm = new Float32Array(478 * 3);
  const write = (i: number, c: [number, number, number]): void => {
    lm[i * 3] = (c[0] + gauss() * opts.noiseXYpx) / opts.width;
    lm[i * 3 + 1] = -(c[1] + gauss() * opts.noiseXYpx) / opts.height;
    lm[i * 3 + 2] = -(c[2] + gauss() * opts.noiseZpx) / opts.width;
  };
  for (let i = 0; i < N; i++) {
    const nz = R[6] * normals[i * 3] + R[7] * normals[i * 3 + 1] + R[8] * normals[i * 3 + 2];
    write(i, applySim(sim, nz > -0.05 || opts.hallucinate === false ? face : canon, i));
  }
  const iris = irisCentres(face);
  const irisPts = new Float64Array([...iris.right, ...iris.left]);
  // MediaPipe iris block: 468 = right centre (+4 contour), 473 = left centre (+4 contour).
  for (let j = 0; j < 5; j++) write(468 + j, applySim(sim, irisPts, 0));
  for (let j = 0; j < 5; j++) write(473 + j, applySim(sim, irisPts, 1));
  return { landmarks: lm, sim };
}

/** Mean vertex distance after the best similarity alignment of `a` onto `b` (b's units). */
export function alignedError(a: ArrayLike<number>, b: ArrayLike<number>, align: (a: ArrayLike<number>, b: ArrayLike<number>) => Similarity): number {
  const sim = align(a, b);
  let s = 0;
  for (let i = 0; i < N; i++) {
    const p = applySim(sim, a, i);
    s += Math.hypot(p[0] - b[i * 3], p[1] - b[i * 3 + 1], p[2] - b[i * 3 + 2]);
  }
  return s / N;
}

/** A smooth RGB pattern over UV space (0..255) used as the ground-truth skin texture in bake tests. */
export function uvPattern(u: number, v: number): [number, number, number] {
  return [
    150 + 60 * Math.sin(2 * Math.PI * 3 * u),
    120 + 50 * Math.cos(2 * Math.PI * 4 * v),
    100 + 40 * Math.sin(2 * Math.PI * (2 * u + 3 * v)),
  ];
}

/**
 * Renders `face` (textured with `tex(u, v)`) through `sim` into a width x height image with a z-buffer.
 * Weak perspective, so screen-space barycentrics are exact. `gain` simulates a per-view exposure change.
 */
export function renderImage(
  face: ArrayLike<number>, sim: Similarity, width: number, height: number,
  tex: (u: number, v: number) => [number, number, number] = uvPattern, gain: [number, number, number] = [1, 1, 1],
): RGBAImage {
  const img = createImage(width, height, [40, 40, 40, 255]);
  const z = new Float32Array(width * height).fill(-Infinity);
  const sx = new Float64Array(N), sy = new Float64Array(N), sz = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const q = applySim(sim, face, i);
    sx[i] = q[0]; sy[i] = -q[1]; sz[i] = q[2];
  }
  const T = CANONICAL_TRIANGLES;
  for (let t = 0; t < T.length; t += 3) {
    const a = T[t], b = T[t + 1], c = T[t + 2];
    const det = (sy[b] - sy[c]) * (sx[a] - sx[c]) + (sx[c] - sx[b]) * (sy[a] - sy[c]);
    if (Math.abs(det) < 1e-9) continue;
    const x0 = Math.max(0, Math.floor(Math.min(sx[a], sx[b], sx[c]))), x1 = Math.min(width - 1, Math.ceil(Math.max(sx[a], sx[b], sx[c])));
    const y0 = Math.max(0, Math.floor(Math.min(sy[a], sy[b], sy[c]))), y1 = Math.min(height - 1, Math.ceil(Math.max(sy[a], sy[b], sy[c])));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const px = x + 0.5, py = y + 0.5;
        const l0 = ((sy[b] - sy[c]) * (px - sx[c]) + (sx[c] - sx[b]) * (py - sy[c])) / det;
        const l1 = ((sy[c] - sy[a]) * (px - sx[c]) + (sx[a] - sx[c]) * (py - sy[c])) / det;
        const l2 = 1 - l0 - l1;
        if (l0 < 0 || l1 < 0 || l2 < 0) continue;
        const depth = l0 * sz[a] + l1 * sz[b] + l2 * sz[c];
        const k = y * width + x;
        if (depth <= z[k]) continue;
        z[k] = depth;
        const u = l0 * CANONICAL_UVS[a * 2] + l1 * CANONICAL_UVS[b * 2] + l2 * CANONICAL_UVS[c * 2];
        const v = l0 * CANONICAL_UVS[a * 2 + 1] + l1 * CANONICAL_UVS[b * 2 + 1] + l2 * CANONICAL_UVS[c * 2 + 1];
        const col = tex(u, v);
        img.data[k * 4] = col[0] * gain[0]; img.data[k * 4 + 1] = col[1] * gain[1]; img.data[k * 4 + 2] = col[2] * gain[2];
      }
    }
  }
  return img;
}
