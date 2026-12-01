/**
 * Model space (canonical cm) -> frontal photo pixel projection.
 *
 * Two steps, both closed-form least squares:
 *  1. Rigid orientation: Horn's quaternion Procrustes between the base model vertices and the
 *     frontal landmarks lifted to a canonical-handed 3D frame (x*W, -y*H, -z*W). This tells us
 *     which way the head faced in the photo, so we can project orthographically along that view.
 *  2. A 2D affine fit from the orthographic projection (first two rows of R applied to the model)
 *     to the landmark pixels (x*W, y*H). The affine absorbs scale, the y flip, translation and a
 *     little shear / anisotropic lens distortion that the rigid fit cannot.
 *
 * The composition is a 2x3 linear map + translation: px = M * p + t. Only M matters for edits,
 * because edited pixel targets are landmarkPx + M * (edited - base).
 */

export interface PhotoProjection {
  /** 2x3 row-major linear part: [m00 m01 m02 m10 m11 m12]. px = M p + t. */
  m: Float64Array;
  t: [number, number];
  /** 3x3 row-major rotation, model frame -> frontal camera frame (canonical-handed, +Z toward camera). */
  rotation: Float64Array;
  /** RMS distance (px) between projected base vertices and the photo landmarks. */
  rmsPx: number;
}

/** Solve a small dense linear system A x = b (n x n, row-major) by Gaussian elimination with partial pivoting. */
export function solveLinear(a: Float64Array, b: Float64Array, n: number): Float64Array | null {
  const m = new Float64Array(a);
  const x = new Float64Array(b);
  for (let col = 0; col < n; col++) {
    let piv = col;
    let best = Math.abs(m[col * n + col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(m[r * n + col]);
      if (v > best) { best = v; piv = r; }
    }
    if (best < 1e-12) return null;
    if (piv !== col) {
      for (let c = 0; c < n; c++) { const t = m[col * n + c]; m[col * n + c] = m[piv * n + c]; m[piv * n + c] = t; }
      const t = x[col]; x[col] = x[piv]; x[piv] = t;
    }
    const d = m[col * n + col];
    for (let r = col + 1; r < n; r++) {
      const f = m[r * n + col] / d;
      if (f === 0) continue;
      for (let c = col; c < n; c++) m[r * n + c] -= f * m[col * n + c];
      x[r] -= f * x[col];
    }
  }
  for (let r = n - 1; r >= 0; r--) {
    let s = x[r];
    for (let c = r + 1; c < n; c++) s -= m[r * n + c] * x[c];
    x[r] = s / m[r * n + r];
  }
  for (let i = 0; i < n; i++) if (!Number.isFinite(x[i])) return null;
  return x;
}

/** Cyclic Jacobi eigen-decomposition of a symmetric 4x4 matrix. Returns the eigenvector of the largest eigenvalue. */
function largestEigenvector4(sym: Float64Array): Float64Array {
  const a = new Float64Array(sym);
  const v = new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  for (let sweep = 0; sweep < 50; sweep++) {
    let off = 0;
    for (let p = 0; p < 3; p++) for (let q = p + 1; q < 4; q++) off += a[p * 4 + q] * a[p * 4 + q];
    if (off < 1e-22) break;
    for (let p = 0; p < 3; p++) {
      for (let q = p + 1; q < 4; q++) {
        const apq = a[p * 4 + q];
        if (Math.abs(apq) < 1e-300) continue;
        // Rotation angle that zeroes a[p][q].
        const theta = (a[q * 4 + q] - a[p * 4 + p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < 4; k++) {
          const akp = a[k * 4 + p], akq = a[k * 4 + q];
          a[k * 4 + p] = c * akp - s * akq;
          a[k * 4 + q] = s * akp + c * akq;
        }
        for (let k = 0; k < 4; k++) {
          const apk = a[p * 4 + k], aqk = a[q * 4 + k];
          a[p * 4 + k] = c * apk - s * aqk;
          a[q * 4 + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < 4; k++) {
          const vkp = v[k * 4 + p], vkq = v[k * 4 + q];
          v[k * 4 + p] = c * vkp - s * vkq;
          v[k * 4 + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  let best = 0;
  for (let i = 1; i < 4; i++) if (a[i * 4 + i] > a[best * 4 + best]) best = i;
  return new Float64Array([v[best], v[4 + best], v[8 + best], v[12 + best]]);
}

/**
 * Best rotation R (3x3 row-major, det +1) minimising sum |R p_i - q_i|^2 over centred point sets
 * (Horn 1987: the optimal unit quaternion is the top eigenvector of a 4x4 matrix built from the
 * cross-covariance).
 */
export function procrustesRotation(p: Float64Array, q: Float64Array, count: number): Float64Array {
  let pcx = 0, pcy = 0, pcz = 0, qcx = 0, qcy = 0, qcz = 0;
  for (let i = 0; i < count; i++) {
    pcx += p[i * 3]; pcy += p[i * 3 + 1]; pcz += p[i * 3 + 2];
    qcx += q[i * 3]; qcy += q[i * 3 + 1]; qcz += q[i * 3 + 2];
  }
  pcx /= count; pcy /= count; pcz /= count; qcx /= count; qcy /= count; qcz /= count;
  let sxx = 0, sxy = 0, sxz = 0, syx = 0, syy = 0, syz = 0, szx = 0, szy = 0, szz = 0;
  for (let i = 0; i < count; i++) {
    const px = p[i * 3] - pcx, py = p[i * 3 + 1] - pcy, pz = p[i * 3 + 2] - pcz;
    const qx = q[i * 3] - qcx, qy = q[i * 3 + 1] - qcy, qz = q[i * 3 + 2] - qcz;
    sxx += px * qx; sxy += px * qy; sxz += px * qz;
    syx += py * qx; syy += py * qy; syz += py * qz;
    szx += pz * qx; szy += pz * qy; szz += pz * qz;
  }
  const n = new Float64Array([
    sxx + syy + szz, syz - szy, szx - sxz, sxy - syx,
    syz - szy, sxx - syy - szz, sxy + syx, szx + sxz,
    szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy,
    sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz,
  ]);
  const [w, x, y, z] = largestEigenvector4(n);
  const len = Math.hypot(w, x, y, z) || 1;
  const qw = w / len, qx = x / len, qy = y / len, qz = z / len;
  return new Float64Array([
    1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy),
    2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx),
    2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy),
  ]);
}

/** Least-squares affine map from k-dimensional inputs (plus a constant) to one output coordinate. */
function fitAffineRow(inputs: Float64Array, k: number, target: Float64Array, count: number): Float64Array | null {
  const n = k + 1;
  const ata = new Float64Array(n * n);
  const atb = new Float64Array(n);
  const row = new Float64Array(n);
  for (let i = 0; i < count; i++) {
    for (let c = 0; c < k; c++) row[c] = inputs[i * k + c];
    row[k] = 1;
    for (let r = 0; r < n; r++) {
      atb[r] += row[r] * target[i];
      for (let c = 0; c < n; c++) ata[r * n + c] += row[r] * row[c];
    }
  }
  return solveLinear(ata, atb, n);
}

/**
 * Fit the model -> photo projection.
 * @param base 468*3 unedited model positions (cm).
 * @param landmarks normalised MediaPipe landmarks of the photo (>= count*3 values).
 */
export function fitProjection(
  base: Float32Array, landmarks: Float32Array, width: number, height: number, count = 468,
): PhotoProjection {
  const p = new Float64Array(count * 3);
  const q = new Float64Array(count * 3);
  const px = new Float64Array(count);
  const py = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    p[i * 3] = base[i * 3]; p[i * 3 + 1] = base[i * 3 + 1]; p[i * 3 + 2] = base[i * 3 + 2];
    const lx = landmarks[i * 3], ly = landmarks[i * 3 + 1], lz = landmarks[i * 3 + 2] || 0;
    q[i * 3] = lx * width; q[i * 3 + 1] = -ly * height; q[i * 3 + 2] = -lz * width;
    px[i] = lx * width; py[i] = ly * height;
  }

  let rotation = procrustesRotation(p, q, count);
  let m: Float64Array | null = null;
  let t: [number, number] = [0, 0];

  // Step 2: affine from orthographic (a, b) = rows 0,1 of R p  to pixels.
  const ab = new Float64Array(count * 2);
  for (let i = 0; i < count; i++) {
    const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
    ab[i * 2] = rotation[0] * x + rotation[1] * y + rotation[2] * z;
    ab[i * 2 + 1] = rotation[3] * x + rotation[4] * y + rotation[5] * z;
  }
  const cx = fitAffineRow(ab, 2, px, count);
  const cy = fitAffineRow(ab, 2, py, count);
  if (cx && cy) {
    m = new Float64Array(6);
    for (let c = 0; c < 3; c++) {
      m[c] = cx[0] * rotation[c] + cx[1] * rotation[3 + c];
      m[3 + c] = cy[0] * rotation[c] + cy[1] * rotation[3 + c];
    }
    t = [cx[2], cy[2]];
  } else {
    // Degenerate rotation estimate (e.g. flat/garbage landmarks): fall back to a general affine
    // camera fitted directly from 3D model points to pixels.
    const dx = fitAffineRow(p, 3, px, count);
    const dy = fitAffineRow(p, 3, py, count);
    if (dx && dy) {
      m = new Float64Array([dx[0], dx[1], dx[2], dy[0], dy[1], dy[2]]);
      t = [dx[3], dy[3]];
    } else {
      m = new Float64Array([1, 0, 0, 0, -1, 0]);
      t = [width / 2, height / 2];
      rotation = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    }
  }

  let se = 0;
  for (let i = 0; i < count; i++) {
    const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
    const ex = m[0] * x + m[1] * y + m[2] * z + t[0] - px[i];
    const ey = m[3] * x + m[4] * y + m[5] * z + t[1] - py[i];
    se += ex * ex + ey * ey;
  }
  return { m, t, rotation, rmsPx: Math.sqrt(se / count) };
}

/** MediaPipe's assumed camera (vertical FOV 63 deg) and the near-constant human iris diameter (cm). */
const MEDIAPIPE_VFOV_DEG = 63;
const IRIS_DIAMETER_CM = 1.17;

/** MediaPipe's assumed focal length in pixels for an image of this height (vertical FOV 63 deg). */
export function assumedFocalPx(height: number): number {
  return (height / 2) / Math.tan((MEDIAPIPE_VFOV_DEG / 2) * Math.PI / 180);
}

/**
 * Camera distance (cm) of the photographed face from the vertical iris diameter under MediaPipe's
 * assumed focal length; null without iris landmarks (then the photo is treated as orthographic).
 */
export function photoDistanceCm(landmarks: ArrayLike<number>, width: number, height: number): number | null {
  if (landmarks.length < 478 * 3) return null;
  const f0 = (height / 2) / Math.tan((MEDIAPIPE_VFOV_DEG / 2) * Math.PI / 180);
  let sum = 0, cnt = 0;
  for (const c of [468, 473]) {
    const d = (a: number, b: number) =>
      Math.hypot((landmarks[a * 3] - landmarks[b * 3]) * width, (landmarks[a * 3 + 1] - landmarks[b * 3 + 1]) * height);
    const diam = Math.max(d(c + 1, c + 3), d(c + 2, c + 4));
    if (Number.isFinite(diam) && diam > 1) { sum += diam; cnt++; }
  }
  if (!cnt) return null;
  const D = (f0 * IRIS_DIAMETER_CM) / (sum / cnt);
  return D > 8 && D < 2000 ? D : null;
}

/**
 * Per-vertex perspective terms for projecting EDIT displacements into a photo taken at distance D.
 * The global affine fit carries the AVERAGE magnification; a vertex at depth d really magnifies by
 * D/d relative to the reference, so a displacement delta maps (to first order of a pinhole) to
 *     dpx = gain_i * M delta  +  (px_i - c) * dz_i / (D * rho_i),     rho_i = d_i / D = 1 - z_i / D
 * with gain_i = (1/rho_i) / mean(1/rho), z_i the camera-space depth of the vertex toward the camera
 * (cm, relative to the model origin), dz_i the displacement toward the camera and c the image centre.
 */
export function perspectiveGains(depthTowardCamera: Float64Array, D: number | null): { gain: Float64Array; radial: Float64Array } {
  const n = depthTowardCamera.length;
  const gain = new Float64Array(n).fill(1), radial = new Float64Array(n);
  if (D === null) return { gain, radial };
  let mean = 0;
  for (let i = 0; i < n; i++) {
    const rho = Math.min(1.6, Math.max(0.6, 1 - depthTowardCamera[i] / D));
    gain[i] = 1 / rho;
    radial[i] = 1 / (D * rho);
    mean += gain[i];
  }
  mean /= n;
  for (let i = 0; i < n; i++) gain[i] /= mean;
  return { gain, radial };
}
