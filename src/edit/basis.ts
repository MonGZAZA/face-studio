/**
 * Personalised linear blendshape basis.
 *
 * For every control c we build a per-vertex displacement field B_c (model units at value = 1) from
 * anatomical rules written in the personal face frame (see frame.ts). Rules are evaluated on the
 * mirror-symmetrised mesh in "folded" coordinates (X = |x| >= 0, so one rule serves both sides) and
 * then unfolded (dx = sign(x) * dX). Every mask is a product of C1/C2 compact falloffs, so fields are
 * smooth with no creases, and every length is multiplied by the face scale `s` (IPD ratio) so the
 * physical ranges hold for any face size.
 *
 * Landmark indices passed to `L()` are the SUBJECT-LEFT (+X) member of each pair.
 */
import { LM } from '../core/landmarks';
import { VERTEX_COUNT } from '../data/canonicalFace';
import {
  ellDist,
  fitEvenQuartic,
  plateau,
  ramp,
  smootherstep,
  wendland,
  window1,
  type Vec3,
} from './math';
import { symmetriseField } from './frame';

const INF = 1e9;
const DEG = Math.PI / 180;

export interface RuleContext {
  /** Symmetrised frame coordinates of all vertices. */
  q: Float64Array;
  /** Unit vertex normals of the symmetrised mesh (frame coordinates). */
  nrm: Float64Array;
  /** Face scale (IPD / canonical IPD). */
  s: number;
}

/** A folded rule: given folded position (X>=0,Y,Z) and folded normal, write folded displacement into `out`. */
type Rule = (X: number, Y: number, Z: number, nX: number, nY: number, nZ: number, out: Vec3) => void;

/** Asymmetric ellipsoid distance: separate radii above/below (dy>=0 uses ryUp). r^2 stays C1 at dy=0. */
function ellDistY(dx: number, dy: number, dz: number, rx: number, ryDown: number, ryUp: number, rz: number): number {
  return ellDist(dx, dy, dz, rx, dy >= 0 ? ryUp : ryDown, rz);
}

/** Vertex normals (area weighted) of a mesh given as Float64 coordinates. */
export function vertexNormals(q: Float64Array, tris: ArrayLike<number>, n = VERTEX_COUNT): Float64Array {
  const out = new Float64Array(n * 3);
  for (let t = 0; t < tris.length; t += 3) {
    const a = tris[t], b = tris[t + 1], c = tris[t + 2];
    const ux = q[3 * b] - q[3 * a], uy = q[3 * b + 1] - q[3 * a + 1], uz = q[3 * b + 2] - q[3 * a + 2];
    const vx = q[3 * c] - q[3 * a], vy = q[3 * c + 1] - q[3 * a + 1], vz = q[3 * c + 2] - q[3 * a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const v of [a, b, c]) {
      out[3 * v] += nx;
      out[3 * v + 1] += ny;
      out[3 * v + 2] += nz;
    }
  }
  for (let i = 0; i < n; i++) {
    const l = Math.hypot(out[3 * i], out[3 * i + 1], out[3 * i + 2]) || 1;
    out[3 * i] /= l;
    out[3 * i + 1] /= l;
    out[3 * i + 2] /= l;
  }
  return out;
}

/** Builds every control's displacement field in FRAME coordinates (cm-equivalent model units at value 1). */
export function buildBasisFields(ctx: RuleContext, n = VERTEX_COUNT): Map<string, Float64Array> {
  const { q, s } = ctx;
  const L = (i: number): Vec3 => [q[3 * i], q[3 * i + 1], q[3 * i + 2]];
  const avg = (ids: readonly number[]): Vec3 => {
    const c: Vec3 = [0, 0, 0];
    for (const i of ids) {
      c[0] += q[3 * i];
      c[1] += q[3 * i + 1];
      c[2] += q[3 * i + 2];
    }
    return [c[0] / ids.length, c[1] / ids.length, c[2] / ids.length];
  };
  const mid = (a: Vec3, b: Vec3): Vec3 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];

  // ---- Key personal landmarks (folded, left side) ----------------------------------------------
  const radix = L(LM.noseBridgeTop);          // 168
  const glabella = L(LM.glabella);            // 9
  const supratip = L(5);
  const tipTop = L(LM.noseTipLower);          // 4 (pronasale, most anterior)
  const tipLow = L(LM.noseTip);               // 1
  const subnasale = L(LM.subnasale);          // 2
  const ala = L(LM.alaLeft);                  // 358
  const nostril = L(LM.nostrilLeft);          // 327
  const alaHalf = Math.max(ala[0], 0.8 * s);
  const tipY = (tipTop[1] + tipLow[1]) / 2;
  const tipZ = tipTop[2];

  const eyeC = avg(LM.eyeLeft);
  const eyeW = Math.max(L(LM.eyeOuterLeft)[0] - L(LM.eyeInnerLeft)[0], 1.2 * s);

  const browPts = LM.browLeft.map(L);
  const browInX = Math.min(...browPts.map((p) => p[0]));
  const browOutX = Math.max(...browPts.map((p) => p[0]));

  const lipTop = L(LM.upperLipTop);           // 0
  const lipBot = L(LM.lowerLipBottom);        // 17
  const corner = L(LM.mouthCornerLeft);       // 291
  const sulcus = L(18);                       // mentolabial sulcus
  const chinUpper = L(200);
  const menton = L(LM.chin);                  // 152
  const Xc = Math.max(corner[0], 1.2 * s);

  const zygion = L(454);
  const W = Math.max(zygion[0], 4 * s);       // half bizygomatic width
  const gonion = L(LM.jawAngleLeft);          // 397
  const jawSide = L(LM.jawLeft);              // 288
  const malar = L(LM.cheekboneLeft);          // 352

  // Smooth lip contour curves y(X) (even quartic fits), evaluated with X clamped to the corner.
  const fit = (ids: number[]) => {
    const pts = ids.map(L);
    const [a, b, c] = fitEvenQuartic(pts.map((p) => p[0]), pts.map((p) => p[1]));
    return (X: number) => {
      const x = Math.min(X, Xc);
      const x2 = x * x;
      return a + b * x2 + c * x2 * x2;
    };
  };
  const upperOuter = fit([0, 267, 269, 270, 409, 291]);
  const upperInner = fit([13, 312, 311, 310, 415, 308]);
  const lowerInner = fit([14, 317, 402, 318, 324, 308]);
  const lowerOuter = fit([17, 314, 405, 321, 375, 291]);

  const lipZWin = (Z: number) => window1(Z, corner[2] - 0.6 * s, INF, 1.0 * s, 0);
  const lipLat = (X: number) => window1(X, 0, 0.45 * Xc, 0, 0.55 * Xc + 0.9 * s);
  const mouthYWin = (Y: number, upScale: number) =>
    window1(Y, lipBot[1], lipTop[1], lipBot[1] - sulcus[1] + 0.6 * s, upScale * (subnasale[1] - lipTop[1]));

  // Eye masks. Small: covers the eye opening and lid margins (rigid zone), falls off before the brow.
  const eyeMaskSmall = (X: number, Y: number) => plateau(ellDist(X - eyeC[0], Y - eyeC[1], 0, eyeW, 0.55 * eyeW, 1), 0.55);
  const eyeMaskWide = (X: number, Y: number) => plateau(ellDist(X - eyeC[0], Y - eyeC[1], 0, 1.15 * eyeW, 0.62 * eyeW, 1), 0.5);
  // Brow mask: smooth union 1 - prod(1 - w_k) of Wendland bumps on the brow landmarks (C2, no Voronoi creases).
  const browR = 1.5 * s;
  const browMask = (X: number, Y: number, Z: number) => {
    let keep = 1;
    for (const p of browPts) keep *= 1 - wendland(Math.hypot(X - p[0], Y - p[1], (Z - p[2]) * 0.7) / browR);
    return 1 - keep;
  };

  const rules: Record<string, Rule> = {
    // ================================ FACE ================================
    'face.width': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      const lat = smootherstep((X - 0.35 * W) / (0.55 * W));
      const vert = window1(Y, jawSide[1], malar[1], (jawSide[1] - menton[1]) * 1.1, 4 * s);
      o[0] = 0.3 * s * lat * vert;
    },
    'face.length': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      const w = ramp(Y, subnasale[1], menton[1]) * window1(X, 0, 0.5 * W, 0, 0.6 * W);
      o[1] = -0.5 * s * w;
    },
    'face.vline': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      // Inward pull growing from the subnasale level down to the jaw angle, zero near the midline.
      const w = smootherstep((X - 0.8 * s) / (0.55 * W)) * ramp(Y, subnasale[1], gonion[1]);
      o[0] = -0.4 * s * w;
    },
    'face.cheekbones': (X, Y, Z, nX, nY, nZ, o) => {
      const c = mid(malar, L(347));
      const m = plateau(ellDist(X - c[0], Y - c[1], Z - c[2], 2.2 * s, 1.6 * s, 2.4 * s), 0.45);
      const a = 0.25 * s * m;
      o[0] = a * nX; o[1] = a * nY; o[2] = a * nZ;
    },
    'face.cheekFullness': (X, Y, Z, nX, nY, nZ, o) => {
      const c = mid(L(427), L(416));
      const m = plateau(ellDist(X - c[0], Y - c[1], Z - c[2], 2.0 * s, 1.9 * s, 2.2 * s), 0.45);
      const a = 0.3 * s * m;
      o[0] = a * nX; o[1] = a * nY; o[2] = a * nZ;
    },
    // ================================ JAW & CHIN ================================
    'jaw.width': (X, Y, Z, _nX, _nY, _nZ, o) => {
      const c = mid(gonion, jawSide);
      o[0] = 0.4 * s * plateau(ellDist(X - c[0], Y - c[1], Z - c[2], 2.6 * s, 2.4 * s, 3.0 * s), 0.4);
    },
    'jaw.angle': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Rounds the gonial angle: pushes the corner medially and up along the angle bisector.
      const m = plateau(ellDist(X - gonion[0], Y - gonion[1], Z - gonion[2], 1.6 * s, 1.6 * s, 2.2 * s), 0.15);
      const a = 0.3 * s * m;
      const dl = Math.hypot(0.75, 0.6, 0.1);
      o[0] = (-0.75 / dl) * a; o[1] = (0.6 / dl) * a; o[2] = (0.1 / dl) * a;
    },
    'chin.projection': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      const w = window1(Y, menton[1] - 1 * s, chinUpper[1], 1 * s, lipBot[1] - chinUpper[1]) * window1(X, 0, 0.9 * s, 0, 2.2 * s);
      o[2] = 0.6 * s * w;
    },
    'chin.length': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      const w = ramp(Y, sulcus[1], menton[1]) * window1(X, 0, 1.2 * s, 0, 3.0 * s);
      o[1] = -0.4 * s * w;
      o[2] = 0.06 * s * w;
    },
    'chin.width': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      const xw = 1.8 * s;
      const w = window1(X, 0, xw, 0, 2.0 * s) * window1(Y, menton[1] - 1 * s, chinUpper[1], 1 * s, 1.3 * s);
      o[0] = 0.2 * s * (X / xw) * w;
    },
    // ================================ NOSE ================================
    'nose.bridge': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      const along = window1(Y, supratip[1], radix[1], supratip[1] - tipLow[1], glabella[1] - radix[1] + 0.3 * s);
      o[2] = 0.3 * s * along * window1(X, 0, 0.25 * s, 0, 1.3 * s);
    },
    'nose.width': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Lateral displacement proportional to the distance from the midline (a lateral scale), so the
      // midline itself never moves and each ala moves by 1.5 mm.
      const m =
        window1(X, 0, alaHalf, 0, 1.4 * s) *
        window1(Y, nostril[1], ala[1] + 0.4 * s, (nostril[1] - lipTop[1]) * 0.8, 2.6 * s) *
        window1(Z, ala[2] - 0.3 * s, INF, 1.2 * s, 0);
      o[0] = 0.15 * s * (X / alaHalf) * m;
    },
    'nose.tipProjection': (X, Y, Z, _nX, _nY, _nZ, o) => {
      o[2] = 0.25 * s * plateau(ellDist(X, Y - tipY, Z - tipZ, 0.95 * alaHalf, 1.3 * s, 1.6 * s), 0.3);
    },
    'nose.tipRotation': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Linearised rotation about the transverse axis through the alar base: d = theta * (0, dz, -dy).
      const th = 6 * DEG;
      const m = plateau(ellDistY(X, Y - tipY, Z - tipZ, 1.5 * s, 1.4 * s, 1.9 * s, 2.0 * s), 0.25);
      o[1] = th * (Z - ala[2]) * m;
      o[2] = -th * (Y - ala[1]) * m;
    },
    'nose.tipSize': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Uniform scaling of the lobule about its centre (z damped so the tip does not "inflate").
      const cz = tipZ - 0.6 * s;
      // Wide plateau + stronger gain: the alar lobule (44/274) sits well out on the falloff, so this is
      // what makes the lobule width change by the advertised ~12% at |v| = 1.
      const m = plateau(ellDist(X, Y - tipY, Z - cz, 1.2 * s, 1.0 * s, 1.4 * s), 0.55);
      const k = 0.2 * m;
      o[0] = k * X; o[1] = k * (Y - tipY); o[2] = 0.3 * k * (Z - cz);
    },
    'nose.length': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      const w = Y >= tipLow[1]
        ? ramp(Y, radix[1], tipTop[1])
        : wendland((tipLow[1] - Y) / ((tipLow[1] - lipTop[1]) * 0.9));
      const m = w * window1(X, 0, 0.5 * s, 0, 2.0 * s);
      o[1] = -0.3 * s * m;
      o[2] = 0.075 * s * m;
    },
    // ================================ EYES ================================
    'eyes.size': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      const k = 0.08 * eyeMaskSmall(X, Y);
      o[0] = k * (X - eyeC[0]); o[1] = k * (Y - eyeC[1]);
    },
    'eyes.spacing': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      o[0] = 0.15 * s * eyeMaskWide(X, Y);
    },
    'eyes.height': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      o[1] = 0.2 * s * eyeMaskWide(X, Y);
    },
    'eyes.tilt': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      // Small rotation about the eye centre; on the folded (left) side CCW lifts the outer corner.
      const th = 6 * DEG * eyeMaskSmall(X, Y);
      o[0] = -th * (Y - eyeC[1]); o[1] = th * (X - eyeC[0]);
    },
    // ================================ BROWS ================================
    'brows.height': (X, Y, Z, _nX, _nY, _nZ, o) => {
      o[1] = 0.3 * s * browMask(X, Y, Z);
    },
    'brows.tilt': (X, Y, Z, _nX, _nY, _nZ, o) => {
      const t = smootherstep((X - (browInX - 0.3 * s)) / (browOutX - browInX + 0.6 * s));
      o[1] = 0.3 * s * t * browMask(X, Y, Z);
    },
    // ================================ LIPS ================================
    'lips.upper': (X, Y, Z, _nX, _nY, _nZ, o) => {
      const yi = upperInner(X), yo = upperOuter(X);
      const h = Math.max(yo - yi, 0.12 * s);
      const F = 0.85 * (subnasale[1] - lipTop[1]);
      // Vertical: the vermilion border rises most, the lip line stays put -> taller red lip.
      const gY = Y <= yi ? 0 : Y <= yi + h ? smootherstep((Y - yi) / h) : wendland((Y - yi - h) / F);
      // Forward: peaks on the body of the vermilion.
      const gZ = window1(Y, yi + 0.35 * h, yi + 0.8 * h, 0.35 * h + 0.25 * s, 0.2 * h + 0.8 * F);
      const a = 0.15 * s * lipLat(X) * lipZWin(Z);
      o[1] = a * gY; o[2] = a * gZ;
    },
    'lips.lower': (X, Y, Z, _nX, _nY, _nZ, o) => {
      const yi = lowerInner(X), yo = lowerOuter(X);
      const h = Math.max(yi - yo, 0.12 * s);
      const F = (lipBot[1] - sulcus[1]) + 0.3 * s;
      const gY = Y >= yi ? 0 : Y >= yi - h ? smootherstep((yi - Y) / h) : wendland((yi - h - Y) / F);
      const gZ = window1(Y, yi - 0.8 * h, yi - 0.35 * h, 0.2 * h + 0.8 * F, 0.35 * h + 0.25 * s);
      const a = 0.15 * s * lipLat(X) * lipZWin(Z);
      o[1] = -a * gY; o[2] = a * gZ;
    },
    'lips.width': (X, Y, Z, _nX, _nY, _nZ, o) => {
      const m = window1(X, 0, Xc, 0, 1.4 * s) * mouthYWin(Y, 0.8) * window1(Z, corner[2] - 0.8 * s, INF, 1.2 * s, 0);
      o[0] = 0.2 * s * (X / Xc) * m;
    },
    'lips.position': (X, Y, Z, _nX, _nY, _nZ, o) => {
      const m = window1(X, 0, 0.9 * Xc, 0, 1.4 * s) * mouthYWin(Y, 0.85) * window1(Z, corner[2] - 0.8 * s, INF, 1.2 * s, 0);
      o[1] = 0.2 * s * m;
    },
    'lips.corners': (X, Y, Z, _nX, _nY, _nZ, o) => {
      o[1] = 0.2 * s * plateau(ellDist(X - corner[0], Y - corner[1], Z - corner[2], 1.3 * s, 1.1 * s, 1.5 * s), 0.15);
    },
    'lips.philtrum': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Lip lift: the whole upper lip rises toward the nose; the skin above it compresses linearly
      // to zero at the subnasale (which stays put), the lower lip barely moves.
      const yi = upperInner(X);
      const w = Y >= lipTop[1]
        ? ramp(Y, subnasale[1], lipTop[1])
        : Y >= yi ? 1 : wendland((yi - Y) / (0.5 * s));
      o[1] = 0.12 * s * w * lipLat(X) * lipZWin(Z);
    },
    'lips.cupidBow': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Peaks of the bow (about a third of the way to the corner) rise, the central dip lowers a little.
      const yb = upperOuter(X);
      const border = window1(Y, yb - 0.12 * s, yb + 0.05 * s, 0.3 * s, 0.45 * s);
      const peak = wendland(Math.abs(X - 0.32 * Xc) / (0.32 * Xc));
      const dip = wendland(X / (0.2 * Xc));
      o[1] = 0.085 * s * (peak - 0.6 * dip) * border * lipZWin(Z);
    },
    // ================================ NOSE (bridge detail) ================================
    'nose.radix': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Raises (or deepens) the start of the bridge between the eyes, like radix / dorsal augmentation.
      const m = plateau(ellDistY(X, Y - radix[1], Z - radix[2], 1.5 * s, 1.25 * s, 1.4 * s, 2.0 * s), 0.6);
      o[2] = 0.25 * s * m;
    },
    'nose.hump': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      // A bump centred on the rhinion (bony-cartilage junction, landmark 197): negative = hump reduction.
      const rh = L(197);
      const half = Math.max(0.3 * s, 0.55 * (radix[1] - supratip[1]));
      o[2] = 0.15 * s * wendland(Math.abs(Y - rh[1]) / half) * window1(X, 0, 0.2 * s, 0, 1.0 * s);
    },
    'nose.bridgeWidth': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Lateral scale of the nasal sidewalls between radix and supratip (osteotomy narrowing).
      const bw = 1.0 * s;
      const m =
        window1(X, 0, bw, 0, 0.9 * s) *
        window1(Y, supratip[1], radix[1], 0.6 * s, 0.6 * s) *
        window1(Z, radix[2] - 0.5 * s, INF, 1.0 * s, 0);
      o[0] = 0.12 * s * (X / bw) * m;
    },
    // ================================ NOSE (fine detail) ================================
    'nose.bridgeLower': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Lower dorsum (between rhinion 195 and supratip 5): raise or lower that segment only.
      // Flat core from just above the supratip up to the rhinion region (195), soft falloff beyond.
      const along = window1(Y, supratip[1] + 0.05 * s, L(195)[1], 0.35 * s, 0.45 * s);
      o[2] = 0.18 * s * along * window1(X, 0, 0.22 * s, 0, 1.0 * s) * window1(Z, radix[2] - 0.2 * s, INF, 1.0 * s, 0);
    },
    'nose.supratip': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Just above the tip: negative = deeper supratip break, positive = fuller (polly-beak).
      o[2] = 0.1 * s * wendland(Math.abs(Y - supratip[1]) / (0.55 * s)) * window1(X, 0, 0.25 * s, 0, 0.9 * s) * window1(Z, supratip[2] - 1.2 * s, INF, 0.8 * s, 0);
    },
    'nose.tipWidth': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Lateral scale of the tip lobule (domes) only; the alar base is the 'nose.width' control.
      const m = plateau(ellDist(X, Y - tipY, Z - (tipZ - 0.35 * s), 1.25 * s, 0.85 * s, 0.85 * s), 0.7);
      o[0] = 0.24 * X * m;
    },
    'nose.tipDefinition': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Sharper tip: the dome centre comes forward a little and the ring around it settles back.
      const r = Math.hypot(X, Y - tipY);
      const front = window1(Z, tipZ - 1.2 * s, INF, 0.6 * s, 0);
      o[2] = 0.13 * s * (plateau(r / (0.8 * s), 0.45) - 0.3 * wendland(Math.abs(r - 1.1 * s) / (0.4 * s))) * front;
    },
    'nose.columella': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Columella show: + lowers the columella (more visible in profile), - retracts it.
      const cl = L(94);
      o[1] = -0.08 * s * plateau(ellDist(X, Y - cl[1], Z - cl[2], 0.5 * s, 0.5 * s, 0.75 * s), 0.35);
    },
    'nose.nostrilFlare': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Flare of the alar rims (lobules 64 / 294), separate from the alar base width.
      const a = L(294);
      const m = plateau(ellDist(Math.abs(X) - a[0], Y - a[1], Z - a[2], 0.6 * s, 0.6 * s, 0.6 * s), 0.35);
      o[0] = 0.15 * s * Math.sign(X) * m;
    },
    // ================================ EYES (detail) ================================
    'lips.dimples': () => {
      // Texture-only control: dimples are drawn into the skin texture by the skin engine.
    },
    'eyes.crease': () => {
      // Texture-only control: the double-eyelid crease is drawn into the skin texture (skin engine),
      // because the lid fold is far below the resolution of the 468-vertex mesh.
    },
    'eyes.opening': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      // Vertical aperture scale: the upper lid lifts more than the lower lid drops (ptosis correction).
      const m = eyeMaskSmall(X, Y);
      const dy = Y - eyeC[1];
      o[1] = 0.12 * m * dy * (dy >= 0 ? 1.2 : 0.6);
    },
    'eyes.innerCorner': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      // Epicanthoplasty: the inner canthus moves toward the nose; nothing else does.
      const inner = L(LM.eyeInnerLeft);
      o[0] = -0.12 * s * plateau(ellDist(X - inner[0], Y - inner[1], 0, 0.42 * eyeW, 0.32 * eyeW, 1), 0.2);
    },
    'eyes.outerCorner': (X, Y, _Z, _nX, _nY, _nZ, o) => {
      // Lateral canthoplasty: the outer canthus moves outward and slightly down.
      const outer = L(LM.eyeOuterLeft);
      const m = plateau(ellDist(X - outer[0], Y - outer[1], 0, 0.42 * eyeW, 0.32 * eyeW, 1), 0.2);
      o[0] = 0.12 * s * m;
      o[1] = -0.03 * s * m;
    },
    'eyes.underEye': (X, Y, Z, nX, nY, nZ, o) => {
      // Tear-trough fill: a soft forward push along the surface just below the lower lid.
      const c: Vec3 = [eyeC[0] - 0.05 * eyeW, eyeC[1] - 0.62 * eyeW, eyeC[2]];
      const m = plateau(ellDist(X - c[0], Y - c[1], (Z - c[2]) * 0.5, 0.75 * eyeW, 0.32 * eyeW, 2), 0.3);
      const a = 0.12 * s * m;
      o[0] = a * nX; o[1] = a * nY; o[2] = a * nZ;
    },
    // ================================ FACE (volume & lift) ================================
    'face.forehead': (X, Y, Z, nX, nY, nZ, o) => {
      // Forehead augmentation: rounder brow-to-hairline profile, strongest mid-forehead, zero at the brows.
      const fh = L(151);
      const browTop = Math.max(...browPts.map((p) => p[1]));
      const vert = ramp(Y, browTop - 0.2 * s, fh[1] + 0.3 * s) * window1(Y, -INF, fh[1] + 1.2 * s, 0, 1.4 * s);
      const lat = window1(X, 0, 0.45 * W, 0, 0.35 * W);
      const a = 0.3 * s * vert * lat * window1(Z, fh[2] - 3.5 * s, INF, 1.5 * s, 0);
      o[0] = a * nX; o[1] = a * nY; o[2] = a * nZ;
    },
    'face.temples': (X, Y, Z, nX, nY, nZ, o) => {
      const c = mid(L(251), L(368));
      const m = plateau(ellDist(X - c[0], Y - c[1], Z - c[2], 2.1 * s, 2.4 * s, 2.6 * s), 0.35);
      const a = 0.25 * s * m;
      o[0] = a * nX; o[1] = a * nY; o[2] = a * nZ;
    },
    'face.midface': (X, Y, Z, nX, nY, nZ, o) => {
      // "Apple" of the cheek: below the lower lid, lateral to the nose, above the smile line.
      const c = mid(L(330), L(266));
      const m = plateau(ellDist(X - c[0], Y - c[1], Z - c[2], 1.5 * s, 1.3 * s, 1.8 * s), 0.35);
      const a = 0.25 * s * m;
      o[0] = a * nX; o[1] = a * nY; o[2] = a * nZ;
    },
    'face.nasolabial': (X, Y, Z, nX, nY, nZ, o) => {
      // Fill along the fold from the nostril to the mouth corner (positive = softer fold).
      const a0 = L(LM.alaLeft), b0 = corner;
      const ax = b0[0] - a0[0], ay = b0[1] - a0[1];
      const len2 = ax * ax + ay * ay || 1;
      const t = Math.min(1, Math.max(0, ((X - a0[0]) * ax + (Y - a0[1]) * ay) / len2));
      // Closest point on the ala->corner segment, shifted slightly lateral (the fold sits outside the line).
      const px = a0[0] + t * ax + 0.35 * s, py = a0[1] + t * ay;
      const along = window1(t, 0.1, 0.85, 0.1, 0.15);
      const m = wendland(Math.hypot(X - px, Y - py) / (0.75 * s)) * along * window1(Z, b0[2] - 1.0 * s, INF, 1.0 * s, 0);
      const a = 0.15 * s * m;
      o[0] = a * nX; o[1] = a * nY; o[2] = a * nZ;
    },
    'face.jowls': (X, Y, Z, _nX, _nY, _nZ, o) => {
      // Face-lift vector: the jowl area lifts up and slightly back/in along the jawline.
      const c = mid(L(365), L(379));
      const m = plateau(ellDist(X - c[0], Y - c[1], Z - c[2], 2.0 * s, 1.6 * s, 2.4 * s), 0.3);
      o[0] = -0.08 * s * m;
      o[1] = 0.25 * s * m;
      o[2] = -0.05 * s * m;
    },
  };

  const out = new Map<string, Float64Array>();
  const d: Vec3 = [0, 0, 0];
  for (const [id, rule] of Object.entries(rules)) {
    const field = new Float64Array(n * 3);
    for (let i = 0; i < n; i++) {
      const x = q[3 * i];
      const sign = x >= 0 ? 1 : -1;
      d[0] = 0; d[1] = 0; d[2] = 0;
      rule(Math.abs(x), q[3 * i + 1], q[3 * i + 2], sign * ctx.nrm[3 * i], ctx.nrm[3 * i + 1], ctx.nrm[3 * i + 2], d);
      field[3 * i] = sign * d[0];
      field[3 * i + 1] = d[1];
      field[3 * i + 2] = d[2];
    }
    // The rules are already symmetric on the symmetric mesh; this removes float noise and forces
    // midline vertices to have zero lateral motion.
    symmetriseField(field, n);
    out.set(id, field);
  }
  return out;
}
