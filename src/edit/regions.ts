/**
 * Assigns every mesh vertex to the facial feature it most belongs to (used for tap-to-select).
 * Evaluated on the symmetrised frame coordinates, so the assignment is exactly left/right symmetric.
 * Priority when regions overlap: lips > eyes > brows > nose > jaw > face.
 */
import { LM } from '../core/landmarks';
import { VERTEX_COUNT } from '../data/canonicalFace';
import type { FeatureId } from '../core/types';
import type { Vec3 } from './math';

export type ShapeFeature = Exclude<FeatureId, 'skin'>;

export function assignRegions(q: Float64Array, s: number, n = VERTEX_COUNT): ShapeFeature[] {
  const L = (i: number): Vec3 => [q[3 * i], q[3 * i + 1], q[3 * i + 2]];
  const avg = (ids: readonly number[]): Vec3 => {
    const c: Vec3 = [0, 0, 0];
    for (const i of ids) for (let k = 0; k < 3; k++) c[k] += q[3 * i + k];
    return [c[0] / ids.length, c[1] / ids.length, c[2] / ids.length];
  };

  const eyeC = avg(LM.eyeLeft);
  const eyeW = Math.max(L(LM.eyeOuterLeft)[0] - L(LM.eyeInnerLeft)[0], 1.2 * s);
  const browPts = LM.browLeft.map(L);
  const browC = avg(LM.browLeft);
  const browLowY = Math.min(...browPts.map((p) => p[1]));
  const browInX = Math.min(...browPts.map((p) => p[0]));
  const browOutX = Math.max(...browPts.map((p) => p[0]));

  const radix = L(LM.noseBridgeTop);
  const ala = L(LM.alaLeft);
  const subnasale = L(LM.subnasale);
  const lipTop = L(LM.upperLipTop);
  const lipBot = L(LM.lowerLipBottom);
  const corner = L(LM.mouthCornerLeft);
  const gonion = L(LM.jawAngleLeft);

  // Upper limit of the eye region: halfway between the upper lid and the lowest brow point.
  const eyeTopY = L(386)[1];
  const eyeUp = Math.max(0.3 * s, 0.55 * (browLowY - eyeTopY)) + (eyeTopY - eyeC[1]);

  const out: ShapeFeature[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const X = Math.abs(q[3 * i]), Y = q[3 * i + 1], Z = q[3 * i + 2];

    // Lips: between just above the vermilion border and just below the lower border, inside the corners.
    const lipX = corner[0] + 0.25 * s;
    if (X <= lipX && Y <= lipTop[1] + 0.15 * s && Y >= lipBot[1] - 0.15 * s && Z > corner[2] - 0.8 * s) {
      // Taper the top edge toward the corners (follows the bow of the lip).
      const t = X / lipX;
      const top = lipTop[1] + 0.15 * s - t * t * (lipTop[1] - corner[1]);
      const bot = lipBot[1] - 0.15 * s + t * t * (corner[1] - lipBot[1]);
      if (Y <= top + 0.12 * s && Y >= bot - 0.12 * s) { out[i] = 'lips'; continue; }
    }

    // Eyes incl. lids: ellipse around the eye centre, taller upward (upper lid / crease).
    const dx = (X - eyeC[0]) / (0.78 * eyeW);
    const dy = Y >= eyeC[1] ? (Y - eyeC[1]) / eyeUp : (eyeC[1] - Y) / (0.42 * eyeW);
    if (dx * dx + dy * dy <= 1) { out[i] = 'eyes'; continue; }

    // Brows: band around the brow landmarks.
    if (X >= browInX - 0.35 * s && X <= browOutX + 0.45 * s) {
      let dmin = Infinity;
      for (const p of browPts) dmin = Math.min(dmin, Math.hypot(X - p[0], Y - p[1]));
      if (dmin <= 0.55 * s && Y > browC[1] - 1.2 * s) { out[i] = 'brows'; continue; }
    }

    // Nose: from the radix down to the subnasale, width tapering from the bridge to the alae.
    if (Y <= radix[1] + 0.2 * s && Y >= subnasale[1] - 0.15 * s) {
      const t = Math.min(1, Math.max(0, (radix[1] - Y) / (radix[1] - ala[1])));
      const halfW = (0.75 * s) * (1 - t) + (ala[0] + 0.3 * s) * t;
      if (X <= halfW && Z > ala[2] - 0.6 * s) { out[i] = 'nose'; continue; }
    }

    // Jaw & chin: everything below the lower lip, and the lateral lower face below the mouth corner.
    if (Y < lipBot[1] - 0.25 * s || (X > 0.7 * gonion[0] && Y < corner[1] - 0.5 * s)) { out[i] = 'jaw'; continue; }

    out[i] = 'face';
  }
  return out;
}
