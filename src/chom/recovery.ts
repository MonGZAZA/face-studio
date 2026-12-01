/**
 * Recovery preview: how the edited areas typically look during healing.
 *
 * Swelling curves (fraction of peak swelling remaining) are interpolated from published patient
 * guidance: rhinoplasty swelling peaks around days 2-7, about half is gone at 6 weeks, ~90% by
 * 6 months, and the tip settles by ~12 months (ASPS; University of Utah Health). Suture double
 * eyelid swells 1-3 days, incisional 7-14 days, settling over ~3 months. Bone contouring (jaw, chin)
 * takes 2-4 weeks for the main swelling. Fillers settle within about a week.
 * This is a visual aid only; real recovery varies by person, technique and aftercare.
 */
import type { EditParams, FeatureId } from '../core/types';

export interface RecoveryStage { day: number; en: string; th: string }

export const RECOVERY_STAGES: RecoveryStage[] = [
  { day: 2, en: 'Day 2', th: 'วันที่ 2' },
  { day: 7, en: 'Week 1', th: 'สัปดาห์ที่ 1' },
  { day: 14, en: 'Week 2', th: 'สัปดาห์ที่ 2' },
  { day: 30, en: 'Month 1', th: 'เดือนที่ 1' },
  { day: 90, en: 'Month 3', th: 'เดือนที่ 3' },
  { day: 180, en: 'Month 6', th: 'เดือนที่ 6' },
  { day: 365, en: 'Final', th: 'ผลลัพธ์สุดท้าย' },
];

type ShapeFeature = Exclude<FeatureId, 'skin'>;

/** (day, fraction of peak swelling) knots per feature; log-day interpolation between knots. */
const CURVES: Record<ShapeFeature, [number, number][]> = {
  nose: [[0, 0.6], [3, 1], [14, 0.75], [42, 0.5], [90, 0.25], [180, 0.1], [365, 0]],
  eyes: [[0, 0.7], [2, 1], [7, 0.55], [14, 0.3], [30, 0.15], [90, 0.04], [180, 0]],
  brows: [[0, 0.7], [2, 1], [7, 0.5], [14, 0.25], [30, 0.1], [90, 0]],
  jaw: [[0, 0.7], [3, 1], [14, 0.65], [30, 0.4], [90, 0.15], [180, 0.05], [365, 0]],
  face: [[0, 0.7], [3, 1], [14, 0.35], [30, 0.15], [90, 0.03], [180, 0]],
  lips: [[0, 0.8], [1, 1], [3, 0.5], [7, 0.12], [14, 0.03], [30, 0]],
};

/** Peak swelling (cm, outward along the surface) at full edit strength. */
const PEAK_CM: Record<ShapeFeature, number> = { nose: 0.18, eyes: 0.1, brows: 0.08, jaw: 0.22, face: 0.14, lips: 0.14 };

export function swellingFraction(feature: ShapeFeature, day: number): number {
  const k = CURVES[feature];
  if (day <= k[0][0]) return k[0][1];
  for (let i = 1; i < k.length; i++) {
    if (day <= k[i][0]) {
      const [d0, f0] = k[i - 1], [d1, f1] = k[i];
      const t = (Math.log1p(day) - Math.log1p(d0)) / (Math.log1p(d1) - Math.log1p(d0));
      return f0 + (f1 - f0) * t;
    }
  }
  return k[k.length - 1][1];
}

/** What to expect at a stage, for the features that were edited (most notable first). */
export function stageNote(day: number, features: ShapeFeature[], th: boolean): string {
  if (features.length === 0) return th ? 'ปรับใบหน้าก่อน แล้วดูการฟื้นตัวตามระยะเวลา' : 'Make an edit first, then preview how it heals over time.';
  if (day >= 365) return th ? 'ผลลัพธ์สุดท้ายหลังยุบบวมเต็มที่' : 'Final result once all swelling has settled.';
  const notes: string[] = [];
  const has = (f: ShapeFeature) => features.includes(f);
  if (has('nose')) notes.push(day <= 7 ? (th ? 'จมูกบวมมากที่สุด อาจมีเฝือกและช้ำรอบตา' : 'Nose at peak swelling; splint and bruising around the eyes are common')
    : day <= 30 ? (th ? 'บวมยุบไปมาก ปลายจมูกยังบวมอยู่' : 'Most swelling down; the tip still looks puffy')
    : (th ? 'สันจมูกใกล้ผลจริง ปลายจมูกค่อย ๆ เข้าที่' : 'Bridge near final; the tip keeps refining'));
  if (has('eyes')) notes.push(day <= 7 ? (th ? 'ตาบวม ชั้นตาดูสูงกว่าจริง' : 'Lids swollen; the crease looks higher than it will be')
    : day <= 30 ? (th ? 'ชั้นตาเริ่มเป็นธรรมชาติ' : 'Crease softening toward its natural height')
    : (th ? 'ชั้นตาเข้าที่' : 'Crease settled'));
  if (has('jaw')) notes.push(day <= 30 ? (th ? 'กรามและคางยังบวม ต้องใช้เวลาหลายสัปดาห์' : 'Jaw and chin still swollen; bone work takes weeks')
    : (th ? 'กรอบหน้าใกล้ผลจริง' : 'Jawline approaching final shape'));
  if (has('lips') && day <= 7) notes.push(th ? 'ปากบวมช่วงแรก ยุบภายในประมาณ 1 สัปดาห์' : 'Lips swollen at first, settling within about a week');
  if (has('face') && day <= 14) notes.push(th ? 'บริเวณที่เติมอาจบวมและนูนเล็กน้อย' : 'Treated areas slightly swollen and fuller');
  return notes.join(' · ') || (th ? 'ใกล้ผลลัพธ์สุดท้าย' : 'Close to the final result');
}

/** Features with a meaningful edit, and how strong it is (0..1). */
export function editedFeatures(params: EditParams, featureOf: (id: string) => FeatureId | undefined): Map<ShapeFeature, number> {
  const out = new Map<ShapeFeature, number>();
  for (const [id, v] of Object.entries(params)) {
    const f = featureOf(id);
    if (!f || f === 'skin' || Math.abs(v) < 0.05) continue;
    out.set(f as ShapeFeature, Math.max(out.get(f as ShapeFeature) ?? 0, Math.min(1, Math.abs(v) * 1.5)));
  }
  return out;
}

/**
 * Positions with stage swelling added: each edited feature region swells outward along the surface
 * normal, with weights smoothed over the mesh so there are no creases at region borders.
 */
let nbrCache: { tris: ArrayLike<number>; n: number; nbr: number[][] } | null = null;
/** Vertex adjacency, built once per triangle list (it depends on the topology only, not on the slider values). */
function neighboursOf(triangles: ArrayLike<number>, n: number): number[][] {
  if (nbrCache && nbrCache.tris === triangles && nbrCache.n === n) return nbrCache.nbr;
  const nbr: number[][] = Array.from({ length: n }, () => []);
  for (let t = 0; t < triangles.length; t += 3) {
    const a = triangles[t], b = triangles[t + 1], c = triangles[t + 2];
    nbr[a].push(b, c); nbr[b].push(a, c); nbr[c].push(a, b);
  }
  nbrCache = { tris: triangles, n, nbr };
  return nbr;
}

export function applySwelling(
  positions: Float32Array,
  triangles: ArrayLike<number>,
  regionOf: (vertex: number) => FeatureId,
  edited: Map<ShapeFeature, number>,
  day: number,
): Float32Array {
  const out = new Float32Array(positions);
  if (edited.size === 0 || day >= 365) return out;
  const n = positions.length / 3;
  // Per-vertex swelling amount (cm), then smoothed by neighbour averaging.
  let amt = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const f = regionOf(i) as ShapeFeature;
    const s = edited.get(f);
    if (s) amt[i] = PEAK_CM[f] * s * swellingFraction(f, day);
  }
  const nbr = neighboursOf(triangles, n);
  for (let it = 0; it < 4; it++) {
    const next = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let s = amt[i] * 2, w = 2;
      for (const j of nbr[i]) { s += amt[j]; w++; }
      next[i] = s / w;
    }
    amt = next;
  }
  // Area-weighted vertex normals.
  const nr = new Float32Array(n * 3);
  for (let t = 0; t < triangles.length; t += 3) {
    const a = triangles[t] * 3, b = triangles[t + 1] * 3, c = triangles[t + 2] * 3;
    const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const k of [a, b, c]) { nr[k] += nx; nr[k + 1] += ny; nr[k + 2] += nz; }
  }
  for (let i = 0; i < n; i++) {
    const k = i * 3, l = Math.hypot(nr[k], nr[k + 1], nr[k + 2]) || 1;
    out[k] += (amt[i] * nr[k]) / l; out[k + 1] += (amt[i] * nr[k + 1]) / l; out[k + 2] += (amt[i] * nr[k + 2]) / l;
  }
  return out;
}
