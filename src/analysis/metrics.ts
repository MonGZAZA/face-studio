/**
 * Facial proportion analysis, as used in aesthetic consultations.
 *
 * Frontal ratios follow the neoclassical canons and Asian-specific guidance:
 *  - nose (alar) width ≈ intercanthal distance (Park, Semin Plast Surg 2015, for Asian noses)
 *  - mouth width ≈ 1.5 × nose width (neoclassical canon)
 *  - eye (palpebral fissure) width ≈ intercanthal distance (facial fifths); Asian faces typically
 *    show a shorter fissure relative to the intercanthal distance (Le et al., Aesthet Plast Surg 2002)
 *  - middle third ≈ lower third (facial thirds; glabella–subnasale vs subnasale–menton)
 *  - lower third split ~1:2 (subnasale–stomion : stomion–menton)
 * Profile values are approximate (468-point mesh): nasolabial angle (Thai survey ideals roughly
 * 88–98° for women and 97–108° for men), nasofrontal angle, and lower-lip distance to Ricketts' E-line.
 *
 * Reference ranges vary by ethnicity and sex; reviews warn against treating canons as targets.
 * The app therefore shows them as "typical range" guidance, next to the person's own before/after.
 * Coordinates: canonical frame, cm (+X subject's left, +Y up, +Z toward the viewer).
 */
import { LM } from '../core/landmarks';
import { CANONICAL_POSITIONS } from '../data/canonicalFace';

export interface Metric {
  id: string;
  en: string;
  th: string;
  value: number;
  unit: '' | '°' | 'mm';
  /** Typical reference range [lo, hi]. */
  range: [number, number];
  /** Shown as approximate (profile measurements from the mesh). */
  approx?: boolean;
  noteEn: string;
  noteTh: string;
}

type P = ArrayLike<number>;
const v = (p: P, i: number): [number, number, number] => [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]];
const dist = (p: P, a: number, b: number) => { const A = v(p, a), B = v(p, b); return Math.hypot(A[0] - B[0], A[1] - B[1], A[2] - B[2]); };
/** Angle at vertex b (degrees) in the sagittal (Y,Z) plane. */
function sagittalAngle(p: P, a: number, b: number, c: number): number {
  const A = v(p, a), B = v(p, b), C = v(p, c);
  const u = [A[1] - B[1], A[2] - B[2]], w = [C[1] - B[1], C[2] - B[2]];
  const cos = (u[0] * w[0] + u[1] * w[1]) / (Math.hypot(u[0], u[1]) * Math.hypot(w[0], w[1]) || 1);
  return (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;
}

/**
 * Profile angles measured on mesh landmarks are biased (the columella and lip points are coarse). The
 * canonical mesh is an average face, so approximate metrics are calibrated: the average face maps
 * to the middle of the reference range, and the person's value keeps its difference from it.
 */
let calibration: Record<string, number> | null = null;
export function setMetricsCalibration(average: P): void {
  calibration = {};
  for (const m of rawMetrics(average)) if (m.approx) calibration[m.id] = (m.range[0] + m.range[1]) / 2 - m.value;
}

export function computeMetrics(p: P): Metric[] {
  const ms = rawMetrics(p);
  if (!calibration) setMetricsCalibration(CANONICAL_POSITIONS);
  return ms.map((m) => (m.approx && calibration![m.id] != null ? { ...m, value: m.value + calibration![m.id] } : m));
}

/** Goode ratio (sagittal plane): alar crease -> pronasale projection over nasion -> pronasale length. */
function goode(p: P): number {
  const prn = v(p, LM.noseTipLower), nas = v(p, LM.noseBridgeTop);
  const ac = [LM.alaLeft, LM.alaRight].map((i) => v(p, i));
  const acY = (ac[0][1] + ac[1][1]) / 2, acZ = (ac[0][2] + ac[1][2]) / 2;
  const len = Math.hypot(prn[1] - nas[1], prn[2] - nas[2]) || 1;
  return Math.hypot(prn[1] - acY, prn[2] - acZ) / len;
}

function rawMetrics(p: P): Metric[] {
  const icd = dist(p, LM.eyeInnerLeft, LM.eyeInnerRight);
  const alar = dist(p, LM.alaLeft, LM.alaRight);
  const mouth = dist(p, LM.mouthCornerLeft, LM.mouthCornerRight);
  const eyeW = (dist(p, LM.eyeInnerLeft, LM.eyeOuterLeft) + dist(p, LM.eyeInnerRight, LM.eyeOuterRight)) / 2;
  const y = (i: number) => p[i * 3 + 1];
  const middle = y(LM.glabella) - y(LM.subnasale);
  const lower = y(LM.subnasale) - y(LM.chin);
  const stomion = (y(LM.upperLipInner) + y(LM.lowerLipInner)) / 2;
  const upperLower = (y(LM.subnasale) - stomion) / (stomion - y(LM.chin));

  // Ricketts' E-line: pronasale (4) to soft-tissue pogonion (most anterior chin point, ~199/175).
  const prn = v(p, LM.noseTipLower);
  const pog = [175, 199, 152].map((i) => v(p, i)).reduce((a, b) => (b[2] > a[2] ? b : a));
  const lowerLip = [17, 14, 16, 15].map((i) => v(p, i)).reduce((a, b) => (b[2] > a[2] ? b : a));
  // Signed perpendicular distance (mm) of the lower lip from the line in the sagittal plane; + = in front.
  const ey = pog[1] - prn[1], ez = pog[2] - prn[2];
  const t = ey !== 0 ? (lowerLip[1] - prn[1]) / ey : 0;
  const zLine = prn[2] + t * ez;
  const eline = (lowerLip[2] - zLine) * (Math.abs(ey) / (Math.hypot(ey, ez) || 1)) * 10;

  return [
    { id: 'nose-icd', en: 'Nose width ÷ inner-eye distance', th: 'ความกว้างจมูก ÷ ระยะหัวตา', value: alar / icd, unit: '', range: [0.9, 1.15],
      noteEn: 'Asian guideline: nostril width about equal to the distance between the inner eye corners.', noteTh: 'แนวทางสำหรับคนเอเชีย: ความกว้างปีกจมูกใกล้เคียงระยะระหว่างหัวตา' },
    { id: 'mouth-nose', en: 'Mouth width ÷ nose width', th: 'ความกว้างปาก ÷ ความกว้างจมูก', value: mouth / alar, unit: '', range: [1.35, 1.65],
      noteEn: 'Classic canon: the mouth is about 1.5 times as wide as the nose. These reference ranges come mostly from non-Asian studies, so many East Asian faces fall outside them without anything being wrong.', noteTh: 'สัดส่วนคลาสสิก: ปากกว้างประมาณ 1.5 เท่าของจมูก ช่วงอ้างอิงนี้มาจากงานวิจัยที่ไม่ใช่คนเอเชียเป็นหลัก ใบหน้าคนเอเชียตะวันออกจำนวนมากจึงอยู่นอกช่วงนี้ได้โดยไม่ได้ผิดปกติ' },
    { id: 'eye-icd', en: 'Eye width ÷ inner-eye distance', th: 'ความกว้างตา ÷ ระยะหัวตา', value: eyeW / icd, unit: '', range: [0.8, 1.1],
      noteEn: 'Facial fifths: each eye about as wide as the gap between the eyes (often a little shorter in Asian faces). These reference ranges come mostly from non-Asian studies, so many East Asian faces fall outside them without anything being wrong.', noteTh: 'สัดส่วน 5 ส่วน: ความกว้างตาแต่ละข้างใกล้เคียงระยะห่างระหว่างตา (คนเอเชียมักสั้นกว่าเล็กน้อย) ช่วงอ้างอิงนี้มาจากงานวิจัยที่ไม่ใช่คนเอเชียเป็นหลัก ใบหน้าคนเอเชียตะวันออกจำนวนมากจึงอยู่นอกช่วงนี้ได้โดยไม่ได้ผิดปกติ' },
    { id: 'thirds', en: 'Middle third ÷ lower third', th: 'ใบหน้าส่วนกลาง ÷ ส่วนล่าง', value: middle / lower, unit: '', range: [0.9, 1.1],
      noteEn: 'Facial thirds: brow-to-nose base about equal to nose base-to-chin.', noteTh: 'สัดส่วน 3 ส่วน: ระยะคิ้วถึงฐานจมูกใกล้เคียงฐานจมูกถึงคาง' },
    { id: 'lower-split', en: 'Upper lip ÷ lips-to-chin', th: 'ริมฝีปากบน ÷ ปากถึงคาง', value: upperLower, unit: '', range: [0.42, 0.58],
      noteEn: 'Lower third: nose base to lips is about half of lips to chin (1 : 2).', noteTh: 'ใบหน้าส่วนล่าง: ฐานจมูกถึงปากประมาณครึ่งหนึ่งของปากถึงคาง (1 : 2)' },
    { id: 'nasolabial', en: 'Nose–lip angle', th: 'มุมจมูก–ริมฝีปาก', value: sagittalAngle(p, 19, LM.subnasale, LM.upperLipTop), unit: '°', range: [88, 108], approx: true,
      noteEn: 'Thai survey ideals: about 88–98° for women and 97–108° for men.', noteTh: 'ผลสำรวจคนไทย: ผู้หญิงประมาณ 88–98° ผู้ชายประมาณ 97–108°' },
    { id: 'nasofrontal', en: 'Forehead–nose angle', th: 'มุมหน้าผาก–จมูก', value: sagittalAngle(p, LM.glabella, LM.noseBridgeTop, LM.noseTipLower), unit: '°', range: [115, 140], approx: true,
      noteEn: 'Angle at the start of the bridge. Lower values = deeper, more defined bridge start.', noteTh: 'มุมที่จุดเริ่มสันจมูก ค่ายิ่งน้อยสันจมูกยิ่งชัด' },
    { id: 'goode', en: 'Nose tip projection ÷ length (Goode)', th: 'การยื่นของปลายจมูก ÷ ความยาวจมูก (Goode)', value: goode(p), unit: '', range: [0.55, 0.6], approx: true,
      noteEn: 'Goode ratio: tip projection from the alar crease is about 55–60% of the nose length (nasion to tip). These reference ranges come mostly from non-Asian studies, so many East Asian faces fall outside them without anything being wrong.', noteTh: 'อัตราส่วน Goode: ปลายจมูกยื่นจากร่องปีกจมูกประมาณ 55–60% ของความยาวจมูก (จากจุดเริ่มสันจมูกถึงปลาย) ช่วงอ้างอิงนี้มาจากงานวิจัยที่ไม่ใช่คนเอเชียเป็นหลัก ใบหน้าคนเอเชียตะวันออกจำนวนมากจึงอยู่นอกช่วงนี้ได้โดยไม่ได้ผิดปกติ' },
    { id: 'eline', en: 'Lower lip to E-line', th: 'ริมฝีปากล่างถึงเส้น E-line', value: eline, unit: 'mm', range: [-0.5, 3.5], approx: true,
      noteEn: "Ricketts' line from nose tip to chin. Thai adults sit about 1.7 ± 2 mm ahead of it (Dechkunakorn et al. 1994, in a Thai cephalometric table; 0.5 ± 2.3 mm in pleasing profiles, Khon Kaen 2020), further forward than the Caucasian norm of on or a little behind the line. These reference ranges come mostly from non-Asian studies, so many East Asian faces fall outside them without anything being wrong.", noteTh: 'เส้นจากปลายจมูกถึงคาง คนไทยผู้ใหญ่มีริมฝีปากล่างอยู่หน้าเส้นประมาณ 1.7 ± 2 มม. (Dechkunakorn และคณะ 1994; 0.5 ± 2.3 มม. ในรูปหน้าที่สวยงาม ขอนแก่น 2020) ยื่นกว่าค่าปกติของคนผิวขาวที่อยู่บนเส้นหรือหลังเส้นเล็กน้อย ช่วงอ้างอิงนี้มาจากงานวิจัยที่ไม่ใช่คนเอเชียเป็นหลัก ใบหน้าคนเอเชียตะวันออกจำนวนมากจึงอยู่นอกช่วงนี้ได้โดยไม่ได้ผิดปกติ' },
  ];
}

export type MetricStatus = 'in' | 'low' | 'high';
export function metricStatus(m: Metric): MetricStatus {
  return m.value < m.range[0] ? 'low' : m.value > m.range[1] ? 'high' : 'in';
}

/**
 * Landmark geometry for drawing the measurements on the 3D face (clinic-style overlays). Values come
 * from computeMetrics (calibrated) for angles / E-line, and straight distances (mm) for widths.
 */
export interface MeasureOverlay {
  angles: { id: string; label: string; vertex: number[]; a: number[]; b: number[]; value: number; status: MetricStatus }[];
  eline: { from: number[]; to: number[]; lip: number[]; foot: number[]; value: number; status: MetricStatus };
  goode: { nasion: number[]; tip: number[]; crease: number[]; value: number; status: MetricStatus };
  widths: { id: string; label: string; a: number[]; b: number[]; mm: number }[];
  thirds: { y: number[]; x0: number; x1: number; z: number };
}

export function measureOverlay(p: P, th = false): MeasureOverlay {
  const ms = computeMetrics(p);
  const get = (id: string) => ms.find((m) => m.id === id)!;
  const nl = get('nasolabial'), nf = get('nasofrontal'), el = get('eline'), gd = get('goode');
  const prn = v(p, LM.noseTipLower);
  const pog = [175, 199, 152].map((i) => v(p, i)).reduce((a, b) => (b[2] > a[2] ? b : a));
  const lip = [17, 14, 16, 15].map((i) => v(p, i)).reduce((a, b) => (b[2] > a[2] ? b : a));
  // Foot of the perpendicular from the lip onto the E-line (sagittal plane).
  const dy = pog[1] - prn[1], dz = pog[2] - prn[2], L2 = dy * dy + dz * dz || 1;
  const tt = ((lip[1] - prn[1]) * dy + (lip[2] - prn[2]) * dz) / L2;
  const foot = [lip[0], prn[1] + tt * dy, prn[2] + tt * dz];
  const w = (id: string, en: string, thL: string, a: number, b: number) => ({ id, label: th ? thL : en, a: v(p, a), b: v(p, b), mm: dist(p, a, b) * 10 });
  const xs = [LM.cheekLeft, LM.cheekRight].map((i) => p[i * 3]);
  return {
    angles: [
      { id: 'nasolabial', label: th ? 'มุมจมูก–ปาก' : 'Nasolabial', vertex: v(p, LM.subnasale), a: v(p, 19), b: v(p, LM.upperLipTop), value: nl.value, status: metricStatus(nl) },
      { id: 'nasofrontal', label: th ? 'มุมหน้าผาก–จมูก' : 'Nasofrontal', vertex: v(p, LM.noseBridgeTop), a: v(p, LM.glabella), b: v(p, LM.noseTipLower), value: nf.value, status: metricStatus(nf) },
    ],
    eline: { from: prn, to: pog, lip, foot, value: el.value, status: metricStatus(el) },
    goode: { nasion: v(p, LM.noseBridgeTop), tip: prn, crease: v(p, LM.alaLeft), value: gd.value, status: metricStatus(gd) },
    widths: [
      w('icd', 'Inner eyes', 'หัวตา', LM.eyeInnerRight, LM.eyeInnerLeft),
      w('alar', 'Nose width', 'จมูก', LM.alaRight, LM.alaLeft),
      w('mouth', 'Mouth width', 'ปาก', LM.mouthCornerRight, LM.mouthCornerLeft),
    ],
    thirds: { y: [p[LM.glabella * 3 + 1], p[LM.subnasale * 3 + 1], p[LM.chin * 3 + 1]], x0: Math.min(...xs) - 1, x1: Math.max(...xs) + 1, z: p[LM.noseTipLower * 3 + 2] - 1.5 },
  };
}
