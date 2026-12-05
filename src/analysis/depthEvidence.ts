/**
 * How much real evidence the model has for the front-to-back (profile) shape, so the analysis tab can say
 * honestly which numbers are measured and which are mostly the average face.
 *
 * Width, height and spacing ratios come from the photo plane and are good from one front photo. Depth
 * (nose projection, nose-lip angle, forehead-nose angle, Goode, E-line) comes from the landmark detector's
 * regressed depth, which is pulled toward an average face; only turned views (parallax) and the side outline
 * give it real evidence. Measured on synthetic scans: a full arc recovers about 75-100% of the nose
 * projection that differs from average, a front-only scan recovers none (docs/RESEARCH_NOTES.md note 108).
 */
import type { FaceModel } from '../core/types';

export type DepthEvidence = 'prior' | 'partial' | 'good' | 'sample';

export function depthEvidence(model: Pick<FaceModel, 'source' | 'stats'>): DepthEvidence {
  if (model.source === 'sample') return 'sample';
  const { viewsUsed, yawRangeDeg, profileFit } = model.stats;
  const span = Math.abs(yawRangeDeg[1] - yawRangeDeg[0]);
  if (model.source === 'photo' || viewsUsed < 3 || span < 20) return 'prior';
  if (span >= 50 && viewsUsed >= 5) return profileFit && profileFit.views > 0 ? 'good' : 'partial';
  return 'partial';
}

export function depthEvidenceText(e: DepthEvidence, th: boolean): string | null {
  switch (e) {
    case 'prior':
      return th
        ? 'โปรไฟล์ด้านข้าง (มุมจมูก–ปาก มุมหน้าผาก–จมูก Goode E-line) ประมาณจากใบหน้าเฉลี่ยเป็นหลัก เพราะรูปนี้ไม่มีมุมหันข้างพอ สัดส่วนความกว้างและความสูงเชื่อถือได้มากกว่า สแกนหันซ้าย–ขวาให้ครบเพื่อให้ค่าด้านข้างแม่นขึ้น'
        : 'Side-profile values (nose–lip angle, forehead–nose angle, Goode, E-line) are mostly the average face here, because this capture has too little head turn. Width and height proportions are more reliable. Scan with the full left and right turn for better profile values.';
    case 'partial':
      return th
        ? 'ค่าด้านข้างวัดจากมุมที่หันไปบ้าง แต่ยังไม่ได้ตรวจกับเส้นขอบด้านข้าง ถือเป็นค่าประมาณ อาจคลาดเคลื่อนได้ราว 1–2 มม. ที่ปลายจมูก'
        : 'Profile values come from a partly turned scan and were not checked against the side outline. Treat them as estimates: the nose tip can be off by about 1–2 mm.';
    case 'good':
      return th
        ? 'ค่าด้านข้างวัดจากการหันหน้าครบและตรวจกับเส้นขอบด้านข้างแล้ว ยังเป็นค่าประมาณจากภาพถ่าย ไม่ใช่การวัดจริงทางคลินิก'
        : 'Profile values come from a full head turn and were checked against the side outline. They are still estimates from photos, not a clinical measurement.';
    default:
      return null;
  }
}
