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

const WIDTH_EN = ' Width proportions (nose width, mouth width, face width) are also pulled toward an average face by the face tracker (in our tests on synthetic pictures it kept only about a third to a half of the real differences between people), so small differences from the reference range are not meaningful.';
const WIDTH_TH = ' สัดส่วนความกว้าง (ความกว้างจมูก ปาก และใบหน้า) ก็ถูกตัวติดตามใบหน้าดึงเข้าหาใบหน้าเฉลี่ยเช่นกัน (ในการทดสอบกับภาพจำลอง เก็บความต่างจริงระหว่างบุคคลไว้เพียงประมาณหนึ่งในสามถึงครึ่งหนึ่ง) ความต่างเล็กน้อยจากช่วงอ้างอิงจึงไม่มีความหมาย';

export function depthEvidenceText(e: DepthEvidence, th: boolean): string | null {
  const base = baseText(e, th);
  return base === null ? null : base + (th ? WIDTH_TH : WIDTH_EN);
}

function baseText(e: DepthEvidence, th: boolean): string | null {
  switch (e) {
    case 'prior':
      return th
        ? 'โปรไฟล์ด้านข้าง (มุมจมูก–ปาก มุมหน้าผาก–จมูก Goode E-line) ประมาณจากใบหน้าเฉลี่ยเป็นหลัก เพราะรูปนี้ไม่มีมุมหันข้างพอ ในการทดสอบ ตัวติดตามใบหน้ารายงานความลึกของจมูกเกือบเท่ากันทุกคน ดังนั้นจากภาพด้านหน้าจึงไม่ได้วัดความยื่นของจมูก โมเดลเริ่มจากโปรไฟล์ทั่วไปของคนไทย (จมูกและริมฝีปากล่างตามงานวิจัยคนไทย 200 คน) แทนใบหน้าสามัญ สัดส่วนความสูงเชื่อถือได้มากกว่า สแกนหันซ้าย–ขวาให้ครบเพื่อให้ค่าด้านข้างแม่นขึ้น'
        : 'Side-profile values (nose–lip angle, forehead–nose angle, Goode, E-line) are mostly the average face here, because this capture has too little head turn. In our tests the face tracker reports almost the same nose depth for everyone, so from a front view the nose projection is not measured: the model starts from a typical Thai profile (nose and lower lip set from a Thai study of 200 adults) instead of the generic face. Height proportions are more reliable. Scan with the full left and right turn for better profile values.';
    case 'partial':
      return th
        ? 'ค่าด้านข้างวัดจากมุมที่หันไปบ้าง แต่ยังไม่ได้ตรวจกับเส้นขอบด้านข้าง ถือเป็นค่าประมาณ ในการทดสอบ ตัวติดตามแทบไม่ให้ความลึกของจมูกรายบุคคลแม้จะหันหน้า ค่าจึงอิงใบหน้าเฉลี่ย และปลายจมูกอาจคลาดเคลื่อน 2 มม. ขึ้นไป'
        : 'Profile values come from a partly turned scan and were not checked against the side outline. Treat them as estimates: in our tests the tracker gave almost no individual nose depth even with turned views, so they lean on the average face and the nose tip can be off by 2 mm or more.';
    case 'good':
      return th
        ? 'ค่าด้านข้างวัดจากการหันหน้าครบและตรวจกับเส้นขอบด้านข้างแล้ว เส้นขอบด้านข้างเป็นการตรวจเดียวที่ไม่พึ่งตัวติดตามใบหน้า และตัวติดตามเพียงอย่างเดียวแทบไม่ให้ความลึกของจมูกรายบุคคลในการทดสอบ ยังเป็นค่าประมาณจากภาพถ่าย ไม่ใช่การวัดจริงทางคลินิก'
        : 'Profile values come from a full head turn and were checked against the side outline. The side outline is the only check that does not rely on the face tracker, and the tracker alone gave almost no individual nose depth in our tests. They are still estimates from photos, not a clinical measurement.';
    default:
      return null;
  }
}
