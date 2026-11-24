/**
 * Procedure planner: common procedures and their main techniques, each with a typical visible
 * change (slider values) and patient-facing facts (downtime, durability, trade-offs).
 *
 * Sources (summarised, not copied): Asian rhinoplasty reviews in Semin Plast Surg 2015 (boat/I- vs
 * L-shaped silicone, tip pressure/extrusion risk of L-shaped struts, rib vs ear cartilage);
 * East-Asian blepharoplasty overviews (suture vs incisional, recovery 1-3 vs 7-14 days);
 * chin augmentation comparisons (filler lasts ~1-2 years, implant permanent/removable, sliding
 * genioplasty is the only route for a long or off-centre chin). Values are typical visualisations,
 * not surgical plans; ranges stay inside the editor's natural limits.
 */
import type { EditParams } from '../core/types';

export interface Technique {
  id: string;
  en: string;
  th: string;
  params: EditParams;
  downtimeEn: string;
  downtimeTh: string;
  lastsEn: string;
  lastsTh: string;
  noteEn: string;
  noteTh: string;
  /** Matching id in PROCEDURES (src/chom/procedures.ts). */
  procedureId: string;
}

export interface PlannedProcedure {
  id: string;
  en: string;
  th: string;
  techniques: Technique[];
}

export const PLANNER: PlannedProcedure[] = [
  {
    id: 'rhinoplasty', en: 'Rhinoplasty', th: 'เสริมจมูก',
    techniques: [
      { id: 'rhino-i', en: 'I-shaped silicone', th: 'ซิลิโคนทรง I', procedureId: 'rhino-open',
        params: { 'nose.bridge': 0.5, 'nose.radix': 0.35, 'nose.tipProjection': 0.1 },
        downtimeEn: '5-7 days', downtimeTh: '5-7 วัน', lastsEn: 'Long-term implant', lastsTh: 'ซิลิโคนอยู่ได้ระยะยาว',
        noteEn: 'Raises the bridge only; often combined with tip work so the tip keeps up.', noteTh: 'เสริมเฉพาะสันจมูก มักทำปลายจมูกร่วมด้วยเพื่อให้สมดุล' },
      { id: 'rhino-l', en: 'L-shaped silicone', th: 'ซิลิโคนทรง L', procedureId: 'rhino-open',
        params: { 'nose.bridge': 0.5, 'nose.radix': 0.3, 'nose.tipProjection': 0.4, 'nose.tipRotation': 0.15 },
        downtimeEn: '5-7 days', downtimeTh: '5-7 วัน', lastsEn: 'Long-term implant', lastsTh: 'ซิลิโคนอยู่ได้ระยะยาว',
        noteEn: 'Bridge and tip in one piece; higher risk of tip thinning or extrusion over time.', noteTh: 'เสริมสันและปลายในชิ้นเดียว มีความเสี่ยงปลายจมูกบางหรือทะลุมากกว่าในระยะยาว' },
      { id: 'rhino-open', en: 'Open rhinoplasty with cartilage', th: 'Open Recon กระดูกอ่อน', procedureId: 'rhino-open',
        params: { 'nose.bridge': 0.45, 'nose.tipProjection': 0.45, 'nose.tipSize': -0.35, 'nose.tipRotation': 0.2, 'nose.width': -0.2 },
        downtimeEn: '7-14 days', downtimeTh: '7-14 วัน', lastsEn: 'Permanent (own tissue)', lastsTh: 'ถาวร (เนื้อเยื่อตัวเอง)',
        noteEn: 'Ear or rib cartilage shapes the tip; most control and lowest infection risk, longer surgery.', noteTh: 'ใช้กระดูกอ่อนหูหรือซี่โครงปรับปลายจมูก ควบคุมรูปทรงได้ดีที่สุด เสี่ยงติดเชื้อต่ำ ผ่าตัดนานกว่า' },
      { id: 'rhino-tip', en: 'Tip plasty only', th: 'ทำปลายจมูกอย่างเดียว', procedureId: 'rhino-open',
        params: { 'nose.tipProjection': 0.35, 'nose.tipSize': -0.4, 'nose.tipRotation': 0.2 },
        downtimeEn: '5-7 days', downtimeTh: '5-7 วัน', lastsEn: 'Permanent', lastsTh: 'ถาวร',
        noteEn: 'Refines and lifts the tip with cartilage; the bridge stays as it is.', noteTh: 'เกลาและยกปลายจมูกด้วยกระดูกอ่อน สันจมูกคงเดิม' },
      { id: 'rhino-alar', en: 'Alar base reduction', th: 'ตัดปีกจมูก', procedureId: 'alar-reduction',
        params: { 'nose.width': -0.55 },
        downtimeEn: '5-7 days', downtimeTh: '5-7 วัน', lastsEn: 'Permanent', lastsTh: 'ถาวร',
        noteEn: 'Narrows wide nostrils; scars sit in the natural crease.', noteTh: 'ลดความกว้างปีกจมูก แผลซ่อนในร่องธรรมชาติ' },
      { id: 'rhino-hump', en: 'Hump reduction', th: 'ลดโหนกสันจมูก', procedureId: 'hump-reduction',
        params: { 'nose.hump': -0.7, 'nose.bridgeWidth': -0.3 },
        downtimeEn: '7-14 days', downtimeTh: '7-14 วัน', lastsEn: 'Permanent', lastsTh: 'ถาวร',
        noteEn: 'Smooths a bump on the bridge, often with bone narrowing.', noteTh: 'เกลาโหนกบนสันจมูก มักทำร่วมกับการตัดกระดูกให้สันแคบลง' },
    ],
  },
  {
    id: 'eyelid', en: 'Double eyelid', th: 'ตาสองชั้น',
    techniques: [
      { id: 'eye-suture', en: 'Non-incisional (suture)', th: 'แบบไม่กรีด (เย็บ)', procedureId: 'eye-subbrow',
        params: { 'eyes.crease': 0.45, 'eyes.opening': 0.1 },
        downtimeEn: '1-3 days mild swelling', downtimeTh: 'บวมเล็กน้อย 1-3 วัน', lastsEn: 'Can loosen over years', lastsTh: 'ชั้นตาอาจคลายได้ในระยะยาว',
        noteEn: 'Best for thin lids with little fat; quick, no skin cut.', noteTh: 'เหมาะกับหนังตาบางไขมันน้อย ทำเร็ว ไม่มีแผลผ่า' },
      { id: 'eye-incision', en: 'Incisional', th: 'แบบกรีด', procedureId: 'eye-subbrow',
        params: { 'eyes.crease': 0.7, 'eyes.opening': 0.2 },
        downtimeEn: '7-14 days swelling', downtimeTh: 'บวม 7-14 วัน', lastsEn: 'Permanent', lastsTh: 'ถาวร',
        noteEn: 'Removes excess skin and fat; suits fuller or heavier lids.', noteTh: 'ตัดหนังและไขมันส่วนเกินได้ เหมาะกับหนังตาหนาหรือหนังตาตก' },
      { id: 'eye-epi', en: 'Incisional + inner-corner opening', th: 'แบบกรีด + เปิดหัวตา', procedureId: 'epicanthoplasty',
        params: { 'eyes.crease': 0.65, 'eyes.opening': 0.2, 'eyes.innerCorner': 0.5 },
        downtimeEn: '7-14 days', downtimeTh: '7-14 วัน', lastsEn: 'Permanent', lastsTh: 'ถาวร',
        noteEn: 'Adds epicanthoplasty for a longer, more open eye shape.', noteTh: 'เปิดหัวตาร่วมด้วย ตายาวและเปิดกว้างขึ้น' },
      { id: 'eye-ptosis', en: 'Ptosis correction', th: 'แก้กล้ามเนื้อตาอ่อนแรง', procedureId: 'ptosis-correction',
        params: { 'eyes.opening': 0.55, 'eyes.crease': 0.5 },
        downtimeEn: '7-14 days', downtimeTh: '7-14 วัน', lastsEn: 'Permanent', lastsTh: 'ถาวร',
        noteEn: 'Strengthens a weak lid-lifting muscle for brighter, more open eyes.', noteTh: 'ปรับกล้ามเนื้อยกเปลือกตา ตาเปิดกว้างและดูสดใสขึ้น' },
    ],
  },
  {
    id: 'chin', en: 'Chin', th: 'คาง',
    techniques: [
      { id: 'chin-filler', en: 'Filler', th: 'ฟิลเลอร์', procedureId: 'filler-contour',
        params: { 'chin.projection': 0.35, 'chin.length': 0.15 },
        downtimeEn: '0-1 day', downtimeTh: '0-1 วัน', lastsEn: 'About 1-2 years', lastsTh: 'ประมาณ 1-2 ปี',
        noteEn: 'For a chin a few millimetres short; reversible.', noteTh: 'เหมาะกับคางสั้นเล็กน้อย สลายได้' },
      { id: 'chin-implant', en: 'Silicone implant', th: 'ซิลิโคน', procedureId: 'chin-implant',
        params: { 'chin.projection': 0.55, 'chin.length': 0.2 },
        downtimeEn: '4-7 days', downtimeTh: '4-7 วัน', lastsEn: 'Permanent, removable', lastsTh: 'ถาวร ถอดออกได้',
        noteEn: 'Placed over the bone through an incision inside the mouth.', noteTh: 'วางบนกระดูกผ่านแผลในช่องปาก' },
      { id: 'chin-genio', en: 'Sliding genioplasty', th: 'ตัดกระดูกคางเลื่อน', procedureId: 'chin-implant',
        params: { 'chin.projection': 0.5, 'chin.length': -0.3, 'chin.width': -0.15 },
        downtimeEn: '2-3 weeks', downtimeTh: '2-3 สัปดาห์', lastsEn: 'Permanent (bone)', lastsTh: 'ถาวร (กระดูก)',
        noteEn: 'Moves the chin bone itself; the only route for a long or off-centre chin.', noteTh: 'เลื่อนกระดูกคางโดยตรง เป็นวิธีเดียวสำหรับคางยาวหรือคางเบี้ยว' },
    ],
  },
  {
    id: 'vline', en: 'V-line & jaw', th: 'วีไลน์และกราม',
    techniques: [
      { id: 'jaw-botox', en: 'Masseter botox', th: 'โบท็อกซ์กราม', procedureId: 'masseter-botox',
        params: { 'jaw.width': -0.35 },
        downtimeEn: 'None', downtimeTh: 'ไม่มี', lastsEn: 'About 3-6 months', lastsTh: 'ประมาณ 3-6 เดือน',
        noteEn: 'Relaxes a bulky chewing muscle; works on muscle, not bone.', noteTh: 'ลดกล้ามเนื้อกรามที่ใหญ่ ได้ผลกับกล้ามเนื้อ ไม่ใช่กระดูก' },
      { id: 'jaw-thread', en: 'Thread lift', th: 'ร้อยไหม', procedureId: 'facelift',
        params: { 'face.jowls': 0.4, 'face.vline': 0.2 },
        downtimeEn: '1-3 days', downtimeTh: '1-3 วัน', lastsEn: 'About 6-18 months', lastsTh: 'ประมาณ 6-18 เดือน',
        noteEn: 'Lifts sagging soft tissue along the jawline.', noteTh: 'ยกกระชับผิวที่หย่อนคล้อยตามแนวกราม' },
      { id: 'jaw-surgery', en: 'V-line surgery', th: 'ผ่าตัดวีไลน์', procedureId: 'jaw-reduction',
        params: { 'jaw.width': -0.6, 'face.vline': 0.5, 'chin.width': -0.3, 'jaw.angle': 0.3 },
        downtimeEn: '2-4 weeks', downtimeTh: '2-4 สัปดาห์', lastsEn: 'Permanent (bone)', lastsTh: 'ถาวร (กระดูก)',
        noteEn: 'Jaw-angle reduction with chin narrowing; the strongest, most lasting change.', noteTh: 'ตัดมุมกรามร่วมกับลดความกว้างคาง ผลชัดและถาวรที่สุด' },
    ],
  },
  {
    id: 'lips', en: 'Lips', th: 'ริมฝีปาก',
    techniques: [
      { id: 'lip-filler', en: 'Lip filler', th: 'ฟิลเลอร์ปาก', procedureId: 'lip-contour',
        params: { 'lips.upper': 0.4, 'lips.lower': 0.3, 'lips.cupidBow': 0.3 },
        downtimeEn: '1-2 days', downtimeTh: '1-2 วัน', lastsEn: 'About 6-12 months', lastsTh: 'ประมาณ 6-12 เดือน',
        noteEn: 'Adds volume and defines the cupid’s bow; reversible.', noteTh: 'เพิ่มความอิ่มและเน้นปากกระจับ สลายได้' },
      { id: 'lip-lift', en: 'Lip lift', th: 'ยกริมฝีปาก', procedureId: 'lip-lift',
        params: { 'lips.philtrum': 0.6, 'lips.upper': 0.15 },
        downtimeEn: '5-7 days', downtimeTh: '5-7 วัน', lastsEn: 'Permanent', lastsTh: 'ถาวร',
        noteEn: 'Shortens a long upper lip; small scar under the nose.', noteTh: 'ลดระยะริมฝีปากบนที่ยาว แผลเล็กใต้จมูก' },
    ],
  },
  {
    id: 'cheeks', en: 'Cheeks', th: 'แก้ม',
    techniques: [
      { id: 'cheek-buccal', en: 'Buccal fat removal', th: 'ดูดไขมันกระพุ้งแก้ม', procedureId: 'buccal-fat',
        params: { 'face.cheekFullness': -0.5 },
        downtimeEn: '5-7 days', downtimeTh: '5-7 วัน', lastsEn: 'Permanent', lastsTh: 'ถาวร',
        noteEn: 'Slims round lower cheeks; best when the face is not already thin.', noteTh: 'แก้มล่างเพรียวขึ้น เหมาะกับคนที่หน้าไม่ตอบอยู่แล้ว' },
      { id: 'cheek-reduction', en: 'Cheekbone reduction', th: 'ลดโหนกแก้ม', procedureId: 'cheekbone-reduction',
        params: { 'face.cheekbones': -0.5, 'face.width': -0.3 },
        downtimeEn: '2-3 weeks', downtimeTh: '2-3 สัปดาห์', lastsEn: 'Permanent (bone)', lastsTh: 'ถาวร (กระดูก)',
        noteEn: 'Softens wide, prominent cheekbones for a slimmer midface.', noteTh: 'ลดโหนกแก้มที่กว้างและเด่น ใบหน้าส่วนกลางเรียวขึ้น' },
      { id: 'cheek-fat', en: 'Fat grafting', th: 'เติมไขมัน', procedureId: 'filler-contour',
        params: { 'face.temples': 0.4, 'face.midface': 0.4, 'face.nasolabial': 0.35, 'eyes.underEye': 0.3 },
        downtimeEn: '7-10 days', downtimeTh: '7-10 วัน', lastsEn: 'Long-lasting (part is absorbed)', lastsTh: 'อยู่ได้นาน (บางส่วนถูกดูดซึม)',
        noteEn: 'Restores youthful volume with your own fat.', noteTh: 'เติมความอิ่มดูอ่อนเยาว์ด้วยไขมันของตัวเอง' },
    ],
  },
];
