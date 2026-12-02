/**
 * Questions to bring to a consultation (note 103): the checklist plastic-surgery societies publish for patients (credentials, facility, experience and
 * photos, realistic goals, risks, anaesthesia, recovery, total cost and revisions), in English and Thai. Generic on purpose: it does not name a
 * country's licensing body, so it stays correct anywhere; the surgeon answers, the app only helps the patient ask.
 */
export interface ConsultQuestion { en: string; th: string }

export const CONSULT_QUESTIONS: ConsultQuestion[] = [
  { en: 'Are you a licensed doctor with specialist certification in plastic surgery? How can I check this myself?',
    th: 'คุณหมอเป็นแพทย์ที่มีใบอนุญาตและวุฒิบัตรเฉพาะทางศัลยกรรมตกแต่งหรือไม่ และฉันตรวจสอบเองได้อย่างไร' },
  { en: 'Where will the procedure be done, and is that facility licensed and inspected?',
    th: 'ทำหัตถการที่ไหน และสถานพยาบาลนั้นได้รับอนุญาตและผ่านการตรวจสอบหรือไม่' },
  { en: 'How often do you do this procedure, and can I see before and after photos of patients with a face like mine?',
    th: 'คุณหมอทำหัตถการนี้บ่อยแค่ไหน และขอดูภาพก่อน-หลังของผู้ป่วยที่ใบหน้าคล้ายฉันได้หรือไม่' },
  { en: 'Is my goal realistic for my face? What would look different from this simulation?',
    th: 'เป้าหมายของฉันเป็นไปได้จริงกับใบหน้าของฉันหรือไม่ และผลจริงจะต่างจากภาพจำลองนี้อย่างไร' },
  { en: 'What are the risks and the most common complications, and how are they handled?',
    th: 'มีความเสี่ยงและภาวะแทรกซ้อนที่พบบ่อยอะไรบ้าง และแก้ไขอย่างไร' },
  { en: 'What anaesthesia will be used, and who will give it?',
    th: 'ใช้การดมยาหรือยาชาแบบไหน และใครเป็นผู้ให้' },
  { en: 'What does recovery look like: days off work, follow-up visits, and when are the results final?',
    th: 'การพักฟื้นเป็นอย่างไร ต้องหยุดงานกี่วัน นัดติดตามผลเมื่อไร และเห็นผลจริงเมื่อไร' },
  { en: 'What is the total cost, and what happens (and what does it cost) if I need a revision?',
    th: 'ค่าใช้จ่ายทั้งหมดเท่าไร และถ้าต้องแก้ไขซ้ำจะทำอย่างไรและเสียค่าใช้จ่ายเท่าไร' },
];
