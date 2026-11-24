/** User-facing scan copy (English + short Thai sub-label). Keys are stable for tests and analytics. */

export interface ScanMessage {
  key: MessageKey;
  text: string;
  th: string;
}

const M = {
  // Guidance
  findFace: ['Fit your face in the oval', 'วางใบหน้าให้อยู่ในกรอบ'],
  lookStraight: ['Look straight at the camera', 'มองตรงไปที่กล้อง'],
  phoneUp: ['Raise your phone to eye level', 'ยกโทรศัพท์ให้อยู่ระดับสายตา'],
  phoneDown: ['Lower your phone to eye level', 'ลดโทรศัพท์ให้อยู่ระดับสายตา'],
  hold: ['Hold still', 'นิ่งไว้สักครู่'],
  turnLeft: ['Slowly turn your head to the left', 'ค่อยๆ หันหน้าไปทางซ้าย'],
  furtherLeft: ['A little further left', 'หันซ้ายอีกนิด'],
  turnRight: ['Now slowly turn to the right', 'ค่อยๆ หันหน้าไปทางขวา'],
  furtherRight: ['A little further right', 'หันขวาอีกนิด'],
  backRight: ['Turn back a little to the right', 'หันกลับมาทางขวาเล็กน้อย'],
  backLeft: ['Turn back a little to the left', 'หันกลับมาทางซ้ายเล็กน้อย'],
  levelChin: ['Keep your chin level', 'รักษาระดับคางให้ตรง'],
  faceCamera: ['Face the camera first', 'หันหน้าตรงก่อน'],
  chinUp: ['Tilt your chin up a little', 'เงยคางขึ้นเล็กน้อย'],
  chinDown: ['Now tilt your chin down a little', 'ก้มคางลงเล็กน้อย'],
  lessUp: ['Not quite so far up', 'เงยน้อยลงอีกนิด'],
  lessDown: ['Not quite so far down', 'ก้มน้อยลงอีกนิด'],
  done: ['Got it!', 'เรียบร้อย'],
  // Problems
  multiFace: ['Only one face please', 'ขอใบหน้าเดียวในกรอบ'],
  noFace: ['We can’t see your face', 'ไม่พบใบหน้า'],
  closer: ['Move closer', 'ขยับเข้ามาใกล้อีกนิด'],
  back: ['Move back a little', 'ถอยออกไปอีกนิด'],
  center: ['Center your face in the oval', 'จัดใบหน้าให้อยู่กลางกรอบ'],
  dark: ['Too dark, find more light', 'มืดเกินไป หาที่สว่างขึ้น'],
  bright: ['Too bright, avoid direct light', 'สว่างเกินไป เลี่ยงแสงจ้า'],
  fast: ['Too fast, slow down', 'เร็วไป ค่อยๆ หัน'],
  eyes: ['Keep your eyes open', 'ลืมตาไว้นะ'],
  mouth: ['Relax your mouth', 'ผ่อนคลายริมฝีปาก'],
  upright: ['Keep your head upright', 'ตั้งศีรษะให้ตรง'],
} as const;

export type MessageKey = keyof typeof M;

export function msg(key: MessageKey): ScanMessage {
  const [text, th] = M[key];
  return { key, text, th };
}
