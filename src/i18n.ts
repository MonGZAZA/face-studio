/**
 * Minimal Thai / English UI localisation.
 *
 * Strings are keyed by their English source text, so `tr('Compare')` returns the Thai text when
 * Thai is active and the English text otherwise (missing translations fall back to English).
 * The language is remembered per device; the default follows the browser language.
 * Components re-render on change through `useLang()`.
 */
import { useSyncExternalStore } from 'react';

export type Lang = 'en' | 'th';
const KEY = 'chom.lang';

function initial(): Lang {
  try {
    const saved = localStorage.getItem(KEY);
    if (saved === 'en' || saved === 'th') return saved;
  } catch { /* storage blocked */ }
  try { return navigator.language?.toLowerCase().startsWith('th') ? 'th' : 'en'; } catch { return 'en'; }
}

let current: Lang = typeof window === 'undefined' ? 'en' : initial();
const listeners = new Set<() => void>();

export function getLang(): Lang { return current; }

export function setLang(l: Lang): void {
  if (l === current) return;
  current = l;
  try { localStorage.setItem(KEY, l); } catch { /* ignore */ }
  try { document.documentElement.lang = l; } catch { /* ignore */ }
  listeners.forEach((f) => f());
}

export function useLang(): Lang {
  return useSyncExternalStore(
    (cb) => { listeners.add(cb); return () => listeners.delete(cb); },
    () => current,
    () => 'en',
  );
}

/** Translate an English UI string (falls back to English). `{n}` placeholders are filled from `vars`. */
export function tr(en: string, vars?: Record<string, string | number>): string {
  let s = current === 'th' ? TH[en] ?? trPattern(en) ?? en : en;
  if (vars) for (const [k, v] of Object.entries(vars)) s = s.split(`{${k}}`).join(String(v));
  return s;
}

/** Dynamic messages (engine notes, toasts with names/counts) translated by pattern. */
const PATTERNS: [RegExp, (m: RegExpMatchArray) => string][] = [
  [/^(.+) softened to keep the surface smooth$/, (m) => `${t(m[1])} ถูกปรับให้นุ่มลงเพื่อให้พื้นผิวเรียบเนียน`],
  [/^(.+) limited to keep proportions natural$/, (m) => `${t(m[1])} ถูกจำกัดเพื่อรักษาสัดส่วนให้เป็นธรรมชาติ`],
  [/^(.+) eased back so the overall look stays natural$/, (m) => `${t(m[1])} ถูกลดลงเพื่อให้ภาพรวมยังดูเป็นธรรมชาติ`],
  [/^(\d+) spots? cleared$/, (m) => `ลบแล้ว ${m[1]} จุด`],
  [/^(.+) added · tap again to remove$/, (m) => `เพิ่ม "${t(m[1])}" แล้ว · แตะอีกครั้งเพื่อเอาออก`],
  [/^(.+) removed$/, (m) => `เอา "${t(m[1])}" ออกแล้ว`],
  [/^(.+) applied$/, (m) => `ใช้ "${t(m[1])}" แล้ว`],
  [/^(.+) deleted$/, (m) => `ลบ "${t(m[1])}" แล้ว`],
  [/^Look (\d+)$/, (m) => `ลุค ${m[1]}`],
];
function t(s: string): string { return TH[s] ?? trPattern(s) ?? s; }
function trPattern(en: string): string | null {
  for (const [re, f] of PATTERNS) { const m = en.match(re); if (m) return f(m); }
  return null;
}

/** Thai intensity wording for slider descriptors ("Slightly wider" -> "กว้างขึ้นเล็กน้อย"). */
export function trDescriptor(word: string, amount: number): string {
  const w = TH[word] ?? word;
  if (current !== 'th') return '';
  if (amount < 0.42) return `${w}เล็กน้อย`;
  if (amount < 0.72) return w;
  return `${w}มาก`;
}

const TH: Record<string, string> = {
  // ---- 3D hair ----
  Hair: 'ผม', 'Already balanced': 'สมดุลอยู่แล้ว', 'undo to go back': 'กดย้อนกลับเพื่อยกเลิก', 'Balance profile': 'ปรับด้านข้างให้สมดุล', 'Smallest natural change that brings the E-line and facial thirds into their typical ranges. The ranges are general and the profile is estimated, so treat it as a starting point, not a plan': 'ปรับให้น้อยที่สุดอย่างเป็นธรรมชาติ เพื่อให้ E-line และสัดส่วนใบหน้าอยู่ในช่วงทั่วไป ช่วงอ้างอิงเป็นค่าทั่วไปและรูปด้านข้างเป็นค่าประมาณ ใช้เป็นจุดเริ่มต้น ไม่ใช่แผนการรักษา', 'Balance proportions': 'ปรับสัดส่วนให้สมดุล', 'Balanced proportions': 'สัดส่วนสมดุล', 'Nose proportions are already balanced': 'สัดส่วนจมูกสมดุลอยู่แล้ว', 'Smallest natural change that brings the nose measurements into their typical ranges. The ranges are general and the nose depth is estimated, so treat it as a starting point, not a plan': 'ปรับให้น้อยที่สุดอย่างเป็นธรรมชาติ เพื่อให้สัดส่วนจมูกอยู่ในช่วงทั่วไป ช่วงอ้างอิงเป็นค่าทั่วไปและความลึกของจมูกเป็นค่าประมาณ ใช้เป็นจุดเริ่มต้น ไม่ใช่แผนการรักษา', Jaw: 'กราม', Chin: 'คาง', Profile: 'ด้านข้าง', 'Nose shapes': 'ทรงจมูก', 'Natural refine': 'ปรับเล็กน้อยแบบธรรมชาติ', 'Soft K-style': 'สไตล์เกาหลีละมุน',
  'High straight bridge': 'สันโด่งตรง', 'Button tip': 'ปลายเชิดน่ารัก', 'Straight profile': 'สันตรง (ลดโหนก)', 'Slim nostrils': 'ปีกจมูกเล็ก',
  'A little higher bridge and a neater, more defined tip.': 'สันจมูกโด่งขึ้นเล็กน้อย ปลายจมูกเรียบร้อยและชัดขึ้น',
  'Soft, smooth bridge, slightly lifted small tip, slimmer nostrils.': 'สันจมูกนุ่มเรียบ ปลายเล็กเชิดเล็กน้อย ปีกจมูกเพรียว',
  'Higher, straight bridge from between the eyes to a defined tip.': 'สันจมูกสูงตรงตั้งแต่ระหว่างตาถึงปลายจมูกที่ชัด',
  'Shorter nose with a cute, lifted rounded tip.': 'จมูกสั้นลง ปลายมนเชิดน่ารัก',
  'Hump smoothed out for a straight side profile.': 'เกลาโหนกสันจมูกให้ด้านข้างตรง',
  'Narrower nostril base and less flare, slimmer tip.': 'ฐานปีกจมูกแคบลง บานน้อยลง ปลายเพรียวขึ้น', 'Side by side': 'เทียบข้างกัน', Measure: 'วัดสัดส่วน', Display: 'การแสดงผล', Clay: 'ผิวเรียบ', 'Change map': 'แผนที่การเปลี่ยนแปลง', Front: 'ด้านหน้า', '¾ R': '¾ ขวา', '¾ L': '¾ ซ้าย', 'Profile R': 'ด้านข้างขวา', 'Profile L': 'ด้านข้างซ้าย', Below: 'มุมล่าง', 'Before to after': 'ก่อนถึงหลัง', 'Change map: blue = reduced, red = added': 'แผนที่: สีน้ำเงิน = ลดลง สีแดง = เพิ่มขึ้น', 'Face only': 'เฉพาะใบหน้า', 'Full head': 'ทั้งศีรษะ', 'My hair': 'ผมของฉัน', 'Reading your hair…': 'กำลังอ่านทรงผมของคุณ…', Short: 'สั้น', Bob: 'บ็อบ', Long: 'ยาว', 'Tied back': 'มัดผม', 'No hair': 'ไม่มีผม', 'Starting camera…': 'กำลังเปิดกล้อง…', 'Loading face tracking…': 'กำลังโหลดระบบจับใบหน้า…', 'Look at the camera': 'มองที่กล้อง', 'Camera unavailable': 'ใช้กล้องไม่ได้', 'Your plan, live': 'แผนของคุณ แบบสด', 'Live mirror': 'กระจกสด', 'Face studio': 'สตูดิโอใบหน้า', 'See it live': 'ลองดูแบบสด', View: 'มุมมอง', 'Getting ready…': 'กำลังเตรียมความพร้อม…', Camera: 'กล้อง', 'Face tracking': 'ระบบจับใบหน้า', 'Skin filter': 'ฟิลเตอร์ผิว',
  'Downloading face tracking…': 'กำลังดาวน์โหลดระบบจับใบหน้า…', 'Preparing face tracking…': 'กำลังเตรียมระบบจับใบหน้า…',
  'Downloading skin filter…': 'กำลังดาวน์โหลดฟิลเตอร์ผิว…', 'Preparing skin filter…': 'กำลังเตรียมฟิลเตอร์ผิว…', 'Almost there…': 'ใกล้เสร็จแล้ว…',
  'First time only: this can take up to a minute on a phone.': 'ครั้งแรกเท่านั้น: บนมือถืออาจใช้เวลาถึงหนึ่งนาที',
  'Waiting for the camera. Allow access if your browser asks, or close other apps that use it.': 'กำลังรอกล้อง กดอนุญาตหากเบราว์เซอร์ถาม หรือปิดแอปอื่นที่ใช้กล้องอยู่',
  'Close scan': 'ปิดการสแกน',
  'Scan progress': 'ความคืบหน้าการสแกน',
  'Oval size': 'ขนาดวงรี', 'Voice guide': 'เสียงนำทาง', 'Oval height': 'ตำแหน่งวงรี',
  'How it works': 'วิธีการทำงาน',
  'Dismiss': 'ปิดข้อความ',
  'Features': 'คุณสมบัติ',
  'Preview': 'ตัวอย่าง',
  'Original photo': 'รูปต้นฉบับ',
  'Edited photo': 'รูปที่แก้ไขแล้ว',
  'Before and after divider': 'ตัวแบ่งก่อนและหลัง',
  'Back to start': 'กลับไปหน้าแรก',
  'Save or share image': 'บันทึกหรือแชร์รูป',
  'Undo last heal': 'ย้อนการลบจุดบกพร่องล่าสุด',
  'Redo': 'ทำซ้ำ',
  'Split before and after': 'แบ่งดูก่อนและหลัง',
  'Edit tools': 'เครื่องมือแก้ไข',
  'Keyboard and mouse shortcuts': 'คีย์ลัดคีย์บอร์ดและเมาส์',
  Undo: 'ย้อนกลับ', selected: 'เลือกแล้ว', ', edited': ', แก้ไขแล้ว', 'Loading face tracking': 'กำลังโหลดระบบจับใบหน้า',
  'Still working. Hang on…': 'ยังทำงานอยู่ รอสักครู่…', 'Try again': 'ลองอีกครั้ง',
  'Camera access is off. Allow the camera for this site in your browser settings, then try again.': 'การเข้าถึงกล้องปิดอยู่ อนุญาตกล้องสำหรับเว็บไซต์นี้ในการตั้งค่าเบราว์เซอร์ แล้วลองอีกครั้ง',
  "Can't open the camera. Close other apps that use it, then try again.": 'เปิดกล้องไม่ได้ ปิดแอปอื่นที่ใช้กล้องอยู่ แล้วลองอีกครั้ง',
  "We couldn't find a face in that photo. Try a well-lit, front-facing photo with your whole face visible.": 'เราไม่พบใบหน้าในรูปนั้น ลองใช้รูปที่แสงดี ถ่ายตรงหน้า และเห็นใบหน้าทั้งหมด',
  'Something went wrong while building your 3D face. Please try again in soft, even light.': 'เกิดข้อผิดพลาดระหว่างสร้างใบหน้า 3 มิติของคุณ กรุณาลองอีกครั้งในแสงนุ่มและสม่ำเสมอ',
  "Couldn't load that part of the app. Check your connection and try again.": 'โหลดส่วนนี้ของแอปไม่ได้ ตรวจสอบการเชื่อมต่อแล้วลองอีกครั้ง',
  "We couldn't read that file. Use a JPG or PNG photo.": 'อ่านไฟล์นั้นไม่ได้ กรุณาใช้รูปถ่ายแบบ JPG หรือ PNG',
  "Face tracking couldn't start. Check your connection and try again.": 'เริ่มระบบจับใบหน้าไม่ได้ ตรวจสอบการเชื่อมต่อ แล้วลองอีกครั้ง',
  'This page needs a secure (https) connection to use the camera.': 'หน้านี้ต้องใช้การเชื่อมต่อที่ปลอดภัย (https) เพื่อใช้กล้อง',
  'Tracking good': 'การจับใบหน้าดี', 'Tracking recovering…': 'กำลังจับใบหน้าใหม่…', Weak: 'อ่อน', Lost: 'หลุด', Close: 'ปิด', 'Hold to see before': 'กดค้างเพื่อดูก่อนทำ', 'Questions to ask at your consultation': 'คำถามที่ควรถามตอนปรึกษาแพทย์', "What this simulation can't show": 'สิ่งที่การจำลองนี้แสดงไม่ได้', 'Otoplasty (ear pinning)': 'ผ่าตัดแก้ไขหู (ตกแต่งใบหู)', 'ears are not part of the face scan': 'หูไม่อยู่ในการสแกนใบหน้า', 'Neck lift / chin liposuction': 'ยกกระชับคอ / ดูดไขมันใต้คาง', 'the neck is not scanned': 'ไม่ได้สแกนบริเวณคอ', 'Hairline lowering / hair transplant': 'ลดเส้นผมหน้าผาก / ปลูกผม', 'hair is not modelled': 'ไม่ได้จำลองเส้นผม', Septoplasty: 'ผ่าตัดผนังกั้นช่องจมูก', 'functional (breathing), no visible change': 'เพื่อการหายใจ ไม่มีการเปลี่ยนแปลงที่มองเห็น', 'Delete my saved data from this device': 'ลบข้อมูลที่บันทึกไว้ในเครื่องนี้', 'Delete everything this app saved on this device (your consent, saved looks and settings)? Your face is never stored. The page will reload.': 'ลบทุกอย่างที่แอปนี้บันทึกไว้ในเครื่อง (ความยินยอม ลุคที่บันทึก และการตั้งค่า) ใช่หรือไม่ ใบหน้าของคุณไม่เคยถูกบันทึก หน้านี้จะโหลดใหม่', 'No changes in your plan yet: pick a look on the side': 'แผนยังไม่มีการเปลี่ยนแปลง เลือกลุคด้านข้างได้เลย', 'Your plan, shown stronger (×{k})': 'แผนของคุณ แสดงชัดขึ้น (×{k})', Real: 'ตามจริง', Clear: 'ชัด', Looks: 'ลุค', 'How strongly to show the change': 'ความชัดของการเปลี่ยนแปลง',
  // ---- Welcome ----
  'See your refined look in 3D before you decide.': 'เห็นลุคใหม่ของคุณแบบ 3D ก่อนตัดสินใจ',
  'A 20-second scan builds a 3D model of your face. Then fine-tune nose, eyes, lips and jaw with natural-looking limits.':
    'สแกน 20 วินาทีเพื่อสร้างโมเดลใบหน้า 3D แล้วปรับจมูก ตา ปาก และกรามได้อย่างเป็นธรรมชาติ',
  'Scan': 'สแกน', 'Refine': 'ปรับ', 'Compare': 'เปรียบเทียบ',
  'Scan my face': 'สแกนหน้าของฉัน', 'Upload a photo': 'อัปโหลดรูปภาพ', 'Try with a sample face': 'ลองกับหน้าตัวอย่าง',
  'Your face never leaves your phone': 'ข้อมูลใบหน้าไม่ออกจากเครื่องของคุณ',
  'A visual simulation, not a medical prediction. Real results depend on your anatomy. Always consult a licensed surgeon.':
    'เป็นภาพจำลองเท่านั้น ไม่ใช่การพยากรณ์ทางการแพทย์ ผลจริงขึ้นกับโครงสร้างใบหน้าของแต่ละคน ควรปรึกษาแพทย์ผู้เชี่ยวชาญเสมอ',
  // ---- Studio chrome ----
  'Reset all': 'รีเซ็ตทั้งหมด', 'Split': 'แบ่งดู', 'Original': 'ต้นฉบับ', 'Before': 'ก่อน', 'After': 'หลัง',
  'Whole face': 'ทั้งใบหน้า', 'Natural': 'ธรรมชาติ', 'Done': 'เสร็จ', 'Bold': 'ชัดเจน', 'Unrealistic': 'ไม่สมจริง', 'Photo': 'รูปถ่าย',
  'Naturalness': 'ความเป็นธรรมชาติ', 'Natural limits': 'ขีดจำกัดธรรมชาติ', 'Keeps proportions realistic': 'รักษาสัดส่วนให้สมจริง',
  'How believable your result looks. Above 75 reads as a natural, achievable change.':
    'ผลลัพธ์ดูน่าเชื่อแค่ไหน คะแนนมากกว่า 75 คือการเปลี่ยนแปลงที่เป็นธรรมชาติและทำได้จริง',
  'Tap a feature to edit · Hold Compare for the original': 'แตะส่วนของใบหน้าเพื่อปรับ · กดค้าง "เปรียบเทียบ" เพื่อดูต้นฉบับ',
  'Drag to turn · Tap a feature to edit': 'ลากเพื่อหมุน · แตะส่วนของใบหน้าเพื่อปรับ',
  'Drag a feature to reshape it · Right-drag to turn · Scroll to zoom': 'ลากส่วนของใบหน้าเพื่อปรับรูป · คลิกขวาลากเพื่อหมุน · เลื่อนเพื่อซูม',
  'drag to reshape': 'ลากเพื่อปรับรูป',
  'Mix looks, tap again to remove one, then fine-tune any feature.': 'ผสมลุคได้หลายแบบ แตะซ้ำเพื่อเอาออก แล้วปรับรายละเอียดต่อได้',
  'Natural you': 'ตัวคุณแบบธรรมชาติ', 'Your scan, untouched': 'หน้าจากการสแกน ยังไม่ปรับ',
  'Fewer options': 'แสดงน้อยลง', 'More options ({n})': 'ตัวเลือกเพิ่มเติม ({n})', 'More options (open while edited)': 'ตัวเลือกเพิ่มเติม (เปิดอยู่เพราะมีการปรับ)',
  '{n} edited': 'ปรับแล้ว {n}', 'Reset {x}': 'รีเซ็ต{x}',
  'Light': 'เบา', 'Medium': 'ปานกลาง', 'Strong': 'เข้ม', 'Off': 'ปิด',
  // ---- Skin ----
  'Auto retouch': 'รีทัชอัตโนมัติ', 'Retouching…': 'กำลังรีทัช…', 'Analysing skin…': 'กำลังวิเคราะห์ผิว…',
  '{n} spots found': 'พบ {n} จุด', 'Balanced finish': 'ผิวสม่ำเสมอดีแล้ว',
  'Healing brush': 'แปรงลบจุด', 'Tap spots on your face': 'แตะจุดบนใบหน้า', 'Tap to heal spots': 'แตะเพื่อลบจุด', '{n} healed': 'ลบแล้ว {n} จุด',
  'Clear blemishes': 'ลบสิวและจุดด่าง', 'Removes spots and acne automatically': 'ลบสิวและจุดต่าง ๆ อัตโนมัติ',
  'Smooth': 'ผิวเนียน', 'Softens texture but keeps real pores': 'ผิวเนียนขึ้นแต่ยังเห็นรูขุมขนจริง',
  'Even tone': 'สีผิวสม่ำเสมอ', 'Calms redness and blotches': 'ลดรอยแดงและผิวไม่สม่ำเสมอ',
  'Smooth wrinkles': 'ลดริ้วรอย', "Softens forehead lines, frown lines and crow's feet (botox look)": 'ลดริ้วรอยหน้าผาก ระหว่างคิ้ว และตีนกา (แบบโบท็อกซ์)',
  'Fade dark spots': 'ลดฝ้า กระ จุดด่างดำ', 'Lightens melasma, freckles and sun spots': 'ทำให้ฝ้า กระ และจุดด่างดำจางลง',
  // ---- Saved looks / procedures ----
  'My looks': 'ลุคของฉัน', 'Save this look': 'บันทึกลุคนี้', 'Saving…': 'กำลังบันทึก…',
  'Save looks to compare them later. They stay on this phone.': 'บันทึกลุคไว้เทียบภายหลัง ข้อมูลเก็บในเครื่องนี้เท่านั้น',
  'Procedures for this look': 'หัตถการสำหรับลุคนี้', 'Edit a feature to see which procedures could achieve it.': 'ปรับส่วนใดส่วนหนึ่งเพื่อดูว่าหัตถการใดทำได้',
  'Price on consultation': 'ราคาตามการปรึกษาแพทย์', 'no downtime': 'ไม่มีช่วงพักฟื้น', '~{n} days downtime': 'พักฟื้นประมาณ {n} วัน',
  'Indicative price ranges from CHOM partner clinics where listed. A simulation, not a medical prediction: a licensed surgeon will advise what suits you.':
    'ช่วงราคาโดยประมาณจากคลินิกพันธมิตร CHOM (ถ้ามี) เป็นภาพจำลอง ไม่ใช่การพยากรณ์ทางการแพทย์ แพทย์จะแนะนำสิ่งที่เหมาะกับคุณ',
  // ---- Looks ----
  'Soft V-line': 'หน้าเรียววีไลน์', 'Gently tapered jaw and slimmer lower cheeks': 'กรามเรียวลงเล็กน้อย แก้มล่างเพรียวขึ้น',
  'Refined nose': 'จมูกสวยได้รูป', 'Slimmer nostrils, neater tip and a touch more bridge': 'ปีกจมูกเล็กลง ปลายจมูกเรียบร้อย สันโด่งขึ้นเล็กน้อย',
  'Brighter eyes': 'ตาสดใส', 'Slightly larger eyes with a lifted outer corner': 'ตาโตขึ้นเล็กน้อย หางตายกขึ้น',
  'Double eyelid': 'ตาสองชั้น', 'Natural tapered crease, slightly more open eyes and inner corner': 'ชั้นตาธรรมชาติแบบเรียว ตาเปิดขึ้นและเปิดหัวตาเล็กน้อย',
  'Fuller lips': 'ปากอวบอิ่ม', 'Natural-looking volume with softly lifted corners': 'ปากอิ่มอย่างเป็นธรรมชาติ มุมปากยกเล็กน้อย',
  'Balanced profile': 'หน้าข้างสมดุล', 'Stronger chin and bridge for a harmonious side view': 'คางและสันจมูกชัดขึ้น หน้าข้างสมดุล',
  'Youthful volume': 'หน้าอิ่มดูเด็ก', 'Soft fullness at temples, mid-cheeks and smile lines, like fat grafting': 'เติมความอิ่มที่ขมับ แก้ม และร่องแก้ม คล้ายการเติมไขมัน',
  'Balanced symmetry': 'หน้าสมมาตร', 'Evens out left/right differences while keeping your own features': 'ปรับซ้ายขวาให้สมดุล โดยยังคงเอกลักษณ์ของคุณ',
  'Thai trend': 'เทรนด์ไทย', 'Higher bridge, slimmer nose and a soft V-line': 'สันจมูกโด่ง จมูกเพรียว หน้าวีไลน์แบบนุ่มนวล',
  // ---- Control labels ----
  'Width': 'ความกว้างหน้า', 'Lower face': 'ใบหน้าส่วนล่าง', 'V-line': 'วีไลน์', 'Cheekbones': 'โหนกแก้ม', 'Cheek fullness': 'แก้มส่วนล่าง',
  'Forehead': 'หน้าผาก', 'Temples': 'ขมับ', 'Apple cheeks': 'แก้มป่อง (แอปเปิล)', 'Smile lines': 'ร่องแก้ม', 'Jowl lift': 'ยกกรอบหน้า', 'Symmetry': 'ความสมมาตร',
  'Jaw width': 'ความกว้างกราม', 'Jaw angle': 'มุมกราม', 'Chin forward': 'คางยื่น', 'Chin length': 'ความยาวคาง', 'Chin width': 'ความกว้างคาง',
  'Bridge height': 'ความโด่งสันจมูก', 'Nose width': 'ความกว้างปีกจมูก', 'Tip projection': 'ปลายจมูกพุ่ง', 'Tip rotation': 'ปลายจมูกเชิด', 'Tip size': 'ขนาดปลายจมูก',
  'Nose length': 'ความยาวจมูก', 'Bridge start': 'จุดเริ่มสันจมูก', 'Hump': 'โหนกสันจมูก', 'Bridge width': 'ความกว้างสันจมูก',
  'Lower bridge': 'สันจมูกช่วงล่าง', 'Supratip': 'เหนือปลายจมูก', 'Tip width': 'ความกว้างปลายจมูก', 'Tip definition': 'ความคมปลายจมูก',
  'Columella': 'แกนกลางจมูก (คอลูเมลลา)', 'Nostril flare': 'ความบานปีกจมูก', Bridge: 'สันจมูก', Tip: 'ปลายจมูก', Nostrils: 'รูจมูกและปีกจมูก',
  'Lower or raise the lower part of the bridge, just above the tip': 'ลดหรือเสริมสันจมูกช่วงล่าง เหนือปลายจมูก',
  'Deeper break or fuller area just above the tip': 'ร่องเหนือปลายจมูกชัดขึ้นหรืออิ่มขึ้น',
  'Narrower or wider, more bulbous tip': 'ปลายจมูกแคบลงหรือกว้างและกลมขึ้น',
  'Softer or sharper, more defined tip': 'ปลายจมูกนุ่มลงหรือคมชัดขึ้น',
  'Less or more columella showing under the tip': 'เห็นแกนกลางจมูกใต้ปลายจมูกน้อยลงหรือมากขึ้น',
  'Less or more flared nostril rims': 'ขอบปีกจมูกบานน้อยลงหรือมากขึ้น',
  'Size': 'ขนาดตา', 'Spacing': 'ระยะห่างตา', 'Height': 'ระดับ', 'Tilt': 'หางตา', 'Opening': 'ตาเปิด', 'Inner corner': 'หัวตา', 'Outer corner': 'หางตา (ยาว)', 'Under-eye': 'ใต้ตา',
  'Arch': 'โค้งคิ้ว', 'Upper lip': 'ริมฝีปากบน', 'Lower lip': 'ริมฝีปากล่าง', 'Mouth width': 'ความกว้างปาก', 'Mouth height': 'ตำแหน่งปาก', 'Corners': 'มุมปาก',
  'Lip lift': 'ยกริมฝีปาก', "Cupid's bow": 'ปากกระจับ', 'Dimples': 'ลักยิ้ม',
  // ---- Control hints ----
  'Slimmer or broader face from cheeks to jaw': 'หน้าเรียวหรือกว้างขึ้น ตั้งแต่แก้มถึงกราม',
  'Shorter or longer lower third (nose to chin)': 'ใบหน้าส่วนล่าง (จมูกถึงคาง) สั้นหรือยาวขึ้น',
  'Taper the jawline toward the chin for a V-shaped face': 'กรอบหน้าเรียวลงสู่คางเป็นรูปตัววี',
  'Softer or more defined cheekbones': 'โหนกแก้มนุ่มลงหรือชัดขึ้น',
  'Slimmer (buccal) or fuller lower cheeks': 'แก้มล่างเพรียวลง (ไขมันกระพุ้งแก้ม) หรืออิ่มขึ้น',
  'Flatter or rounder, fuller forehead (augmentation)': 'หน้าผากแบนหรือโหนกนูนขึ้น (เสริมหน้าผาก)',
  'Hollower or fuller temples (filler)': 'ขมับตอบหรืออิ่มขึ้น (ฟิลเลอร์)',
  'Flatter or fuller mid-cheek volume under the eyes': 'แก้มใต้ตาแบนหรืออิ่มขึ้น',
  'Deeper or softer nasolabial folds (filler)': 'ร่องแก้มลึกหรือตื้นลง (ฟิลเลอร์)',
  'Heavier or lifted jowls along the jawline (face lift)': 'กรอบหน้าหย่อนหรือยกกระชับขึ้น (ดึงหน้า)',
  'Balance the left and right sides of your face (asymmetry correction)': 'ปรับใบหน้าซ้ายขวาให้สมดุล (แก้หน้าเบี้ยว)',
  'Narrow or widen the jaw angles': 'มุมกรามแคบหรือกว้างขึ้น',
  'Sharper or softer, rounder jaw corners': 'มุมกรามคมหรือมนขึ้น',
  'Move the chin forward or back in profile': 'คางยื่นออกหรือหดเข้าเมื่อมองด้านข้าง',
  'Shorter or longer chin': 'คางสั้นหรือยาวขึ้น', 'Pointier or broader chin': 'คางแหลมหรือกว้างขึ้น',
  'Lower or higher nasal bridge': 'สันจมูกต่ำหรือโด่งขึ้น', 'Narrow or widen the nostrils (alar base)': 'ปีกจมูกแคบหรือกว้างขึ้น',
  'Tip sits closer to or further from the face': 'ปลายจมูกยุบหรือพุ่งขึ้น', 'Turn the tip down or up': 'ปลายจมูกงุ้มหรือเชิดขึ้น',
  'Refined or rounder nose tip': 'ปลายจมูกเล็กเรียวหรือมนขึ้น', 'Shorter or longer nose': 'จมูกสั้นหรือยาวขึ้น',
  'Bridge starts lower or higher between the eyes (radix)': 'สันจมูกเริ่มต่ำหรือสูงขึ้นระหว่างตา',
  'Smooth out or add a bump on the bridge (dorsal hump)': 'ลดหรือเพิ่มโหนกบนสันจมูก',
  'Slimmer or wider bony bridge (osteotomy)': 'สันจมูกส่วนกระดูกแคบหรือกว้างขึ้น',
  'Smaller or larger eyes': 'ตาเล็กหรือโตขึ้น', 'Eyes closer together or further apart': 'ตาชิดหรือห่างกันขึ้น', 'Move the eyes down or up': 'ตาต่ำลงหรือสูงขึ้น',
  'Droopier or more lifted outer corners (canthal tilt)': 'หางตาตกหรือยกขึ้น',
  'Add a natural double-eyelid crease (right = higher, more defined)': 'เพิ่มชั้นตาสองชั้นแบบธรรมชาติ (ยิ่งมากยิ่งชั้นสูงชัด)',
  'Sleepier or more open eyes (ptosis correction)': 'ตาปรือหรือเปิดกว้างขึ้น (แก้ตาตก)',
  'Open the inner corner (epicanthoplasty)': 'เปิดหัวตา', 'Lengthen the outer corner (lateral canthoplasty)': 'เปิดหางตาให้ยาวขึ้น',
  'Hollower or smoother under-eye area (tear trough)': 'ใต้ตาลึกหรือเรียบขึ้น (ร่องน้ำตา)',
  'Lower or raise the brows': 'คิ้วต่ำลงหรือยกขึ้น', 'Flatter or more lifted brow tails': 'หางคิ้วตรงหรือโก่งขึ้น',
  'Thinner or fuller upper lip': 'ปากบนบางหรืออิ่มขึ้น', 'Thinner or fuller lower lip': 'ปากล่างบางหรืออิ่มขึ้น',
  'Narrower or wider mouth': 'ปากแคบหรือกว้างขึ้น', 'Move the mouth down or up': 'ปากต่ำลงหรือสูงขึ้น',
  'Downturned or lifted mouth corners (soft smile)': 'มุมปากตกหรือยกขึ้น (ยิ้มอ่อน ๆ)',
  'Longer or shorter skin between nose and lip (lip lift)': 'ระยะจมูกถึงปากยาวหรือสั้นลง (ยกริมฝีปาก)',
  "Softer or more defined cupid's bow peaks": 'ยอดปากกระจับนุ่มหรือชัดขึ้น',
  'Add soft cheek dimples beside the mouth corners (dimpleplasty)': 'เพิ่มลักยิ้มข้างมุมปาก',
  // ---- Feature names used in notes ----
  'Face shape': 'รูปหน้า', 'Jaw & chin': 'กรามและคาง', 'Nose': 'จมูก', 'Eyes': 'ดวงตา', 'Brows': 'คิ้ว', 'Lips': 'ริมฝีปาก', 'Skin': 'ผิว',
  // ---- Toasts ----
  'Back to your natural face · Undo anytime': 'กลับเป็นหน้าธรรมชาติแล้ว · กดย้อนกลับได้ตลอด',
  'Couldn’t save the image': 'บันทึกรูปไม่สำเร็จ', 'Couldn’t save this look': 'บันทึกลุคไม่สำเร็จ', 'Image saved': 'บันทึกรูปแล้ว',
  'Limits off · results may look unrealistic': 'ปิดขีดจำกัดแล้ว · ผลลัพธ์อาจดูไม่สมจริง', 'Look saved on this phone': 'บันทึกลุคไว้ในเครื่องนี้แล้ว', 'Look saved. The oldest look was removed to make room.': 'บันทึกลุคแล้ว ลุคเก่าที่สุดถูกลบเพื่อเว้นที่ว่าง',
  'Natural limits on': 'เปิดขีดจำกัดธรรมชาติแล้ว', 'Skin refined, naturally': 'ปรับผิวอย่างเป็นธรรมชาติแล้ว',
  // ---- Dialogs ----
  'Turn off natural limits?': 'ปิดขีดจำกัดธรรมชาติ?', 'Turn off': 'ปิด', 'Keep limits': 'คงขีดจำกัดไว้',
  'Without limits, changes can go beyond what looks natural or what a real procedure could achieve. You can turn them back on anytime.':
    'หากไม่มีขีดจำกัด การปรับอาจเกินกว่าที่ดูเป็นธรรมชาติหรือที่หัตถการจริงทำได้ เปิดกลับได้ตลอดเวลา',
  'Start over?': 'เริ่มใหม่?', 'Start over': 'เริ่มใหม่', 'Keep editing': 'แก้ไขต่อ', 'Cancel': 'ยกเลิก',
  'Your edits on this face will be lost. Save an image first if you want to keep it.': 'การปรับบนหน้านี้จะหายไป หากต้องการเก็บไว้ให้บันทึกรูปก่อน',
  'Use your face to build a 3D model?': 'ใช้ใบหน้าของคุณสร้างโมเดล 3D?', 'I agree': 'ยินยอม', 'Not now': 'ไว้ก่อน',
  // ---- Processing ----
  'Loading': 'กำลังโหลด', 'Getting things ready': 'กำลังเตรียมพร้อม', 'Preparing': 'กำลังเตรียม', 'Loading sample': 'กำลังโหลดหน้าตัวอย่าง',
  'Preparing a sample face': 'กำลังเตรียมหน้าตัวอย่าง', 'Reading your photo': 'กำลังอ่านรูปของคุณ', 'Finding your face': 'กำลังค้นหาใบหน้า',
  'Building your face from the photo': 'กำลังสร้างใบหน้าจากรูปถ่าย', 'Building your 3D face': 'กำลังสร้างใบหน้า 3D ของคุณ',
  'Refining profile': 'กำลังปรับเส้นโครงหน้าด้านข้าง',
  'Aligning views': 'กำลังจัดเรียงมุมภาพ', 'Building 3D shape': 'กำลังสร้างรูปทรง 3D', 'Painting skin texture': 'กำลังลงสีผิว', 'Finishing': 'กำลังเก็บรายละเอียด',
  'Everything runs on your device, nothing is uploaded.': 'ทุกอย่างทำงานบนเครื่องของคุณ ไม่มีการอัปโหลด',
  'Natural limits keep every change realistic.': 'ขีดจำกัดธรรมชาติช่วยให้ทุกการปรับดูสมจริง',
  'Tip: tap any part of your 3D face to edit it.': 'เคล็ดลับ: แตะส่วนใดก็ได้บนหน้า 3D เพื่อปรับ',
  'Hold "Compare" anytime to see your original.': 'กดค้าง "เปรียบเทียบ" เพื่อดูหน้าเดิมได้ตลอด',

  // ---- Descriptor words ----
  'Slimmer': 'เรียวขึ้น', 'Broader': 'กว้างขึ้น', 'Shorter': 'สั้นลง', 'Longer': 'ยาวขึ้น', 'Softer': 'นุ่มลง', 'More tapered': 'เรียวขึ้น',
  'More defined': 'ชัดขึ้น', 'Fuller': 'อิ่มขึ้น', 'Narrower': 'แคบลง', 'Wider': 'กว้างขึ้น', 'Sharper': 'คมขึ้น', 'Set back': 'หดเข้า', 'Forward': 'ยื่นออก',
  'Pointier': 'แหลมขึ้น', 'Lower': 'ต่ำลง', 'Higher': 'สูงขึ้น', 'Less projected': 'ยุบลง', 'More projected': 'พุ่งขึ้น', 'Downturned': 'ตกลง', 'Upturned': 'เชิดขึ้น',
  'More refined': 'เล็กเรียวขึ้น', 'Rounder': 'มนขึ้น', 'Smaller': 'เล็กลง', 'Larger': 'โตขึ้น', 'Closer': 'ชิดขึ้น', 'Wider apart': 'ห่างขึ้น', 'Lifted': 'ยกขึ้น',
  'Flatter': 'แบนลง', 'More arched': 'โก่งขึ้น', 'Thinner': 'บางลง', 'Smoother': 'เรียบขึ้น', 'Stronger': 'ชัดขึ้น', 'Less': 'น้อยลง', 'More': 'มากขึ้น',
};
