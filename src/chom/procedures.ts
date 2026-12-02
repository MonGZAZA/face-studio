/**
 * Links edits to real CHOM procedures.
 *
 * Procedure ids, names, price ranges and downtime mirror apps/web/src/data/catalog.ts (and the
 * `procedures` table), so the platform can join on `id` when the studio is embedded. Prices are
 * the catalogue's indicative ranges in THB, not quotes.
 */
import type { EditParams, SkinParams } from '../core/types';

export interface Procedure {
  id: string;
  nameEn: string;
  nameTh: string;
  category: 'rhinoplasty' | 'double_eyelid' | 'chin_jaw' | 'lips' | 'filler_botox' | 'skin_laser';
  /** Indicative THB range from the CHOM catalogue; absent = not in the catalogue yet (price on consultation). */
  priceMin?: number;
  priceMax?: number;
  /** Typical downtime in days (approximate, for orientation only). */
  downtimeDays: number;
  /** True when the website has a dedicated page (exact alias) for this procedure, so its price range applies. */
  inCatalog: boolean;
}

export const PROCEDURES: Record<string, Procedure> = {
  'rhino-open': { id: 'rhino-open', nameEn: 'Open rhinoplasty (cartilage)', nameTh: 'เสริมจมูก Open Recon กระดูกอ่อน', category: 'rhinoplasty', priceMin: 45000, priceMax: 180000, downtimeDays: 7, inCatalog: true },
  'eye-subbrow': { id: 'eye-subbrow', nameEn: 'Double eyelid (hidden incision)', nameTh: 'ตาสองชั้น กรีดซ่อนแผลใต้คิ้ว', category: 'double_eyelid', priceMin: 18900, priceMax: 65000, downtimeDays: 5, inCatalog: true },
  'chin-implant': { id: 'chin-implant', nameEn: 'Chin augmentation', nameTh: 'เสริมคาง แผลในปาก', category: 'chin_jaw', priceMin: 22000, priceMax: 55000, downtimeDays: 7, inCatalog: true },
  'lip-contour': { id: 'lip-contour', nameEn: 'Lip contouring & lip filler', nameTh: 'ปากกระจับและฟิลเลอร์ปาก', category: 'lips', priceMin: 12900, priceMax: 35000, downtimeDays: 3, inCatalog: true },
  'filler-contour': { id: 'filler-contour', nameEn: 'Facial contour filler', nameTh: 'ฟิลเลอร์ปรับรูปหน้า', category: 'filler_botox', priceMin: 14000, priceMax: 70000, downtimeDays: 1, inCatalog: true },
  'hifu-lift': { id: 'hifu-lift', nameEn: 'Ultherapy / HIFU lifting', nameTh: 'Ultherapy / HIFU ยกกระชับ', category: 'skin_laser', priceMin: 9900, priceMax: 49000, downtimeDays: 0, inCatalog: true },
  // Prices for these come from the CHOM web catalog (apps/web/src/data/procedures, via the studio->web alias
  // table in docs/face-studio-integration.md). Entries still marked inCatalog: false only have a "closest" page
  // on the website, so they keep "price on consultation" rather than borrowing another procedure's price.
  'alar-reduction': { id: 'alar-reduction', nameEn: 'Alar base reduction', nameTh: 'ตัดปีกจมูก', category: 'rhinoplasty', priceMin: 15000, priceMax: 40000, downtimeDays: 7, inCatalog: true },
  'hump-reduction': { id: 'hump-reduction', nameEn: 'Dorsal hump reduction / osteotomy', nameTh: 'ลดโหนกสันจมูก / ตัดกระดูกจมูก', category: 'rhinoplasty', downtimeDays: 7, inCatalog: false },
  'epicanthoplasty': { id: 'epicanthoplasty', nameEn: 'Epicanthoplasty (inner corner)', nameTh: 'เปิดหัวตา', category: 'double_eyelid', priceMin: 15000, priceMax: 40000, downtimeDays: 7, inCatalog: true },
  'lateral-canthoplasty': { id: 'lateral-canthoplasty', nameEn: 'Lateral canthoplasty (outer corner)', nameTh: 'เปิดหางตา', category: 'double_eyelid', downtimeDays: 7, inCatalog: false },
  'ptosis-correction': { id: 'ptosis-correction', nameEn: 'Ptosis correction', nameTh: 'แก้ไขกล้ามเนื้อตาอ่อนแรง', category: 'double_eyelid', priceMin: 35000, priceMax: 90000, downtimeDays: 14, inCatalog: true },
  'tear-trough': { id: 'tear-trough', nameEn: 'Tear-trough filler / lower blepharoplasty', nameTh: 'ฟิลเลอร์ใต้ตา / ผ่าตัดถุงใต้ตา', category: 'filler_botox', priceMin: 10000, priceMax: 30000, downtimeDays: 2, inCatalog: true },
  'brow-lift': { id: 'brow-lift', nameEn: 'Brow lift', nameTh: 'ยกคิ้ว', category: 'skin_laser', priceMin: 70000, priceMax: 200000, downtimeDays: 14, inCatalog: true },
  'forehead-aug': { id: 'forehead-aug', nameEn: 'Forehead augmentation (filler / fat / implant)', nameTh: 'เสริมหน้าผาก', category: 'filler_botox', downtimeDays: 2, inCatalog: false },
  'facelift': { id: 'facelift', nameEn: 'Facelift / jowl lift', nameTh: 'ดึงหน้า / ร้อยไหมยกกระชับ', category: 'skin_laser', priceMin: 150000, priceMax: 500000, downtimeDays: 21, inCatalog: true },
  'jaw-reduction': { id: 'jaw-reduction', nameEn: 'Mandibular angle reduction', nameTh: 'ตัดกราม / เหลากราม', category: 'chin_jaw', priceMin: 150000, priceMax: 350000, downtimeDays: 21, inCatalog: true },
  'masseter-botox': { id: 'masseter-botox', nameEn: 'Masseter botox (jaw slimming)', nameTh: 'โบท็อกซ์กราม', category: 'filler_botox', priceMin: 4000, priceMax: 20000, downtimeDays: 0, inCatalog: true },
  'cheekbone-reduction': { id: 'cheekbone-reduction', nameEn: 'Cheekbone (zygoma) reduction', nameTh: 'ลดโหนกแก้ม', category: 'chin_jaw', priceMin: 150000, priceMax: 300000, downtimeDays: 21, inCatalog: true },
  'buccal-fat': { id: 'buccal-fat', nameEn: 'Buccal fat removal', nameTh: 'ดูดไขมันกระพุ้งแก้ม', category: 'chin_jaw', priceMin: 15000, priceMax: 40000, downtimeDays: 7, inCatalog: true },
  'lip-lift': { id: 'lip-lift', nameEn: 'Lip lift', nameTh: 'ยกริมฝีปาก', category: 'lips', priceMin: 25000, priceMax: 60000, downtimeDays: 7, inCatalog: true },
  'asymmetry-correction': { id: 'asymmetry-correction', nameEn: 'Facial asymmetry correction (filler, botox or bone surgery)', nameTh: 'แก้หน้าเบี้ยว / ปรับสมดุลใบหน้า', category: 'filler_botox', downtimeDays: 1, inCatalog: false },
  'dimpleplasty': { id: 'dimpleplasty', nameEn: 'Dimpleplasty', nameTh: 'ทำลักยิ้ม', category: 'lips', downtimeDays: 3, inCatalog: false },
  'botox-wrinkles': { id: 'botox-wrinkles', nameEn: 'Botox for wrinkles (forehead, frown lines, crow\'s feet)', nameTh: 'โบท็อกซ์ลดริ้วรอย', category: 'filler_botox', priceMin: 3000, priceMax: 15000, downtimeDays: 0, inCatalog: true },
  'pigment-laser': { id: 'pigment-laser', nameEn: 'Melasma & dark-spot treatment (laser, peels, topicals)', nameTh: 'รักษาฝ้า กระ จุดด่างดำ', category: 'skin_laser', downtimeDays: 1, inCatalog: false },
};

/** Which procedures can produce each control's change (first = most typical). */
export const CONTROL_PROCEDURES: Record<string, string[]> = {
  'nose.bridge': ['rhino-open', 'filler-contour'],
  'nose.width': ['alar-reduction', 'rhino-open'],
  'nose.radix': ['rhino-open', 'filler-contour'],
  'nose.hump': ['hump-reduction', 'rhino-open'],
  'nose.bridgeWidth': ['hump-reduction', 'rhino-open'],
  'nose.tipProjection': ['rhino-open'],
  'nose.tipRotation': ['rhino-open'],
  'nose.tipSize': ['rhino-open'],
  'nose.length': ['rhino-open'],
  'nose.bridgeLower': ['rhino-open', 'hump-reduction'],
  'nose.supratip': ['rhino-open'],
  'nose.tipWidth': ['rhino-open'],
  'nose.tipDefinition': ['rhino-open'],
  'nose.columella': ['rhino-open'],
  'nose.nostrilFlare': ['alar-reduction'],
  'eyes.size': ['eye-subbrow'],
  'eyes.tilt': ['eye-subbrow'],
  'eyes.height': ['eye-subbrow'],
  'eyes.spacing': [],
  'eyes.crease': ['eye-subbrow'],
  'eyes.opening': ['ptosis-correction', 'eye-subbrow'],
  'eyes.innerCorner': ['epicanthoplasty'],
  'eyes.outerCorner': ['lateral-canthoplasty'],
  'eyes.underEye': ['tear-trough'],
  'brows.height': ['brow-lift', 'hifu-lift'],
  'brows.tilt': ['brow-lift', 'hifu-lift'],
  'lips.upper': ['lip-contour'],
  'lips.lower': ['lip-contour'],
  'lips.corners': ['lip-contour'],
  'lips.width': [],
  'lips.position': [],
  'lips.philtrum': ['lip-lift'],
  'lips.cupidBow': ['lip-contour'],
  'chin.projection': ['chin-implant', 'filler-contour'],
  'chin.length': ['chin-implant', 'filler-contour'],
  'chin.width': ['chin-implant'],
  'jaw.width': ['jaw-reduction', 'masseter-botox', 'filler-contour'],
  'jaw.angle': ['jaw-reduction', 'filler-contour'],
  'face.vline': ['filler-contour', 'hifu-lift'],
  'face.width': ['filler-contour'],
  'face.length': ['chin-implant'],
  'face.cheekbones': ['cheekbone-reduction', 'filler-contour'],
  'face.cheekFullness': ['buccal-fat', 'filler-contour'],
  'face.forehead': ['forehead-aug'],
  'face.temples': ['filler-contour'],
  'face.midface': ['filler-contour'],
  'face.nasolabial': ['filler-contour'],
  'face.jowls': ['facelift', 'hifu-lift'],
  'face.symmetry': ['asymmetry-correction'],
  'lips.dimples': ['dimpleplasty'],
};

export interface ProcedureMatch { procedure: Procedure; controls: string[]; strength: number }

/**
 * Procedures relevant to the current edits, strongest first. Edits under `minValue` are ignored,
 * and controls no common procedure can achieve (e.g. eye spacing) are reported separately.
 */
export function matchProcedures(params: EditParams, skin?: SkinParams, minValue = 0.12): { matches: ProcedureMatch[]; notAchievable: string[] } {
  const byId = new Map<string, ProcedureMatch>();
  const notAchievable: string[] = [];
  for (const [id, v] of Object.entries(params)) {
    if (Math.abs(v) < minValue) continue;
    if ((id === 'eyes.crease' || id === 'lips.dimples' || id === 'face.symmetry') && v <= 0) continue; // one-sided: negative = nothing
    const procs = CONTROL_PROCEDURES[id];
    if (!procs) continue;
    if (procs.length === 0) { notAchievable.push(id); continue; }
    procs.forEach((pid, rank) => {
      const p = PROCEDURES[pid];
      if (!p) return;
      const m = byId.get(pid) ?? { procedure: p, controls: [], strength: 0 };
      m.controls.push(id);
      m.strength += Math.abs(v) * (rank === 0 ? 1 : 0.5);
      byId.set(pid, m);
    });
  }
  const addSkin = (pid: string, strength: number) => {
    const p = PROCEDURES[pid];
    const m = byId.get(pid) ?? { procedure: p, controls: [], strength: 0 };
    m.controls.push('skin');
    m.strength += strength;
    byId.set(pid, m);
  };
  if (skin && (skin.wrinkles ?? 0) > 0.2) addSkin('botox-wrinkles', 0.3 * (skin.wrinkles ?? 0));
  if (skin && (skin.pigment ?? 0) > 0.2) addSkin('pigment-laser', 0.3 * (skin.pigment ?? 0));
  if (skin && (skin.smooth > 0.3 || skin.evenTone > 0.3)) {
    const p = PROCEDURES['hifu-lift'];
    const m = byId.get(p.id) ?? { procedure: p, controls: [], strength: 0 };
    m.controls.push('skin');
    m.strength += 0.2;
    byId.set(p.id, m);
  }
  return { matches: [...byId.values()].sort((a, b) => b.strength - a.strength), notAchievable };
}

export function formatBaht(n: number): string {
  return `฿${n.toLocaleString('en-US')}`;
}

/** "฿45,000–฿180,000", or "Price on consultation" when the catalogue has no range yet. */
export function formatPrice(p: Procedure): string {
  return p.priceMin != null && p.priceMax != null ? `${formatBaht(p.priceMin)}–${formatBaht(p.priceMax)}` : 'Price on consultation';
}

/**
 * Procedures the editor deliberately cannot show, with the reason (see README "Procedure coverage").
 * Scars and moles are handled by the healing brush instead.
 */
export const NOT_SIMULATED: { name: string; reason: string }[] = [
  { name: 'Otoplasty (ear pinning)', reason: 'ears are not part of the face scan' },
  { name: 'Neck lift / chin liposuction', reason: 'the neck is not scanned' },
  { name: 'Hairline lowering / hair transplant', reason: 'hair is not modelled' },
  { name: 'Septoplasty', reason: 'functional (breathing), no visible change' },
];
