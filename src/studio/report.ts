/**
 * Consultation summary image (1080 x 1600 PNG): before/after, matching procedures with downtime and
 * price, the proportions that changed, the naturalness score and a medical disclaimer. Meant to be
 * saved or shared with a clinic before a consultation. Browser-only (canvas).
 */
import { ensureCanvasFonts } from '../ui/canvasFonts';
import type { Metric } from '../analysis/metrics';
import { formatPrice, type ProcedureMatch } from '../chom/procedures';

export interface ReportInput {
  before: HTMLCanvasElement | null;
  after: HTMLCanvasElement | null;
  /** Face box in the before/after images (pixels) for cropping; whole image when absent. */
  crop?: { x: number; y: number; w: number; h: number };
  procedures: ProcedureMatch[];
  metricsBefore: Metric[];
  metricsAfter: Metric[];
  naturalness: number;
  th: boolean;
}

const W = 1080, H = 1600;
const ROSE = '#E4BAB5', GOLD = '#ECD2A0', TEXT = '#F4EFEB', DIM = 'rgba(244,239,235,0.68)', BG = '#0F1218', CARD = '#171B24';

/** Every font face buildReport draws with (head() = Mitr 600; body() = Noto Sans Thai 400 and 500). */
export const SHARE_REPORT_FONTS = ['600 46px Mitr', '400 24px "Noto Sans Thai"', '500 22px "Noto Sans Thai"'];

export async function buildReport(r: ReportInput): Promise<Blob> {
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const g = c.getContext('2d')!;
  await ensureCanvasFonts(SHARE_REPORT_FONTS); // a canvas does not wait for fonts (notes 66, 67)
  const head = (size: number) => `600 ${size}px Mitr, 'Noto Sans Thai', system-ui, sans-serif`;
  const body = (size: number, w = 400) => `${w} ${size}px 'Noto Sans Thai', system-ui, sans-serif`;

  g.fillStyle = BG; g.fillRect(0, 0, W, H);
  const grad = g.createRadialGradient(W / 2, 0, 0, W / 2, 0, 900);
  grad.addColorStop(0, 'rgba(192,110,100,0.25)'); grad.addColorStop(1, 'rgba(192,110,100,0)');
  g.fillStyle = grad; g.fillRect(0, 0, W, 700);

  // Header
  g.fillStyle = GOLD; g.font = head(26); g.fillText('CHOM FACE STUDIO', 60, 76);
  g.fillStyle = TEXT; g.font = head(46);
  g.fillText(r.th ? 'สรุปก่อนปรึกษาแพทย์' : 'Consultation summary', 60, 136);
  g.fillStyle = DIM; g.font = body(24);
  g.fillText(new Date().toLocaleDateString(r.th ? 'th-TH' : 'en-GB', { year: 'numeric', month: 'long', day: 'numeric' }), 60, 176);

  // Before / after
  const imgY = 210, imgW = 460, imgH = 580;
  const drawImg = (src: HTMLCanvasElement | null, x: number, label: string) => {
    g.fillStyle = CARD; roundRect(g, x, imgY, imgW, imgH, 24); g.fill();
    if (src) {
      const cr = r.crop ?? { x: 0, y: 0, w: src.width, h: src.height };
      // Cover-fit the crop into the card.
      const s = Math.max(imgW / cr.w, imgH / cr.h);
      const sw = imgW / s, sh = imgH / s;
      const sx = cr.x + (cr.w - sw) / 2, sy = cr.y + (cr.h - sh) / 2;
      g.save(); roundRect(g, x, imgY, imgW, imgH, 24); g.clip();
      g.drawImage(src, sx, sy, sw, sh, x, imgY, imgW, imgH);
      g.restore();
    }
    g.fillStyle = 'rgba(15,18,24,0.7)'; roundRect(g, x + 16, imgY + 16, 140, 46, 23); g.fill();
    g.fillStyle = GOLD; g.font = head(24); g.fillText(label, x + 36, imgY + 48);
  };
  drawImg(r.before, 60, r.th ? 'ก่อน' : 'Before');
  drawImg(r.after, 560, r.th ? 'หลัง' : 'After');

  // Naturalness
  let y = imgY + imgH + 70;
  g.fillStyle = TEXT; g.font = head(30);
  g.fillText(`${r.th ? 'ความเป็นธรรมชาติ' : 'Naturalness'}: ${Math.round(r.naturalness)}/100`, 60, y);

  // Procedures
  y += 60;
  g.fillStyle = ROSE; g.font = head(28); g.fillText(r.th ? 'หัตถการที่เกี่ยวข้อง' : 'Matching procedures', 60, y);
  y += 16;
  const procs = r.procedures.slice(0, 4);
  if (procs.length === 0) { y += 40; g.fillStyle = DIM; g.font = body(24); g.fillText(r.th ? 'ยังไม่มีการปรับ' : 'No edits yet', 60, y); }
  for (const m of procs) {
    y += 64;
    g.fillStyle = CARD; roundRect(g, 60, y - 44, W - 120, 56, 14); g.fill();
    g.fillStyle = TEXT; g.font = head(24); g.fillText(fit(g, r.th ? m.procedure.nameTh : m.procedure.nameEn, 560), 80, y - 8);
    g.fillStyle = GOLD; g.font = body(22, 500);
    const right = `${r.th && !m.procedure.priceMin ? 'ราคาตามการปรึกษา' : formatPrice(m.procedure)} · ${m.procedure.downtimeDays} ${r.th ? 'วัน' : 'd'}`;
    g.fillText(right, W - 80 - g.measureText(right).width, y - 8);
  }

  // Changed proportions
  y += 70;
  g.fillStyle = ROSE; g.font = head(28); g.fillText(r.th ? 'สัดส่วนที่เปลี่ยน' : 'Proportions that changed', 60, y);
  const changed = r.metricsAfter
    .map((m, i) => ({ m, b: r.metricsBefore[i] }))
    .filter(({ m, b }) => Math.abs(m.value - b.value) > (m.unit === '' ? 0.01 : 0.5))
    .slice(0, 4);
  g.font = body(24);
  if (changed.length === 0) { y += 44; g.fillStyle = DIM; g.fillText(r.th ? 'ไม่มีการเปลี่ยนแปลงที่วัดได้' : 'No measurable change', 60, y); }
  for (const { m, b } of changed) {
    y += 44;
    const f = (x: number) => (m.unit === '' ? x.toFixed(2) : m.unit === '°' ? `${Math.round(x)}°` : `${x.toFixed(1)} mm`);
    g.fillStyle = TEXT; g.fillText(fit(g, r.th ? m.th : m.en, 640), 60, y);
    g.fillStyle = GOLD; const t = `${f(b.value)} → ${f(m.value)}`; g.fillText(t, W - 60 - g.measureText(t).width, y);
  }

  // Disclaimer
  g.fillStyle = DIM; g.font = body(20);
  wrap(g, r.th
    ? 'ภาพจำลองเพื่อประกอบการปรึกษาเท่านั้น ไม่ใช่การพยากรณ์ทางการแพทย์ ผลจริงขึ้นกับโครงสร้างใบหน้า เทคนิค และการดูแลหลังทำ ช่วงราคาเป็นค่าประมาณ ไม่รวมการจำลอง: หู คอ แนวผม ผนังกั้นช่องจมูก'
    : 'A visual simulation to support a consultation, not a medical prediction. Real results depend on anatomy, technique and aftercare. Prices are indicative ranges. Not shown: ears, neck, hairline, septoplasty.',
  60, H - 92, W - 120, 28);

  return new Promise((res, rej) => c.toBlob((b) => (b ? res(b) : rej(new Error('report failed'))), 'image/png'));
}

function roundRect(g: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  g.beginPath();
  g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}

function fit(g: CanvasRenderingContext2D, s: string, max: number): string {
  if (g.measureText(s).width <= max) return s;
  let t = s;
  while (t.length > 1 && g.measureText(`${t}…`).width > max) t = t.slice(0, -1);
  return `${t}…`;
}

function wrap(g: CanvasRenderingContext2D, text: string, x: number, y: number, max: number, lh: number): void {
  // Thai has no spaces between words: break by character when needed.
  let line = '';
  for (const ch of text) {
    if (g.measureText(line + ch).width > max) { g.fillText(line, x, y); y += lh; line = ch.trimStart(); }
    else line += ch;
  }
  if (line) g.fillText(line, x, y);
}
