/**
 * Clinical 3D consultation report (A4 portrait PNG, 1240 x 1754), laid out like a clinic imaging
 * system's consult sheet (VECTRA-style): standard views (front, 3/4, profile with angle overlays, base)
 * as Before / After / Change-map columns, then the full measurement table with before -> after,
 * change, typical range and status, the naturalness score, matching procedures and a disclaimer.
 * Browser-only (canvas).
 */
import { ensureCanvasFonts } from '../ui/canvasFonts';
import { metricStatus, type Metric } from '../analysis/metrics';
import type { ProcedureMatch } from '../chom/procedures';
import type { ViewName } from './featureViews';

export interface ClinicalReportInput {
  tiles: { view: ViewName; label?: string; before: HTMLCanvasElement; after: HTMLCanvasElement; heat: HTMLCanvasElement }[];
  metricsBefore: Metric[];
  metricsAfter: Metric[];
  procedures: ProcedureMatch[];
  naturalness: number;
  th: boolean;
}

const W = 1240, H = 1754, M = 48;
const BG = '#0F1218', CARD = '#171B24', TEXT = '#F4EFEB', DIM = 'rgba(244,239,235,0.62)', GOLD = '#ECD2A0', ROSE = '#E4BAB5';
const OK = '#8FDCB3', WARN = '#F4B26A';

const VIEW_LABEL: Record<ViewName, [string, string]> = {
  front: ['Front', 'ด้านหน้า'], left: ['¾ left', '¾ ซ้าย'], right: ['¾ right', '¾ ขวา'],
  profile: ['Profile left', 'ด้านข้างซ้าย'], profileRight: ['Profile right', 'ด้านข้างขวา'], base: ['Base (below)', 'มุมล่าง'],
};

/** Every font face the report canvas draws with (see head() and body() inside buildClinicalReport). */
export const REPORT_FONTS = ['600 38px Mitr', '400 20px "Noto Sans Thai"', '600 16px "Noto Sans Thai"'];

export async function buildClinicalReport(r: ClinicalReportInput): Promise<Blob> {
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const g = c.getContext('2d')!;
  await ensureCanvasFonts(REPORT_FONTS); // a canvas does not wait for fonts (note 66)
  const head = (s: number) => `600 ${s}px Mitr, 'Noto Sans Thai', system-ui, sans-serif`;
  const body = (s: number, w = 400) => `${w} ${s}px 'Noto Sans Thai', system-ui, sans-serif`;
  const T = (en: string, th: string) => (r.th ? th : en);

  g.fillStyle = BG; g.fillRect(0, 0, W, H);

  // ---- header ----
  g.fillStyle = GOLD; g.font = head(22); g.fillText('CHOM FACE STUDIO', M, 64);
  g.fillStyle = TEXT; g.font = head(38); g.fillText(T('3D consultation report', 'รายงานปรึกษา 3 มิติ'), M, 112);
  g.fillStyle = DIM; g.font = body(20);
  const date = new Date().toLocaleDateString(r.th ? 'th-TH' : 'en-GB', { year: 'numeric', month: 'long', day: 'numeric' });
  g.fillText(date, M, 144);
  const nat = `${T('Naturalness', 'ความเป็นธรรมชาติ')} ${Math.round(r.naturalness)}/100`;
  g.font = head(24); g.fillStyle = r.naturalness >= 75 ? OK : WARN;
  g.fillText(nat, W - M - g.measureText(nat).width, 112);
  const procs = r.procedures.slice(0, 3).map((m) => (r.th ? m.procedure.nameTh : m.procedure.nameEn)).join(' · ');
  if (procs) { g.font = body(19); g.fillStyle = DIM; const t = fit(g, procs, 560); g.fillText(t, W - M - g.measureText(t).width, 144); }

  // ---- view grid ----
  const cols = [T('Before', 'ก่อน'), T('After', 'หลัง'), T('Change map', 'แผนที่การเปลี่ยนแปลง')];
  const gap = 12, labelW = 0;
  const tileW = Math.floor((W - 2 * M - 2 * gap - labelW) / 3);
  const rows = r.tiles.length;
  const gridTop = 186, gridH = 1000;
  const tileH = Math.floor((gridH - (rows - 1) * gap - 30) / Math.max(1, rows));
  g.font = head(18); g.fillStyle = GOLD;
  cols.forEach((t, i) => g.fillText(t, M + labelW + i * (tileW + gap) + 10, gridTop + 18));
  r.tiles.forEach((tile, ri) => {
    const y = gridTop + 30 + ri * (tileH + gap);
    [tile.before, tile.after, tile.heat].forEach((src, ci) => {
      const x = M + labelW + ci * (tileW + gap);
      g.fillStyle = CARD; roundRect(g, x, y, tileW, tileH, 14); g.fill();
      g.save(); roundRect(g, x, y, tileW, tileH, 14); g.clip();
      // Cover-crop the centre of the render (the face) into the tile.
      const s = Math.max(tileW / src.width, tileH / src.height) * 1.35;
      const sw = tileW / s, sh = tileH / s;
      g.drawImage(src, (src.width - sw) / 2, (src.height - sh) / 2 - src.height * 0.02, sw, sh, x, y, tileW, tileH);
      g.restore();
      if (ci === 0) {
        const lab = tile.label ?? VIEW_LABEL[tile.view][r.th ? 1 : 0];
        g.font = body(16, 600);
        const lw = Math.max(150, g.measureText(lab).width + 28);
        g.fillStyle = 'rgba(15,18,24,0.78)'; roundRect(g, x + 10, y + 10, lw, 30, 15); g.fill();
        g.fillStyle = TEXT; g.fillText(lab, x + 22, y + 31);
      }
    });
  });
  // Heat legend under the grid.
  const ly = gridTop + gridH + 8, lx = W - M - 300;
  const grad = g.createLinearGradient(lx, 0, lx + 200, 0);
  grad.addColorStop(0, '#2667d9'); grad.addColorStop(0.5, '#808080'); grad.addColorStop(1, '#f23b2e');
  g.fillStyle = grad; roundRect(g, lx + 50, ly, 200, 10, 5); g.fill();
  g.fillStyle = DIM; g.font = body(15); g.fillText('−4 mm', lx, ly + 10); g.fillText('+4 mm', lx + 258, ly + 10);

  // ---- measurement table ----
  let y = gridTop + gridH + 56;
  g.fillStyle = ROSE; g.font = head(24); g.fillText(T('Measurements', 'การวัดสัดส่วน'), M, y);
  y += 14;
  const colX = [M, M + 470, M + 620, M + 770, M + 905];
  g.font = body(15, 600); g.fillStyle = DIM;
  y += 26;
  [T('Measure', 'รายการ'), T('Before', 'ก่อน'), T('After', 'หลัง'), T('Change', 'เปลี่ยน'), T('Typical', 'ช่วงทั่วไป')].forEach((t, i) => g.fillText(t, colX[i], y));
  const fmt = (m: Metric, v: number) => (m.unit === '' ? v.toFixed(2) : m.unit === '°' ? `${Math.round(v)}°` : `${v.toFixed(1)} mm`);
  r.metricsAfter.forEach((m, i) => {
    const b = r.metricsBefore[i];
    y += 40;
    g.fillStyle = i % 2 ? 'rgba(255,255,255,0.025)' : 'rgba(255,255,255,0.05)';
    g.fillRect(M - 10, y - 27, W - 2 * M + 20, 38);
    g.fillStyle = TEXT; g.font = body(18);
    g.fillText(fit(g, `${r.th ? m.th : m.en}${m.approx ? ' *' : ''}`, 450), colX[0], y);
    g.fillStyle = DIM; g.fillText(fmt(m, b.value), colX[1], y);
    const st = metricStatus(m);
    g.fillStyle = st === 'in' ? OK : WARN; g.font = body(18, 600); g.fillText(fmt(m, m.value), colX[2], y);
    const d = m.value - b.value;
    g.font = body(18); g.fillStyle = Math.abs(d) < (m.unit === '' ? 0.005 : 0.3) ? DIM : TEXT;
    g.fillText(Math.abs(d) < (m.unit === '' ? 0.005 : 0.3) ? '—' : `${d > 0 ? '+' : ''}${m.unit === '' ? d.toFixed(2) : m.unit === '°' ? `${Math.round(d)}°` : `${d.toFixed(1)} mm`}`, colX[3], y);
    g.fillStyle = DIM;
    g.fillText(`${fmt(m, m.range[0])} – ${fmt(m, m.range[1])}`, colX[4], y);
  });

  // ---- footnote / disclaimer ----
  g.fillStyle = DIM; g.font = body(15);
  wrap(g, T(
    '* Estimated from a 468-point face mesh and photos (not a clinical 3D scanner; the face tracker reports almost the same nose depth for everyone, so profile values such as nose projection and the nose–lip angle are indicative, not measured); typical ranges vary by ethnicity and sex and are guidance, not targets. This is a visual simulation to support a consultation, not a medical prediction: real results depend on anatomy, technique and healing. Not shown by this simulation: ear, neck and hairline procedures, and septoplasty.',
    '* ค่าประมาณจากโครงหน้า 468 จุดและภาพถ่าย (ไม่ใช่เครื่องสแกน 3 มิติทางคลินิก ตัวติดตามใบหน้ารายงานความลึกของจมูกเกือบเท่ากันทุกคน ค่าด้านข้างเช่นความยื่นของจมูกและมุมจมูก–ปากจึงเป็นเพียงข้อบ่งชี้ ไม่ใช่ค่าที่วัดได้) ช่วงทั่วไปแตกต่างตามเชื้อชาติและเพศ ใช้เป็นแนวทาง ไม่ใช่เป้าหมาย ภาพนี้เป็นการจำลองเพื่อประกอบการปรึกษา ไม่ใช่การพยากรณ์ทางการแพทย์ ผลจริงขึ้นกับโครงสร้างใบหน้า เทคนิค และการฟื้นตัว การจำลองนี้ไม่รวม: การผ่าตัดหู คอ แนวผม และการผ่าตัดผนังกั้นช่องจมูก'),
  M, H - 76, W - 2 * M, 24);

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
  let line = '';
  for (const ch of text) {
    if (g.measureText(line + ch).width > max) { g.fillText(line, x, y); y += lh; line = ch.trimStart(); }
    else line += ch;
  }
  if (line) g.fillText(line, x, y);
}
