/**
 * Virtual accessories for the live mirror (glasses, sunglasses, a cap, a face mask), drawn on a transparent 2D canvas above the picture.
 * Everything is anchored to tracked landmarks (eye corners, temples, forehead, jaw line), not to a guessed pose, so the pieces follow
 * turns, tilts, distance and a speaking mouth. Pure drawing code: it takes a context, landmarks (normalised x, y, z triples) and the size.
 */
export type AccessoryKind = 'none' | 'glasses' | 'sunglasses' | 'cap' | 'mask';
export const ACCESSORIES: readonly AccessoryKind[] = ['none', 'glasses', 'sunglasses', 'cap', 'mask'];

type P = [number, number];
const pt = (lm: ArrayLike<number>, i: number, w: number, h: number): P => [lm[i * 3] * w, lm[i * 3 + 1] * h];
const mid = (a: P, b: P): P => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const dist = (a: P, b: P) => Math.hypot(a[0] - b[0], a[1] - b[1]);

// Eye corners (subject right eye 33/133, subject left eye 362/263), temples 127 / 356, forehead 10, chin 152, nose bridge 168, nose tip 1.
const LOWER_JAW = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454];

/** Head roll in radians from the line through the outer eye corners. */
export function rollOf(lm: ArrayLike<number>, w: number, h: number): number {
  const a = pt(lm, 33, w, h), b = pt(lm, 263, w, h);
  return Math.atan2(b[1] - a[1], b[0] - a[0]);
}

function lens(ctx: CanvasRenderingContext2D, c: P, ew: number, roll: number, tint: boolean): void {
  const lw = ew * 1.75, lh = lw * 0.78, r = lh * 0.38;
  ctx.save();
  ctx.translate(c[0], c[1]); ctx.rotate(roll);
  ctx.beginPath(); ctx.roundRect(-lw / 2, -lh / 2, lw, lh, r);
  if (tint) {
    const g = ctx.createLinearGradient(0, -lh / 2, 0, lh / 2);
    g.addColorStop(0, 'rgba(18,20,26,0.88)'); g.addColorStop(1, 'rgba(40,44,54,0.78)');
    ctx.fillStyle = g; ctx.fill();
    ctx.beginPath(); ctx.moveTo(-lw * 0.3, -lh * 0.3); ctx.lineTo(-lw * 0.05, -lh * 0.3); ctx.lineTo(-lw * 0.25, lh * 0.15); ctx.lineTo(-lw * 0.42, lh * 0.15); ctx.closePath();
    ctx.fillStyle = 'rgba(255,255,255,0.12)'; ctx.fill();
  } else { ctx.fillStyle = 'rgba(200,225,255,0.07)'; ctx.fill(); }
  ctx.beginPath(); ctx.roundRect(-lw / 2, -lh / 2, lw, lh, r);
  ctx.lineWidth = Math.max(2, ew * 0.085); ctx.strokeStyle = tint ? '#0d0f13' : '#2a2320'; ctx.stroke();
  ctx.restore();
}

function drawGlasses(ctx: CanvasRenderingContext2D, lm: ArrayLike<number>, w: number, h: number, tint: boolean): void {
  const eyeR = mid(pt(lm, 33, w, h), pt(lm, 133, w, h)), eyeL = mid(pt(lm, 362, w, h), pt(lm, 263, w, h));
  const ew = (dist(pt(lm, 33, w, h), pt(lm, 133, w, h)) + dist(pt(lm, 362, w, h), pt(lm, 263, w, h))) / 2;
  const roll = rollOf(lm, w, h);
  // Lenses sit slightly above the eye centres (the eye is in the lower half of a lens).
  const up: P = [Math.sin(roll) * ew * 0.08, -Math.cos(roll) * ew * 0.08];
  const cR: P = [eyeR[0] + up[0], eyeR[1] + up[1]], cL: P = [eyeL[0] + up[0], eyeL[1] + up[1]];
  const lw = ew * 1.75, half: P = [Math.cos(roll) * lw * 0.5, Math.sin(roll) * lw * 0.5];
  ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  const frame = tint ? '#0d0f13' : '#2a2320';
  ctx.strokeStyle = frame; ctx.lineWidth = Math.max(2, ew * 0.07);
  // Temples: from the outer lens edge back to the temple landmarks.
  const tR = pt(lm, 127, w, h), tL = pt(lm, 356, w, h);
  ctx.beginPath(); ctx.moveTo(cR[0] - half[0], cR[1] - half[1]); ctx.lineTo(tR[0], tR[1]); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cL[0] + half[0], cL[1] + half[1]); ctx.lineTo(tL[0], tL[1]); ctx.stroke();
  // Bridge between the inner lens edges.
  ctx.beginPath(); ctx.moveTo(cR[0] + half[0], cR[1] + half[1]);
  ctx.quadraticCurveTo((cR[0] + cL[0]) / 2, (cR[1] + cL[1]) / 2 - ew * 0.12, cL[0] - half[0], cL[1] - half[1]); ctx.stroke();
  lens(ctx, cR, ew, roll, tint); lens(ctx, cL, ew, roll, tint);
}

function drawCap(ctx: CanvasRenderingContext2D, lm: ArrayLike<number>, w: number, h: number): void {
  const top = pt(lm, 10, w, h), tR = pt(lm, 127, w, h), tL = pt(lm, 356, w, h), chin = pt(lm, 152, w, h);
  const roll = rollOf(lm, w, h);
  const fw = dist(tR, tL), fh = dist(top, chin);
  ctx.save();
  ctx.translate(top[0], top[1] + fh * 0.1); ctx.rotate(roll); // sits over the hairline, not floating above it
  const bandW = fw * 1.15, bandH = fh * 0.1, crownH = fh * 0.5, base = bandH * 0.35;
  const g = ctx.createLinearGradient(0, -crownH, 0, base);
  g.addColorStop(0, '#3a4a6b'); g.addColorStop(1, '#27324a');
  ctx.beginPath();
  ctx.moveTo(-bandW / 2, base);
  ctx.bezierCurveTo(-bandW / 2, -crownH * 1.25, bandW / 2, -crownH * 1.25, bandW / 2, base);
  ctx.closePath(); ctx.fillStyle = g; ctx.fill();
  // Fold-up cuff with ribbing.
  ctx.beginPath(); ctx.roundRect(-bandW / 2 - fw * 0.01, base - bandH * 0.9, bandW + fw * 0.02, bandH * 1.5, bandH * 0.5);
  ctx.fillStyle = '#1f283b'; ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.08)'; ctx.lineWidth = Math.max(1, fw * 0.006);
  for (let i = -4; i <= 4; i++) { ctx.beginPath(); ctx.moveTo(i * bandW * 0.11, base - bandH * 0.85); ctx.lineTo(i * bandW * 0.11, base + bandH * 0.55); ctx.stroke(); }
  ctx.restore();
}

function drawMask(ctx: CanvasRenderingContext2D, lm: ArrayLike<number>, w: number, h: number): void {
  const jaw = LOWER_JAW.map((i) => pt(lm, i, w, h));
  const first = jaw[0], last = jaw[jaw.length - 1];
  const bridge = pt(lm, 168, w, h), nR = pt(lm, 123, w, h), nL = pt(lm, 352, w, h), chin = pt(lm, 152, w, h);
  const top: P = [bridge[0], bridge[1] + dist(bridge, pt(lm, 1, w, h)) * 0.1];
  const fw = dist(first, last);
  const g = ctx.createLinearGradient(0, bridge[1], 0, chin[1]);
  g.addColorStop(0, '#cfe6f2'); g.addColorStop(1, '#b4d3e6');
  const startR: P = [first[0], first[1] - (first[1] - nR[1]) * 0.15], startL: P = [last[0], last[1] - (last[1] - nL[1]) * 0.15];
  ctx.beginPath();
  ctx.moveTo(startR[0], startR[1]);
  ctx.quadraticCurveTo(nR[0], nR[1], top[0], top[1]);
  ctx.quadraticCurveTo(nL[0], nL[1], startL[0], startL[1]);
  for (let i = jaw.length - 1; i >= 0; i--) ctx.lineTo(jaw[i][0], jaw[i][1]);
  ctx.closePath();
  ctx.fillStyle = g; ctx.fill();
  ctx.lineWidth = Math.max(1.5, fw * 0.008); ctx.strokeStyle = 'rgba(90,130,160,0.8)'; ctx.stroke();
  // Pleats: curves across the mask at fixed fractions of its height.
  ctx.save(); ctx.clip();
  ctx.strokeStyle = 'rgba(120,160,190,0.55)'; ctx.lineWidth = Math.max(1, fw * 0.006);
  for (const k of [0.3, 0.5, 0.7]) {
    ctx.beginPath();
    ctx.moveTo(startR[0], startR[1] + (first[1] - startR[1]) * 0 + (chin[1] - startR[1]) * k * 0.5);
    ctx.quadraticCurveTo(top[0], top[1] + (chin[1] - top[1]) * k * 1.1, startL[0], startL[1] + (chin[1] - startL[1]) * k * 0.5);
    ctx.stroke();
  }
  ctx.restore();
  // Ear loops.
  ctx.strokeStyle = 'rgba(235,245,250,0.85)'; ctx.lineWidth = Math.max(1.5, fw * 0.007);
  const eR = pt(lm, 234, w, h), eL = pt(lm, 454, w, h), lift = (chin[1] - nR[1]) * 0.12;
  ctx.beginPath(); ctx.moveTo(startR[0], startR[1]); ctx.lineTo(eR[0] - fw * 0.04, eR[1] - lift); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(startL[0], startL[1]); ctx.lineTo(eL[0] + fw * 0.04, eL[1] - lift); ctx.stroke();
}

/** Clears the overlay and draws `kind` on the tracked face (landmarks null = nothing drawn). */
export function drawAccessory(ctx: CanvasRenderingContext2D, kind: AccessoryKind, lm: ArrayLike<number> | null, w: number, h: number): void {
  ctx.clearRect(0, 0, w, h);
  if (kind === 'none' || !lm || lm.length < 468 * 3) return;
  if (kind === 'glasses') drawGlasses(ctx, lm, w, h, false);
  else if (kind === 'sunglasses') drawGlasses(ctx, lm, w, h, true);
  else if (kind === 'cap') drawCap(ctx, lm, w, h);
  else if (kind === 'mask') drawMask(ctx, lm, w, h);
}
