/**
 * Proportion guides drawn over the (edited) photo, as consultants mark them: facial thirds,
 * vertical fifths through the eye corners, nose width against the inner eye corners, and mouth
 * width. Coordinates are photo pixels of the edited face (PhotoRenderer.projectEdited), so the
 * guides follow every edit. The SVG uses the same contain-fit as the photo canvases.
 */
import { LM } from '../core/landmarks';
import { getLang } from '../i18n';

/** `thirdsRatio`: middle ÷ lower third as measured on the 3D face (same value as the Analysis tab). */
export function GuidesOverlay({ px, width, height, thirdsRatio }: { px: Float64Array; width: number; height: number; thirdsRatio: number }) {
  const th = getLang() === 'th';
  const P = (i: number) => ({ x: px[i * 2], y: px[i * 2 + 1] });
  const left = P(234), right = P(454);
  const x0 = Math.min(left.x, right.x) - 0.05 * Math.abs(right.x - left.x);
  const x1 = Math.max(left.x, right.x) + 0.05 * Math.abs(right.x - left.x);
  const gl = P(LM.glabella), sn = P(LM.subnasale), me = P(LM.chin);
  const sw = Math.max(1.5, width / 500);
  const fs = Math.max(12, width / 45);
  const thirds = [gl.y, sn.y, me.y];
  const midH = sn.y - gl.y;
  const fifthsX = [P(LM.eyeOuterRight).x, P(LM.eyeInnerRight).x, P(LM.eyeInnerLeft).x, P(LM.eyeOuterLeft).x];
  const yTopF = gl.y - 0.15 * midH, yBotF = me.y;
  const alarR = P(LM.alaRight), alarL = P(LM.alaLeft), mR = P(LM.mouthCornerRight), mL = P(LM.mouthCornerLeft);
  return (
    <svg className="guides" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="xMidYMid meet" aria-hidden="true">
      {/* Facial thirds */}
      {thirds.map((y, i) => <line key={i} x1={x0} x2={x1} y1={y} y2={y} className="g-third" strokeWidth={sw} />)}
      <text x={x1 + fs * 0.4} y={(gl.y + sn.y) / 2} className="g-label" fontSize={fs}>{thirdsRatio.toFixed(2)}</text>
      <text x={x1 + fs * 0.4} y={(sn.y + me.y) / 2} className="g-label" fontSize={fs}>1.00</text>
      {/* Vertical fifths through the eye corners */}
      {fifthsX.map((x, i) => <line key={i} x1={x} x2={x} y1={yTopF} y2={yBotF} className="g-fifth" strokeWidth={sw * 0.8} />)}
      {/* Nose width vs inner eye corners */}
      <line x1={alarR.x} x2={alarL.x} y1={alarR.y} y2={alarL.y} className="g-nose" strokeWidth={sw * 1.4} />
      {[alarR, alarL].map((p, i) => <circle key={i} cx={p.x} cy={p.y} r={sw * 2.2} className="g-dot" />)}
      {/* Mouth width */}
      <line x1={mR.x} x2={mL.x} y1={mR.y} y2={mL.y} className="g-mouth" strokeWidth={sw * 1.4} />
      {[mR, mL].map((p, i) => <circle key={i} cx={p.x} cy={p.y} r={sw * 2.2} className="g-dot" />)}
      <text x={x0} y={yTopF - fs * 0.6} className="g-legend" fontSize={fs * 0.85}>
        {th ? 'เส้นแนวสัดส่วน: 3 ส่วนแนวนอน · 5 ส่วนแนวตั้ง · จมูก · ปาก' : 'Guides: thirds · fifths · nose · mouth'}
      </text>
    </svg>
  );
}
