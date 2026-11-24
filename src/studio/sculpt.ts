/**
 * Drag-to-sculpt (mouse): turns a drag on a facial feature into slider changes, like the direct
 * manipulation mode of a character creator. Pure so it can be unit-tested.
 *
 * Screen motion is decomposed into three face-relative directions using the camera yaw:
 *  - outward: away from the face midline on the side that was grabbed (wider / further apart)
 *  - forward: out of the face (+Z), only visible when the face is turned (3/4 or profile)
 *  - up:      screen up
 * Each feature maps those directions to its controls. The edit engine still applies every
 * natural limit, so sculpting can never go further than the sliders.
 */
import type { EditParams, FeatureId } from '../core/types';

/** Drag distance (CSS px) for a full slider range (0 -> 1). */
export const PX_PER_UNIT = 170;

type Axis = 'outward' | 'forward' | 'up';
type Mapping = Partial<Record<Axis, { id: string; sign: 1 | -1 }>>;

/** Distance from the midline (cm) under which a grab counts as "on the midline". */
const MIDLINE_CM = 0.45;

export function sculptMapping(feature: FeatureId, vertex: { x: number; y: number }, chinY: number): Mapping {
  switch (feature) {
    case 'nose':
      return { outward: { id: 'nose.width', sign: 1 }, forward: { id: 'nose.tipProjection', sign: 1 }, up: { id: 'nose.tipRotation', sign: 1 } };
    case 'eyes':
      return { outward: { id: 'eyes.spacing', sign: 1 }, up: { id: 'eyes.height', sign: 1 } };
    case 'brows':
      return { outward: { id: 'brows.tilt', sign: 1 }, up: { id: 'brows.height', sign: 1 } };
    case 'lips':
      return { outward: { id: 'lips.width', sign: 1 }, up: { id: 'lips.position', sign: 1 } };
    case 'jaw':
      // The front of the chin sculpts the chin; the jaw corners sculpt the jaw.
      if (Math.abs(vertex.x) < 2.2 || vertex.y < chinY + 1.5) {
        return { outward: { id: 'chin.width', sign: 1 }, forward: { id: 'chin.projection', sign: 1 }, up: { id: 'chin.length', sign: -1 } };
      }
      return { outward: { id: 'jaw.width', sign: 1 }, up: { id: 'jaw.angle', sign: 1 } };
    case 'face':
      return { outward: { id: 'face.width', sign: 1 }, forward: { id: 'face.cheekbones', sign: 1 } };
    default:
      return {};
  }
}

/**
 * Slider values after dragging `dx, dy` px (screen, y down) from `start`, having grabbed a vertex at
 * canonical position `vertex` (cm, +X = subject's left) with the camera at `yawDeg`.
 */
export function sculptParams(
  start: EditParams,
  feature: FeatureId,
  vertex: { x: number; y: number },
  chinY: number,
  yawDeg: number,
  dx: number,
  dy: number,
): { params: EditParams; touched: string[] } {
  const y = (yawDeg * Math.PI) / 180;
  // Camera right vector in canonical space is (cos y, 0, -sin y): screen-x motion splits into
  // lateral (X) and depth (Z) parts.
  const lateral = dx * Math.cos(y);
  const forwardPx = -dx * Math.sin(y);
  // On the midline there is no "side": dragging toward screen-right (subject's left) widens.
  const side = Math.abs(vertex.x) < MIDLINE_CM ? 1 : Math.sign(vertex.x);
  const amounts: Record<Axis, number> = {
    outward: lateral * side,
    forward: forwardPx,
    up: -dy,
  };
  const map = sculptMapping(feature, vertex, chinY);
  const params: EditParams = { ...start };
  const touched: string[] = [];
  for (const axis of ['outward', 'forward', 'up'] as Axis[]) {
    const m = map[axis];
    if (!m) continue;
    const delta = (amounts[axis] / PX_PER_UNIT) * m.sign;
    if (Math.abs(delta) < 1e-3) continue;
    params[m.id] = clamp((start[m.id] ?? 0) + delta, -1, 1);
    touched.push(m.id);
  }
  return { params, touched };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}
