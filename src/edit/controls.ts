/**
 * Control catalogue, feature grouping and presets for the CAS-style shape editor.
 *
 * Every control has value range [-1, 1]. `rangeLabel` is the physical change at |value| = 1 for an
 * average-sized adult face (it scales with the person's own IPD). Natural mode applies a soft knee
 * above ~0.65, so the full physical range is only reachable in "free" (non-natural) mode.
 */
import type { ControlDef, FeatureId, Preset } from '../core/types';

export interface ControlSpec extends ControlDef {
  /** Weight of this control in the naturalness energy (higher = more visually sensitive). */
  sensitivity: number;
}

const c = (
  id: string,
  feature: FeatureId,
  label: string,
  hint: string,
  rangeLabel: string,
  softLimit = 0.6,
  sensitivity = 1,
  textureOnly = false,
  positiveOnly = textureOnly,
): ControlSpec => ({
  id, feature, label, hint, rangeLabel, softLimit, sensitivity,
  ...(textureOnly ? { textureOnly } : {}),
  ...(positiveOnly ? { positiveOnly } : {}),
});

const g = (group: string, spec: ControlSpec): ControlSpec => ({ ...spec, group });

/** Controls listed under "More" in their feature panel; the rest are the essentials shown first. */
const ADVANCED = new Set<string>([
  'eyes.height',
  'eyes.innerCorner',
  'eyes.outerCorner',
  'eyes.spacing',
  'eyes.underEye',
  'face.cheekFullness',
  'face.forehead',
  'face.jowls',
  'face.length',
  'face.midface',
  'face.nasolabial',
  'face.temples',
  'lips.cupidBow',
  'lips.dimples',
  'lips.philtrum',
  'lips.position',
]);

const CONTROL_LIST: ControlSpec[] = [
  // ---- Face shape (cheeks belong here) -------------------------------------------------------
  c('face.width', 'face', 'Width', 'Slimmer or broader face from cheeks to jaw', '±3 mm per side', 0.6, 1.0),
  c('face.length', 'face', 'Lower face', 'Shorter or longer lower third (nose to chin)', '±5 mm', 0.55, 1.1),
  c('face.vline', 'face', 'V-line', 'Taper the jawline toward the chin for a V-shaped face', '±4 mm per side', 0.65, 0.85),
  c('face.cheekbones', 'face', 'Cheekbones', 'Softer or more defined cheekbones', '±2.5 mm', 0.6, 0.9),
  c('face.cheekFullness', 'face', 'Cheek fullness', 'Slimmer (buccal) or fuller lower cheeks', '±2 mm', 0.6, 0.9),
  c('face.forehead', 'face', 'Forehead', 'Flatter or rounder, fuller forehead (augmentation)', '±3 mm', 0.6, 0.85),
  c('face.temples', 'face', 'Temples', 'Hollower or fuller temples (filler)', '±2.5 mm', 0.6, 0.8),
  c('face.midface', 'face', 'Apple cheeks', 'Flatter or fuller mid-cheek volume under the eyes', '±2.5 mm', 0.6, 0.9),
  c('face.nasolabial', 'face', 'Smile lines', 'Deeper or softer nasolabial folds (filler)', '±1.5 mm', 0.6, 0.8),
  c('face.jowls', 'face', 'Jowl lift', 'Heavier or lifted jowls along the jawline (face lift)', '±2.5 mm', 0.6, 0.9),
  c('face.symmetry', 'face', 'Symmetry', 'Balance the left and right sides of your face (asymmetry correction)', '0-100% toward balanced', 0.75, 0.6, false, true),
  // ---- Jaw & chin ------------------------------------------------------------------------------
  g('Jaw', c('jaw.width', 'jaw', 'Jaw width', 'Narrow or widen the jaw angles', '±4 mm per side', 0.6, 0.95)),
  g('Jaw', c('jaw.angle', 'jaw', 'Jaw angle', 'Sharper or softer, rounder jaw corners', '±3 mm', 0.65, 0.8)),
  g('Chin', c('chin.projection', 'jaw', 'Chin forward', 'Move the chin forward or back in profile', '±6 mm', 0.6, 1.0)),
  g('Chin', c('chin.length', 'jaw', 'Chin length', 'Shorter or longer chin', '±4 mm', 0.6, 1.0)),
  g('Chin', c('chin.width', 'jaw', 'Chin width', 'Pointier or broader chin', '±2 mm per side', 0.6, 0.9)),
  // ---- Nose ------------------------------------------------------------------------------------
  // Nose, grouped like a rhinoplasty consult: the bridge from top to bottom, then the tip, then the nostrils.
  g('Bridge', c('nose.radix', 'nose', 'Bridge start', 'Bridge starts lower or higher between the eyes (radix)', '±2.5 mm', 0.6, 0.9)),
  g('Bridge', c('nose.bridge', 'nose', 'Bridge height', 'Lower or higher nasal bridge', '±3 mm', 0.65, 0.9)),
  g('Bridge', c('nose.hump', 'nose', 'Hump', 'Smooth out or add a bump on the bridge (dorsal hump)', '±1.5 mm', 0.6, 1.0)),
  g('Bridge', c('nose.bridgeLower', 'nose', 'Lower bridge', 'Lower or raise the lower part of the bridge, just above the tip', '±1.8 mm', 0.6, 0.95)),
  g('Bridge', c('nose.bridgeWidth', 'nose', 'Bridge width', 'Slimmer or wider bony bridge (osteotomy)', '±1.2 mm per side', 0.6, 0.95)),
  g('Tip', c('nose.tipProjection', 'nose', 'Tip projection', 'Tip sits closer to or further from the face', '±2.5 mm', 0.6, 1.0)),
  g('Tip', c('nose.tipRotation', 'nose', 'Tip rotation', 'Turn the tip down or up', '±6°', 0.55, 1.1)),
  g('Tip', c('nose.tipSize', 'nose', 'Tip size', 'Refined or rounder nose tip', '±12%', 0.6, 0.9)),
  g('Tip', c('nose.tipWidth', 'nose', 'Tip width', 'Narrower or wider, more bulbous tip', '±22%', 0.6, 0.95)),
  g('Tip', c('nose.tipDefinition', 'nose', 'Tip definition', 'Softer or sharper, more defined tip', '±1.1 mm', 0.6, 0.9)),
  g('Tip', c('nose.supratip', 'nose', 'Supratip', 'Deeper break or fuller area just above the tip', '±1 mm', 0.6, 0.9)),
  g('Tip', c('nose.columella', 'nose', 'Columella', 'Less or more columella showing under the tip', '±0.8 mm', 0.6, 0.95)),
  g('Nostrils', c('nose.width', 'nose', 'Nose width', 'Narrow or widen the nostrils (alar base)', '±3 mm', 0.6, 1.0)),
  g('Nostrils', c('nose.nostrilFlare', 'nose', 'Nostril flare', 'Less or more flared nostril rims', '±1.5 mm per side', 0.6, 0.9)),
  g('Nostrils', c('nose.length', 'nose', 'Nose length', 'Shorter or longer nose', '±3 mm', 0.55, 1.1)),
  // ---- Eyes ------------------------------------------------------------------------------------
  c('eyes.size', 'eyes', 'Size', 'Smaller or larger eyes', '±8%', 0.5, 1.25),
  c('eyes.spacing', 'eyes', 'Spacing', 'Eyes closer together or further apart', '±3 mm', 0.5, 1.2),
  c('eyes.height', 'eyes', 'Height', 'Move the eyes down or up', '±2 mm', 0.55, 1.1),
  c('eyes.tilt', 'eyes', 'Tilt', 'Droopier or more lifted outer corners (canthal tilt)', '±6°', 0.6, 1.0),
  c('eyes.crease', 'eyes', 'Double eyelid', 'Add a natural double-eyelid crease (right = higher, more defined)', 'crease 0-3 mm', 0.65, 0.35, true),
  c('eyes.opening', 'eyes', 'Opening', 'Sleepier or more open eyes (ptosis correction)', '±12% height', 0.55, 1.15),
  c('eyes.innerCorner', 'eyes', 'Inner corner', 'Open the inner corner (epicanthoplasty)', '±1.2 mm', 0.6, 1.0),
  c('eyes.outerCorner', 'eyes', 'Outer corner', 'Lengthen the outer corner (lateral canthoplasty)', '±1.2 mm', 0.6, 1.0),
  c('eyes.underEye', 'eyes', 'Under-eye', 'Hollower or smoother under-eye area (tear trough)', '±1.2 mm', 0.6, 0.8),
  // ---- Brows -----------------------------------------------------------------------------------
  c('brows.height', 'brows', 'Height', 'Lower or raise the brows', '±3 mm', 0.6, 0.85),
  c('brows.tilt', 'brows', 'Arch', 'Flatter or more lifted brow tails', '±3 mm', 0.6, 0.85),
  // ---- Lips ------------------------------------------------------------------------------------
  c('lips.upper', 'lips', 'Upper lip', 'Thinner or fuller upper lip', '±2 mm', 0.6, 1.0),
  c('lips.lower', 'lips', 'Lower lip', 'Thinner or fuller lower lip', '±2 mm', 0.6, 1.0),
  c('lips.width', 'lips', 'Mouth width', 'Narrower or wider mouth', '±4 mm', 0.55, 1.05),
  c('lips.position', 'lips', 'Mouth height', 'Move the mouth down or up', '±2 mm', 0.55, 1.05),
  c('lips.corners', 'lips', 'Corners', 'Downturned or lifted mouth corners (soft smile)', '±2 mm', 0.6, 0.9),
  c('lips.philtrum', 'lips', 'Lip lift', 'Longer or shorter skin between nose and lip (lip lift)', '±1.2 mm', 0.6, 0.95),
  c('lips.cupidBow', 'lips', "Cupid's bow", "Softer or more defined cupid's bow peaks", '±0.6 mm', 0.6, 0.8),
  c('lips.dimples', 'lips', 'Dimples', 'Add soft cheek dimples beside the mouth corners (dimpleplasty)', 'dimple 0-100%', 0.7, 0.3, true),
];

export const CONTROL_SPECS: ControlSpec[] = CONTROL_LIST.map((c) => (ADVANCED.has(c.id) ? { ...c, advanced: true } : c));

export const FEATURE_LABELS: Record<Exclude<FeatureId, 'skin'>, string> = {
  face: 'Face shape',
  jaw: 'Jaw & chin',
  nose: 'Nose',
  eyes: 'Eyes',
  brows: 'Brows',
  lips: 'Lips',
};

/** Feature order shown in the UI. */
export const FEATURE_ORDER: Exclude<FeatureId, 'skin'>[] = ['face', 'jaw', 'nose', 'eyes', 'brows', 'lips'];

/**
 * Preset sizes follow the typical surgical amounts in the literature (note 91), as far as the naturalness limiter allows: e.g. chin advancement
 * ~4.5 mm (sliding genioplasty series, 2-7 mm), lip filler ~1 mL (about 1.5-2 mm of lip height), alar base ~4-5 mm in total, jaw width a few mm per side.
 * Earlier values (0.3-3 mm at most) were about a third of that.
 */
export const PRESETS: Preset[] = [
  {
    id: 'soft-vline',
    label: 'Soft V-line',
    description: 'Gently tapered jaw and slimmer lower cheeks',
    params: { 'face.vline': 0.75, 'jaw.width': -0.45, 'face.cheekFullness': -0.3, 'chin.length': 0.22 },
  },
  {
    id: 'refined-nose',
    label: 'Refined nose',
    description: 'Slimmer nostrils, neater tip and a touch more bridge',
    params: { 'nose.width': -0.6, 'nose.tipSize': -0.6, 'nose.bridge': 0.45, 'nose.tipRotation': 0.22 },
  },
  {
    id: 'brighter-eyes',
    label: 'Brighter eyes',
    description: 'Slightly larger eyes with a lifted outer corner',
    params: { 'eyes.size': 0.77, 'eyes.tilt': 0.55, 'brows.height': 0.33 },
  },
  {
    id: 'double-eyelid',
    label: 'Double eyelid',
    description: 'Natural tapered crease, slightly more open eyes and inner corner',
    params: { 'eyes.crease': 1, 'eyes.opening': 0.55, 'eyes.innerCorner': 0.55 },
  },
  {
    id: 'fuller-lips',
    label: 'Fuller lips',
    description: 'Natural-looking volume with softly lifted corners',
    params: { 'lips.upper': 0.76, 'lips.lower': 0.57, 'lips.corners': 0.47 },
  },
  {
    id: 'balanced-profile',
    label: 'Balanced profile',
    description: 'Stronger chin and bridge for a harmonious side view',
    params: { 'chin.projection': 0.6, 'nose.bridge': 0.45, 'nose.tipProjection': 0.22, 'chin.length': 0.15 },
  },
  {
    id: 'youthful-volume',
    label: 'Youthful volume',
    description: 'Soft fullness at temples, mid-cheeks and smile lines, like fat grafting',
    params: { 'face.temples': 0.6, 'face.midface': 0.52, 'face.nasolabial': 0.6, 'face.forehead': 0.38, 'eyes.underEye': 0.45, 'face.jowls': 0.45 },
  },
  {
    id: 'balanced-symmetry',
    label: 'Balanced symmetry',
    description: 'Evens out left/right differences while keeping your own features',
    params: { 'face.symmetry': 0.6 },
  },
  {
    id: 'thai-trend',
    label: 'Thai trend',
    description: 'Higher bridge, slimmer nose and a soft V-line',
    params: {
      'nose.bridge': 0.7,
      'nose.width': -0.49,
      'nose.tipProjection': 0.28,
      'face.vline': 0.63,
      'jaw.width': -0.35,
      'chin.projection': 0.28,
    },
  },
];

/**
 * Nose shapes: one-tap starting points modelled on common rhinoplasty requests in Thailand, fine-tuned
 * afterwards with the nose sliders. Applying one replaces only the nose values (other features stay).
 */
export const NOSE_SHAPES: Preset[] = [
  { id: 'nose-natural', label: 'Natural refine', description: 'A little higher bridge and a neater, more defined tip.',
    params: { 'nose.bridge': 0.45, 'nose.tipSize': -0.45, 'nose.tipDefinition': 0.6, 'nose.width': -0.3 } },
  { id: 'nose-korean', label: 'Soft K-style', description: 'Soft, smooth bridge, slightly lifted small tip, slimmer nostrils.',
    params: { 'nose.radix': 0.36, 'nose.bridge': 0.54, 'nose.bridgeLower': 0.24, 'nose.tipRotation': 0.42, 'nose.tipProjection': 0.36, 'nose.tipSize': -0.42, 'nose.tipWidth': -0.36, 'nose.supratip': -0.36, 'nose.width': -0.3 } },
  { id: 'nose-high', label: 'High straight bridge', description: 'Higher, straight bridge from between the eyes to a defined tip.',
    params: { 'nose.radix': 0.5, 'nose.bridge': 0.7, 'nose.bridgeLower': 0.4, 'nose.hump': -0.3, 'nose.tipProjection': 0.3, 'nose.tipDefinition': 0.3 } },
  { id: 'nose-button', label: 'Button tip', description: 'Shorter nose with a cute, lifted rounded tip.',
    params: { 'nose.tipRotation': 0.6, 'nose.length': -0.4, 'nose.tipSize': -0.2, 'nose.tipWidth': -0.2, 'nose.columella': 0.3, 'nose.supratip': -0.4 } },
  { id: 'nose-straight', label: 'Straight profile', description: 'Hump smoothed out for a straight side profile.',
    params: { 'nose.hump': -1, 'nose.bridgeLower': 0.19, 'nose.supratip': -0.25, 'nose.tipProjection': 0.13 } },
  { id: 'nose-slim', label: 'Slim nostrils', description: 'Narrower nostril base and less flare, slimmer tip.',
    params: { 'nose.width': -0.84, 'nose.nostrilFlare': -0.84, 'nose.tipWidth': -0.42 } },
];
