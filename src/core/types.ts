/**
 * Shared contracts for CHOM Face Studio. Every module codes against these types.
 * Change them only in the integration step.
 *
 * Coordinate conventions (see src/data/canonicalFace.ts):
 *  - "Canonical frame": centimetres, +X = subject's left, +Y = up, +Z = out of the face toward the viewer.
 *  - MediaPipe image landmarks: x,y normalised to [0,1] of the (UNMIRRORED) image, y down,
 *    z = relative depth in roughly the same scale as x, smaller = closer to camera.
 *    To get a canonical-handed 3D point from a landmark: (x*W, -y*H, -z*W).
 *  - Pixel work happens on RGBAImage (see ./image.ts) so algorithms are unit-testable in Node.
 */
import type { RGBAImage } from './image';

export const LANDMARK_COUNT = 478; // 468 mesh + 10 iris
export const MESH_VERTEX_COUNT = 468;
export const TEXTURE_SIZE = 1024;

// ---------------------------------------------------------------------------
// 1. Scan
// ---------------------------------------------------------------------------

export interface CapturedView {
  id: string;
  /** Unmirrored camera frame (what the camera saw, not the selfie preview). */
  image: RGBAImage;
  /** 478*3 normalised MediaPipe landmarks for `image` (see conventions above). */
  landmarks: Float32Array;
  /** 4x4 column-major MediaPipe facial transformation matrix (canonical cm -> camera, OpenGL camera looking down -Z). May be identity if unavailable. */
  transform: Float32Array;
  /** Head pose relative to camera, degrees. yaw > 0: subject turned toward their own left. pitch > 0: chin up. */
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
  /** Variance of Laplacian over the face crop. Higher = sharper. */
  sharpness: number;
  /** Mean luma 0..255 over the face crop. */
  brightness: number;
  timestamp: number;
  /**
   * Extra view kept only for the 3D shape (more head angles average out the tracker's per-view errors): its `image` is a small thumbnail,
   * so it is never used for the skin texture, hair or profile; `frameWidth` / `frameHeight` give the size the landmarks refer to.
   */
  geometryOnly?: boolean;
  frameWidth?: number;
  frameHeight?: number;
}

export interface ScanResult {
  views: CapturedView[];
  /** Index into `views` of the most frontal, sharpest view. */
  frontalIndex: number;
  source: 'scan' | 'photo';
  /** Label of the camera that took the scan (the field of view found for it is reused only for the same camera). */
  cameraLabel?: string;
}

// ---------------------------------------------------------------------------
// 2. Reconstruction output
// ---------------------------------------------------------------------------

export interface FaceModel {
  /** 468*3 vertex positions in the canonical frame (cm), centred so the nose bridge (landmark 168) is near x=0. */
  positions: Float32Array;
  /** 468*2 UVs (OBJ convention, v=0 at chin). Normally CANONICAL_UVS. */
  uvs: Float32Array;
  /** Triangle indices (normally CANONICAL_TRIANGLES). */
  triangles: Uint16Array;
  /** Baked colour texture in UV space, TEXTURE_SIZE square, row 0 = TOP of the image (v=1). */
  texture: RGBAImage;
  /** Per-texel coverage/confidence 0..255 (0 = never observed, filled by inpainting). Same size as texture. */
  coverage: Uint8Array;
  source: 'scan' | 'photo' | 'sample';
  /** Frontal photo + its landmarks, used by the photo view. Absent for 'sample'. */
  frontal?: { image: RGBAImage; landmarks: Float32Array };
  /**
   * A few small frames from different angles (front / sides), each with the similarity mapping model
   * positions (cm) to that frame's observation coordinates (x*W, -y*H, -z*W at THIS image's size).
   * Used to capture the real hair (segmentation) for the 3D head. Absent for 'sample'.
   */
  hairViews?: HairView[];
  /**
   * Full-resolution face crops of the most turned scan frames, for the profile silhouette fit: the
   * crop's own landmarks (normalised to the crop), the similarity into crop pixels, the frame's
   * principal point in crop pixels and the camera distance used by the fusion. Absent for photos.
   */
  profileViews?: ProfileView[];
  stats: {
    viewsUsed: number; yawRangeDeg: [number, number]; meanResidualCm: number;
    /** Which starting face the fusion used for the profile: a typical Thai profile (thin captures) or the generic face (wide scans). Metrics are calibrated to the same one. */
    profilePrior?: 'thai' | 'generic';
    /** Profile silhouette fit (side-view outline): views used and the largest depth correction. */
    profileFit?: { views: number; maxCorrectionMm: number };
    /** Vertical field of view of the scan camera, measured from the scan itself (absent when the scan could not tell). */
    cameraVfovDeg?: number;
    /** Active 3D shape engine used for reconstruction. */
    engine?: 'baseline' | 'cgf-net-v10' | 'iris-trial';
    /** Conformal 90% 3D surface uncertainty bound in mm (from CGF-Net). */
    conformalQ90Mm?: number;
    /** Capture reliability tier from Best-3-of-5 LTS & conformal ray gate. */
    reliability?: 'high' | 'moderate' | 'caution';
    /** Calibrated clinical nasal morphometrics derived from the CGF-Net mesh. */
    clinicalMetrics?: {
      alarWidthMm: number;
      icdMm: number;
      alarIcdRatio: number;
      baryRatio?: number;
      pnCurvedRatio: number;
      nasalLengthMm: number;
      tipProjectionMm: number;
      conformalQ90Mm: number;
      cleanViewsUsed: number;
      usedRgbDistiller?: boolean;
      alphaNull: number;
      latencyMs: number;
    };
  };
}

export interface ProfileView {
  image: RGBAImage;
  sim: { s: number; R: ArrayLike<number>; t: ArrayLike<number> };
  yawDeg: number;
  landmarks: Float32Array;
  /** Principal point (optical centre of the original frame) in crop pixels. */
  principal: [number, number];
  distanceCm?: number;
}

export interface HairView {
  image: RGBAImage;
  sim: { s: number; R: ArrayLike<number>; t: ArrayLike<number> };
  yawDeg: number;
  /** Camera distance (cm) of the face in this frame (perspective); absent for photos / old models. */
  distanceCm?: number;
}

export type ProgressFn = (stage: string, fraction: number) => void;

// ---------------------------------------------------------------------------
// 3. Shape editing
// ---------------------------------------------------------------------------

export type FeatureId = 'face' | 'eyes' | 'brows' | 'nose' | 'lips' | 'jaw' | 'skin';

export interface ControlDef {
  id: string;                 // e.g. 'nose.width'
  feature: FeatureId;
  label: string;              // short UI label, e.g. 'Width'
  hint: string;               // one-line explanation, e.g. 'Narrow or widen the nostrils'
  /** Physical range at |value| = 1, for display, e.g. '±3 mm'. */
  rangeLabel: string;
  /** Values beyond this |value| enter the amber "bold" zone in the UI (0..1). */
  softLimit: number;
  /** Rendered as a texture effect, not a shape change (e.g. the double-eyelid crease). Only values > 0 apply. */
  textureOnly?: boolean;
  /** One-sided control (0..1): shown as a 0-100% slider; negative values are treated as 0. */
  positiveOnly?: boolean;
  /** Shown under "More" in its feature's panel (the essentials are listed first). */
  advanced?: boolean;
  /** Sub-group heading inside the feature panel (e.g. the nose: Bridge / Tip / Nostrils). */
  group?: string;
}

/** Control id -> value in [-1, 1]. Missing ids = 0. */
export type EditParams = Record<string, number>;

export interface ApplyResult {
  /** New 468*3 positions. */
  positions: Float32Array;
  /** Params after constraint enforcement (what is actually applied). The UI shows these. */
  effective: EditParams;
  /** 0..100. 100 = the scanned face, < 60 = starting to look unnatural. */
  naturalness: number;
  /** Human-readable reasons when constraints kicked in, e.g. 'Eyes limited to keep proportions natural'. */
  notes: string[];
}

export interface Preset {
  id: string;
  label: string;
  description: string;
  params: EditParams;
}

export interface EditEngine {
  controls: ControlDef[];
  features: { id: FeatureId; label: string; controlIds: string[] }[];
  presets: Preset[];
  /** natural=true (default) applies proportion guards and global softening; false only applies hard limits + mesh validity. */
  apply(params: EditParams, opts?: { natural?: boolean }): ApplyResult;
  /** Which feature a mesh vertex belongs to (for tap-to-select on the 3D face). */
  featureOfVertex(vertexIndex: number): FeatureId;
}

// ---------------------------------------------------------------------------
// 4. Skin retouch (texture space)
// ---------------------------------------------------------------------------

/** u,v in [0,1] UV space (v=0 at chin); radius in UV units. */
export interface HealSpot { u: number; v: number; radius: number }

export interface SkinParams {
  clearBlemishes: number; // 0..1 strength of automatic spot removal
  smooth: number;         // 0..1 skin smoothing (keeps pores; never plastic)
  evenTone: number;       // 0..1 redness / blotch evening
  heals: HealSpot[];      // manual healing-brush taps
  /** 0..1 double-eyelid crease (from the 'eyes.crease' control). Optional for older saved docs. */
  eyelidCrease?: number;
  /** 0..1 wrinkle smoothing: forehead lines, frown lines, crow's feet ("botox look"). */
  wrinkles?: number;
  /** 0..1 fading of melasma, freckles and dark spots. */
  pigment?: number;
  /** 0..1 dimples (from the 'lips.dimples' control). */
  dimples?: number;
}

/** Texture pixel coordinates (row 0 = top = v 1). */
export interface Blemish { x: number; y: number; radius: number; score: number }

export interface SkinEngine {
  blemishes: Blemish[];
  /** Returns a new texture with the retouch applied. Must be fast (< ~60 ms at 1024^2 on a laptop) for live sliders. */
  render(params: SkinParams): RGBAImage;
}

// ---------------------------------------------------------------------------
// 5. Photo view (edited 2D photo)
// ---------------------------------------------------------------------------

export interface PhotoRenderer {
  width: number;
  height: number;
  /** Draws the frontal photo warped to the edited `positions`, with retouched `texture` blended over the face, into `out` (same size). */
  render(positions: Float32Array, texture: RGBAImage, out: RGBAImage): void;
}
