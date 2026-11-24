/**
 * Named MediaPipe face-landmark index groups (478-point model).
 * "Left"/"Right" are the SUBJECT's left/right (left = +X in the canonical frame).
 * Verify any index against src/data/canonicalFace.ts before relying on it for geometry.
 */
export const LM = {
  noseTip: 1, noseTipLower: 4, noseBridgeTop: 168, noseBridge: 6,
  noseDorsum: [168, 6, 197, 195, 5, 4, 1],
  subnasale: 2, columella: 94,
  alaRight: 129, alaLeft: 358, nostrilRight: 98, nostrilLeft: 327, alarWideRight: 64, alarWideLeft: 294,
  foreheadTop: 10, glabella: 9, forehead: 151,
  chin: 152, chinFront: [175, 199, 200, 18],
  jawAngleRight: 172, jawAngleLeft: 397, jawRight: 58, jawLeft: 288,
  cheekboneRight: 123, cheekboneLeft: 352, cheekRight: 50, cheekLeft: 280,
  mouthCornerRight: 61, mouthCornerLeft: 291, upperLipTop: 0, lowerLipBottom: 17, upperLipInner: 13, lowerLipInner: 14,
  eyeOuterRight: 33, eyeInnerRight: 133, eyeOuterLeft: 263, eyeInnerLeft: 362,
  /** Iris centres exist only in the 478-point detector output, not in the 468-vertex mesh. */
  irisCenterRight: 468, irisCenterLeft: 473,
  lipsOuter: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185],
  lipsInner: [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191],
  eyeLeft: [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
  eyeRight: [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
  browLeft: [276, 283, 282, 295, 285, 300, 293, 334, 296, 336],
  browRight: [46, 53, 52, 65, 55, 70, 63, 105, 66, 107],
  faceOval: [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109],
  /** Rigid-ish points that barely move with expression: good for pose alignment. */
  rigid: [1, 4, 5, 6, 168, 197, 195, 9, 151, 10, 33, 133, 263, 362, 234, 454, 127, 356, 123, 352, 98, 327],
} as const;

/** Typical adult interpupillary distance (cm), used when no metric scale is known. */
export const DEFAULT_IPD_CM = 6.3;
