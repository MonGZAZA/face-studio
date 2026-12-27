/**
 * Reconstruction module: ScanResult -> textured metric FaceModel, plus a procedural demo face.
 *
 *   reconstruct(scan, onProgress)  multi-view shape fusion + UV texture bake (stages: 'Aligning views',
 *                                  'Building 3D shape', 'Painting skin texture', 'Finishing').
 *   createSampleFace()             deterministic demo face with a painted texture (source 'sample').
 */
export type { ReconstructOptions } from './reconstruct';
export { createSampleFace, sampleBlemishLocations } from './sampleFace';
export { fuseShape, type FusionResult, type ViewAlignment } from './fusion';
export { bakeTexture, type BakeView } from './bake';
export { reconstructOffThread } from './runReconstruct';
export { prefetchCgfProductionModel } from './cgfProduction';
