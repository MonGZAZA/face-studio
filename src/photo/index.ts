/**
 * Photo view: the user's frontal photo warped to their edited face (professional liquify-style
 * before/after), with the skin retouch blended in. Pure data; draw the result with toCanvas().
 *
 *   const renderer = createPhotoRenderer(model);          // null when model.frontal is absent
 *   const out = createImage(renderer.width, renderer.height);
 *   renderer.render(applyResult.positions, retouchedTexture, out);
 */
export { createPhotoRenderer } from './renderer';
export type { DetailedPhotoRenderer, PhotoRenderStats } from './renderer';
export { fitProjection } from './projection';
export type { PhotoProjection } from './projection';
export { buildWarpMesh } from './mesh';
export type { WarpMesh } from './mesh';
export { createPreviewPhotoRenderer, downscaleImage } from './preview';
