# W122 protocol — RealityCapture Brown3 distortion impact audit

## Question

How much does the XMP Brown3 radial-distortion model move projected HSRD scan vertices and change crop/raster support compared with the zero-distortion projection used by the provisional W115 evaluator?

## Fixed procedure

- Reuse the same 45 frozen W115 views and verify crop, mask, and XMP hashes.
- Parse each `DistortionModel` and `DistortionCoeficients` directly from XMP. For Brown3, use the first three coefficients as radial `k1,k2,k3`; verify and report any nonzero remaining coefficients rather than silently dropping them.
- Project all scan vertices and rasterize the LOD2 mesh with both zero distortion and XMP Brown3, retaining the same fixed pose, focal length, principal point, crop, and z-buffer. No fitting or optimization.
- Report pixel displacement, crop-vertex counts, scan-raster counts, and RGB-mask overlap for both projections across all views.

## Boundary

This is a scorer-correctness audit. It does not change Face Anything inputs or select views. If Brown3 materially changes support, the W115 accuracy result must be rerun with the XMP distortion model before it is treated as final. Keep all results separate from the CGF 5,023-point metric.
