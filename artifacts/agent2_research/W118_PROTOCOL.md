# W118 protocol — RGB head box versus projected LOD2 head region

## Question

On the same frozen 45 W115 crops, how do the RGB-only MediaPipe head boxes compare with the top-of-mesh LOD2 vertices projected by locked XMP? This tests whether the W116/W117 crop-to-mesh gaps coincide with a head-region offset.

## Fixed inputs

- Reuse all nine W115 manifests and all 45 frozen RGB crops, masks, XMPs, and LOD2 meshes. Verify recorded hashes before processing.
- Run MediaPipe Pose on each RGB crop only. Map its landmarks into source-image coordinates using the frozen crop rectangle. Do not read XMP or mesh until the image-only box has been computed and recorded for that view.
- Define the evaluator-only scan head subset as vertices at or above the 94th percentile of mesh world-Z, matching W113's top-six-percent diagnostic. Project with the locked XMP and source intrinsics; no optimization or pose correction.
- Measure detector/scan head-box intersection-over-union, center distance, box dimensions, visible top-vertex count, and whether either box is outside the source frame.

## Boundary

This is an image/mesh alignment diagnostic. It cannot select replacement crops, adjust camera poses, establish scan ground truth, or change the W115 metrics. Report detector failures and empty projected head regions without repairing them. Keep it separate from the CGF 5,023-point metric.
