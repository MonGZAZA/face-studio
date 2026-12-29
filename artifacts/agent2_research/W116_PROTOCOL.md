# W116 protocol — frozen-view HSRD registration and raster-support forensics

## Question

Why did the frozen HSR0112 anchor view yield zero scan-raster pixels, and how much evaluator support do the other frozen W115 views have? Distinguish absent/behind-camera mesh projection, source-frame and crop nonintersection, RGB-mask disagreement, and rasterization coverage.

## Fixed inputs and exclusions

- Use exactly the nine identities, one pose per identity, and five RGB crop selections recorded in W115 preparation manifests. Verify all 45 crop hashes against W115.
- Do not replace views, alter crop boxes, alter masks, change XMP, or change the model inputs.
- Do not run Face Anything. This is evaluator-only projection forensics using the paired LOD2 mesh and RealityCapture XMP.
- The model never receives XMP, scans, camera IDs, or calibration. No fitting, alignment optimization, thresholds, or support-based exclusions are allowed.

## Measurements

For every view report mesh vertex count; positive-camera-depth fraction; positive vertices projected in the source image; positive vertices projected into the frozen crop; projected vertices falling inside the RGB-derived mask; finite scan-depth raster pixels; raster pixels overlapping the RGB mask; and the relevant ratios. Use the W115 XMP convention and crop transform, zero distortion, and the same triangle z-buffer rasterizer. Summarize all 45 views and identify the zero-support view exactly.

## Decision boundary

This audit can diagnose evaluator support only. It cannot validate metric accuracy, justify changing W115 views, repair the XMP/mesh registration, or create a CGF 5,023-point score. Keep all raw per-view support values and report the zero-support view without replacing or excluding it from prior W115 results.
