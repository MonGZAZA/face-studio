# W117 protocol — frozen-crop to registered-mesh distance audit

## Question

For the ten W116 views with no projected mesh vertex inside the frozen crop, how far is the nearest projected mesh vertex from the crop, and does the projected mesh bounding box intersect the crop? This separates a measurable crop offset from an empty/low-density raster footprint without changing the frozen protocol.

## Fixed scope

- Reuse all 45 W115 identity/pose/view manifests and hashes; do not change crops, masks, XMP, meshes, or view selection.
- No model inference. Project only the LOD2 vertices with fixed locked XMP into the source frame, then compare their coordinates with the frozen source-image crop rectangle.
- Report nearest in-frame vertex-to-rectangle Euclidean distance, axis gaps, source-frame mesh bounds, crop/mesh bounding-box intersection, and nearest vertex coordinates for every view.
- No threshold-based exclusions, crop correction, or tuning. W117 is geometric forensics only and cannot reinterpret W115 scores as corrected results.

## Claim boundary

W117 can describe where registered scan vertices lie relative to the frozen RGB crop. It cannot determine whether the crop center, XMP, or mesh is ground truth, and it cannot justify changing the evaluation. Keep the result separate from the CGF 5,023-point leaderboard.
