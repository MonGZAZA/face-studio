# W121 protocol — exploratory signed-axis scan-head proxy audit

## Question

Does the HSRD mesh's world-Z upper-six-percent proxy explain the W118–W120 RGB/scan box disagreement, or does another signed world axis produce a closer projected region? Evaluate all six signed-axis tails so the proxy is not selected from a single favorable result. Apply each selected XMP's Brown3 radial distortion to scan projections; preserve the frozen RGB detections.

## Fixed procedure

- Reuse all 45 frozen W115 LOD2 meshes and XMP sidecars, and W120's full-source RGB-only Face Landmarker detections. Verify all mesh-side and source-detection hashes available in the records.
- For each mesh, report its XYZ bounding-box spans. For each of `+X`, `-X`, `+Y`, `-Y`, `+Z`, and `-Z`, select the corresponding top six percent of vertex coordinates and project with fixed XMP/intrinsics into the original source frame.
- Compare every Brown3-projected axis-tail box with the same frozen full-source RGB face box. Report per-axis support, median center distance, and median IoU. Do not choose an axis, modify a crop, or recalculate W115 scores based on these comparisons.

## Boundary

This is post hoc exploratory proxy forensics, not a confirmatory metric-depth experiment. It cannot validate registration or identify the true head without independent annotation. Report all six axes and keep the result separate from the CGF 5,023-point leaderboard.
