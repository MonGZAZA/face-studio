# W117 — Frozen crop to registered-mesh distance audit

## Question and method

W117 measured where the locked-XMP projected LOD2 vertices fall relative to each of the 45 frozen RGB crop rectangles. It reverified every RGB, mask, and XMP hash. The evaluator did no model inference and changed no crop, mask, pose, or view. The authoritative rerun applies each view's XMP Brown3 distortion; distances are in original source-image pixels.

## Results

The ten W116 zero-raster views had a nearest positive-depth mesh vertex at a median **307.4 px** from the frozen crop (range **26.5–1,548.6 px**). The nearest vertices were all inside the original source frame. In **9/10** cases the overall projected mesh bounding box intersected the crop rectangle, despite no mesh vertex inside the rectangle and no z-buffered triangle pixels. In the remaining view, even the projected mesh bounding box missed the crop. These replace the earlier zero-distortion values (545.6 px median and 8/10 bbox overlap).

This means a coarse bounding-box overlap is not evidence that the face surface overlaps the crop. The audit shows a concrete projected-geometry gap but cannot determine whether it comes from the RGB crop center, the camera/mesh registration, or the scan's local geometry. It does not authorize moving crops or altering W115 scores.

## Evidence and boundary

- Protocol: [`W117_PROTOCOL.md`](W117_PROTOCOL.md).
- Per-view nearest vertex coordinates, distance, projected bounds, and crop intersection: [`agent2_w117_crop_mesh_distance_audit_result.json`](../agent2_colab_explorer/agent2_w117_crop_mesh_distance_audit_result.json).
- Brown3 Colab job `20261229_013044_agent2_w117_brown3_crop_mesh_distance`, exit 0 on NVIDIA L4.

This is projection forensics only. It is not a depth-accuracy score, registration validation, crop correction, or CGF 5,023-point result.

## Next action

Keep the fixed W115 evaluation untouched. The next research step should audit whether image-only MediaPipe head boxes and projected LOD2 head vertices agree in the source frame, by comparing their centers and extents on the same 45 selected views. This can distinguish head-crop offset from mesh-surface sparsity without moving any crop or changing any benchmark score.
