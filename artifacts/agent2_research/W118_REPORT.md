# W118 — RGB head-box versus projected LOD2 head-region audit

Brown3 correction: W118 was rerun with the XMP radial coefficients. The detector count remains 18/45, and the corrected scan comparison is reported below.

## Question and method

W118 compared MediaPipe Pose head boxes detected from each frozen RGB crop with an evaluator-only scan-head box. The RGB-only detector ran first and its box was mapped through the frozen crop rectangle into original source-image coordinates. Only then did the evaluator read same-camera locked XMP and the paired mesh. The scan-head proxy was the upper six percent of mesh world-Z vertices, matching W113. All 45 crop, mask, and XMP hashes were verified. No crop or input was changed.

## Results

MediaPipe detected a head box on only **18/45** frozen crops. Projected scan-head boxes were available for 40/45 views, producing just 18 comparable pairs. On these 18 pairs, the median head-box center distance was **508.4 source-image px** (mean 697.5 px); median box IoU was **0.125**. These measurements suggest substantial disagreement in the matched subset, but that subset is too small and detector-selected to establish a cohort-wide offset. Crop-only MediaPipe Pose failure on 27 views is itself a limitation; it may reflect the reduced crop context rather than absent faces.

The scan head proxy also had no in-frame projection in five views. Under Brown3, median center distance remains 508.4 px and median IoU is 0.125 across 18 comparable pairs. W118 does not adjudicate whether the discrepancy is due to detector behavior, crop placement, XMP registration, or the mesh's top-Z proxy. It did not recenter, replace, or repair any input.

## Evidence and boundary

- Preregistered protocol: [`W118_PROTOCOL.md`](W118_PROTOCOL.md).
- Per-view RGB and scan boxes, counts, IoU, distances, and hashes: [`agent2_w118_rgb_scan_headbox_audit_result.json`](../agent2_colab_explorer/agent2_w118_rgb_scan_headbox_audit_result.json).
- Colab job `20261229_005904_agent2_w118_rgb_scan_headbox_audit`, exit 0 on NVIDIA L4.

This is an incomplete alignment diagnostic, not an accuracy score or grounds to modify the W115 evaluation. It remains separate from the CGF 5,023-point metric.

## Next action

Use a face-specific image-only detector on the same frozen crops as a diagnostic to determine whether the low W118 coverage is specific to MediaPipe Pose on tight crops. Keep every W115 crop fixed and report detector support before comparing any scan geometry.
