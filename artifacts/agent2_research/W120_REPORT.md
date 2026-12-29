# W120 — Face Landmarker on the original selected source photos

Brown3 correction: W120 was rerun with the XMP radial coefficients after the source-only detector pass. The source detector findings are unchanged; corrected scan-comparison values are reported below.

## Question and method

W120 tested whether tight-crop context caused Face Landmarker failures. It used the same 45 camera filenames frozen by W115, verified the source JPEG hashes against the W115 records, resized each original image to at most 1,600 px on its longest dimension, and ran the same official Face Landmarker. All source-image detections were frozen before any XMP or mesh access. One HSRD photo archive was downloaded at a time to Colab and deleted after the five selected JPEGs were processed.

## Results

Face Landmarker detected a face on **21/45** original source images (46.7%), lower than the **26/45** detections on the frozen crops in W119. The same 21 views were detected in both conditions; five were detected only on the crop, none only on the original full image, and 19 in neither. Every detected source-image face box intersected the frozen crop rectangle, and every detected box center fell inside it.

The Brown3-projected scan-head proxy was available for 40/45 views. Across 21 source-image/scan proxy pairs, median IoU was **0.284** and median center distance was **581.0 source-image px**. The low overlap and large center distance remain, even though the detected RGB face centers fall inside the crop. This makes crop truncation an insufficient explanation by itself, but detector non-detections and the unvalidated top-six-percent scan proxy prevent a definitive registration diagnosis.

All nine source photo archives were deleted from Colab scratch after processing. The individual selected images and archives were not copied locally; only the compact audit JSON was collected.

## Decision and limits

The fixed RGB crops contain the detected source-image face centers in all 21 successful cases. Full-source context did not improve detection support. No crop, view, or W115 score changed. The remaining RGB/scan box disagreement could reflect the scan proxy, camera/mesh registration, or detector behavior. This is detector and projection forensics only, not metric-depth accuracy or the CGF 5,023-point score.

## Evidence

- Protocol: [`W120_PROTOCOL.md`](W120_PROTOCOL.md).
- Per-view source boxes, frozen crop rectangles, scan proxies, source archive hashes, and detection counts: [`agent2_w120_fullsource_face_detector_audit_result.json`](../agent2_colab_explorer/agent2_w120_fullsource_face_detector_audit_result.json).
- Brown3 Colab job `20261229_013853_agent2_w120_w121_brown3_projection_retry1`, exit 0 on NVIDIA L4.

## Next action

Audit mesh axis and scan-head proxy assumptions without changing any crop or score: compare top-six-percent selections under each world axis and inspect XMP-projected per-axis bounds against RGB face detections. Keep this diagnostic separate from the W115 endpoint and CGF benchmark.
