# W119 — Face Landmarker support on the frozen crops

Brown3 correction: W119 was rerun with the XMP radial coefficients. RGB detector counts are unchanged; corrected scan-comparison values are reported below.

## Question and method

W119 tested whether the low W118 MediaPipe Pose detection rate was specific to running a body-pose task on tight crops. It used Google's official MediaPipe Face Landmarker float16 v1 task on the exact 45 W115 RGB crops, with crop hashes checked first. All RGB-only detections were frozen before any XMP or scan was read. The task asset stayed on Colab.

## Results

Face Landmarker detected a face on **26/45** crops (57.8%), compared with W118 Pose detections on 18/45 (40.0%). Across the two detectors, 16 views were detected by both, 10 only by Face Landmarker, 2 only by Pose, and 17 by neither. Face Landmarker therefore improved support on these crops, but 19 views still had no detected face. With Brown3, the median center distance is **584.1 px** and median IoU **0.251** across the 26 comparable scan-proxy pairs.

The fixed-XMP top-six-percent scan head proxy existed in 40/45 views. There were 26 comparable Face Landmarker/scan pairs. Their median center distance was **584.5 px** (mean 714.2 px), and median box IoU was **0.251**. The large distances and modest overlap indicate that the detected RGB and projected scan boxes still disagree in this selected subset. Because detection is incomplete and the scan proxy is not independently validated as head truth, these values do not establish a cohort-wide registration error.

The task file was 3,758,596 bytes, SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`, fetched from Google's [official MediaPipe model storage](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task). The research task asset was not copied into the local repository.

## Decision and limits

This confirms Face Landmarker gives better detector support than Pose on these tight crops, but coverage is still insufficient for a full-cohort head-box comparison, and measured boxes remain far from the projected scan proxy. No crop or score was changed. W115 results stay as reported with their W116 support caveat. This is not a depth-accuracy result, mesh correction, or CGF 5,023-point score.

## Evidence

- Protocol: [`W119_PROTOCOL.md`](W119_PROTOCOL.md).
- Per-view detection boxes, projected scan boxes, pair distances, overlaps, and asset hash: [`agent2_w119_face_landmarker_frozen_crop_audit_result.json`](../agent2_colab_explorer/agent2_w119_face_landmarker_frozen_crop_audit_result.json).
- Colab job `20261229_010232_agent2_w119_face_landmarker_frozen_crop_audit`, exit 0 on NVIDIA L4.

## Next action

Run the same face-specific detector on the original full-resolution source photos for just the 45 already selected camera names, resizing to the W107 1,600 px maximum dimension before detection. Compare those RGB-only source boxes with the frozen crop rectangles before opening any XMP or scan. This will test whether detection support drops because W115 crops removed useful context; it must not change the crops or W115 scores.
