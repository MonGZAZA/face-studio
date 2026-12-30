# W70 — Local-burst landmark consensus

## Literature scout

- Taubner et al., *3D Face Tracking from 2D Video through Iterative Dense UV to Image Flow*, CVPR 2024. The method jointly fits observations over time, uses dense alignment confidence, and includes a vertex-acceleration term; that supports testing temporal evidence but does not validate a sparse, uncalibrated five-view median. Official paper: https://openaccess.thecvf.com/content/CVPR2024/html/Taubner_3D_Face_Tracking_from_2D_Video_through_Iterative_Dense_UV_to_Image_Flow_CVPR_2024_paper.html
- Wang et al., *Coherent 3D Portrait Video Reconstruction via Triplane Fusion*, CVPR 2025 / arXiv:2412.08684. It separates a stable canonical prior from frame-specific appearance. Its learned triplane system is far outside the browser and five-view budget; W70 tests only whether a tiny geometry-aligned local consensus is worth pursuing.

## Hypothesis

For a five-keyframe capture, replacing each selected frame's 468 x/y landmarks with the pointwise median of itself and up to two nearby, yaw-matched detections—after a 2D similarity alignment based only on stable upper-face landmarks—will reduce exact 5,023-scan surface RMS without worsening whole-face or nose RMSE. A yaw-matched but temporally nonlocal neighbor set is the control for generic multi-frame averaging.

## Data and leakage boundary

- Use the existing 30-step RDF-232 sweep payload already staged in the Drive bridge. It resamples fixed multi-camera still photographs; blur, scale and eye-line perturbations are synthetic. This is not real phone video.
- Preserve each subject's five uniform keyframe timestamps. No scan labels, calibration, camera IDs, or source-view IDs are passed to the selector/consensus method. Source-view IDs may be used only by the audit to detect duplicate photographs in a synthetic trajectory.
- The reconstruction receives exactly five resulting RGB-derived landmark views. Neighbor frames are an upstream capture burst preprocessor; no calibration or depth is supplied.
- No cross-subject parameters are fitted. Use the current exact production `fuseShape` replay and fold-independent, subject-paired metrics. RDF-11 is not used to tune the method.

## Comparisons and metrics

1. Raw uniform five-view baseline.
2. Similarity-aligned local temporal median: at most two distinct-source neighbors within two trajectory steps and 7.5 degrees estimated yaw.
3. Same-yaw nonlocal median control: same neighbor count, at least four steps away, selected deterministically by subject and keyframe seed.

Report paired candidate-minus-raw and local-minus-nonlocal 10,000-resample subject-bootstrap 95% CIs for whole 468 RMSE, nose RMSE, exact predicted-vertex-to-registered-5,023-triangle RMS, `refRatio` APE, `baryRef` APE, and `tgtRatio`. Report local/control support coverage and duplicates. Run every output through the B0-relative local-Jacobian topology guard and require zero retained triangle flips.

## Decision and budget

A research win requires the local method to lower exact scan RMS with a 95% CI below zero, while whole-face and nose CIs exclude deterioration beyond +0.05 mm; ratio endpoints must not show a clear regression, the nonlocal control must not reproduce the same gains, support must cover at least 90% of five-view slots, and retained flips must equal zero. Otherwise reject this configuration. No production promotion follows from the fixed-photo synthetic sweep. One Colab Pro NVIDIA L4 run, no downloads, no model training; save a compact JSON and per-subject metric rows.

## Outcome

Completed on L4 under job `20261228_153529_agent2_w70_local_burst_landmark_consensus_r5` (exit 0). The exact scan RMS delta was −0.420 mm (95% CI [−0.610, −0.244]); local also beat the count-matched nonlocal control by −0.167 mm ([−0.276, −0.071]). Whole-face and nose RMSE improved, and neither ratio APE showed a clear regression. All 696 meshes retained zero triangle flips. The strict support rule failed: local neighbors were present in 347 of 1,160 slots (29.91%), below 90%. Overall gate failed; do not promote. See [`W70_REPORT.md`](W70_REPORT.md) for absolute and paired metrics.
