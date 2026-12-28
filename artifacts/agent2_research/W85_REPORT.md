# W85 — Image-only within-source quality selection

## Decision

The frozen image-only composite did not improve reconstruction and is not promoted. It preserved the exact same five source-photo IDs for all 232 subjects, but changed 778 of 1,160 selected frame instances (67.1%), with at least one changed instance for every subject. Whole-face and nose RMSE both increased with paired 95% CIs above zero; exact scan RMS was inconclusive.

## Execution and audit

- Colab Pro NVIDIA L4, 22.03 GiB VRAM; job `20261228_192543_agent2_w85_image_only_within_source_quality_selection`, exit 0, bridge elapsed 346.88 s (script-reported 324.17 s).
- The baseline and candidate used the same five yaw-selected source-photo IDs per subject. The candidate chose the trajectory instance with the highest `robust_z(log(face-crop Laplacian variance)) + 0.5 * robust_z(mean left/right eye openness)` score. The score used RGB and detected landmarks, not trajectory index, synthetic stress labels, target scans, calibration, or identity.
- 10,000 paired subject-bootstrap resamples. Topology guard checked 464 meshes; zero retained triangle flips. Both source-ID and topology gates passed.

## Image-only minus sequence-aware representative

| Endpoint | Difference | Paired 95% CI |
|---|---:|---:|
| Whole-face RMSE | +0.0592 mm | [+0.0132,+0.1068] |
| Nose RMSE | +0.0602 mm | [+0.0044,+0.1164] |
| Exact 5,023-surface RMS | +0.0521 mm | [−0.0280,+0.1344] |
| `refRatio` APE | −0.0348 percentage points | [−0.2580,+0.1862] |
| `baryRef` APE | +0.0740 percentage points | [−0.1487,+0.2865] |

The composite score did not clear a scan improvement and increased face and nose errors. The result does not identify which score component caused the change; W86 will compare sharpness-only, eye-openness-only and combined scores under the same fixed source IDs.

## Claim boundary

This is a synthetic fixed-photo trajectory replay, not real phone capture. No RDF-11 or external cohorts were used, and no production code or weights changed. The metric result is exploratory; no score is selected for deployment.

Full per-subject selector IDs, frame times for audit, score components, metrics, bootstrap intervals and topology checks: [`agent2_w85_image_only_within_source_quality_selection_result.json`](../agent2_colab_explorer/agent2_w85_image_only_within_source_quality_selection_result.json). Protocol: [`W85_PROTOCOL.md`](W85_PROTOCOL.md).

## Retrospective baseline-validity audit

W87 code inspection found that the source-diverse baseline used known synthetic blur/eye-region stress-slot labels as representative-selection penalties. This is label leakage. The candidate-vs-baseline geometry deltas above are therefore exploratory only and do not estimate the effect against a neutral, information-matched selector. See [`W87_REPORT.md`](W87_REPORT.md); W88 reruns the comparison with a stress-label-blind baseline.
