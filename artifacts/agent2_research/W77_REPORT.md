# W77 — 40° yaw tolerance at radius eight

## Outcome

Colab Pro NVIDIA L4 job `20261228_165034_agent2_w77_yaw40_radius8`, exit 0, 448.76 seconds. It reused the existing synthetic fixed-photo RDF-232 archive: 232 subjects, 6,960 frames, exactly five RGB-derived views per reconstruction.

Local-minus-raw results: whole-face RMSE −1.011 mm (95% paired subject-bootstrap CI [−1.230, −0.795]); nose RMSE −0.644 mm ([−0.863, −0.422]); exact 5,023-triangle scan RMS −1.353 mm ([−1.668, −1.034]). `refRatio` APE regressed +0.693 percentage points ([+0.046, +1.360]); `baryRef` APE changed −0.141 pp (CI [−0.675, +0.397]).

Against W74, scan RMS improved −0.232 mm (CI [−0.373, −0.095]); against the count-matched nonlocal control it improved −0.371 mm (CI [−0.649, −0.090]). These scan comparisons use the 10,000-resample paired-subject bootstrap.

Support crossed the threshold: 1,077/1,160 slots (92.84%). The topology guard retained zero flips across 1,856 meshes. The overall gate still failed because `refRatio` APE clearly regressed against raw. No promotion. This is synthetic fixed-photo replay, not real phone capture validation or production evidence.

## Evidence

- Protocol: [`W77_PROTOCOL.md`](W77_PROTOCOL.md)
- Result: [`agent2_w77_yaw40_radius8_result.json`](../agent2_colab_explorer/agent2_w77_yaw40_radius8_result.json)
- Progress: [`agent2_w77_yaw40_radius8_progress.json`](../agent2_colab_explorer/agent2_w77_yaw40_radius8_progress.json)
- Script: [`agent2_w77_yaw40_radius8.py`](../../scripts/agent2_research/agent2_w77_yaw40_radius8.py)
