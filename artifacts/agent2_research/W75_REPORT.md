# W75 — Radius twelve at 25° yaw

## Outcome

Completed on Colab Pro NVIDIA L4, job `20261228_162858_agent2_w75_radius_twelve_yaw25`, exit 0, 448.16 seconds. The run used 232 RDF subjects and 6,960 frames from the existing source-photo resampling archive with synthetic scale, blur, and eye-line stress. Every reconstruction received exactly five RGB-derived views. This is not live phone-video evidence.

At radius 12 and 25° yaw, local-minus-raw errors were:

- Whole-face RMSE: −0.806 mm (95% paired subject-bootstrap CI [−1.001, −0.610]).
- Nose RMSE: −0.510 mm (CI [−0.701, −0.314]).
- Exact 5,023-triangle scan RMS: −1.121 mm (CI [−1.418, −0.822]).
- `refRatio` APE: +0.592 percentage points (CI [−0.018, +1.216]); inconclusive.
- `baryRef` APE: +0.101 percentage points (CI [−0.405, +0.619]); inconclusive.

The candidate was byte-for-byte equivalent in evaluated metrics to W74 radius 8: all paired W75-minus-W74 deltas were zero. Thus the extra temporal radius delivered no measurable benefit. Compared with W72 (radius 4, 15°), scan RMS changed −0.138 mm (CI [−0.332, +0.060]), which is inconclusive; `refRatio` APE regressed +0.473 pp (CI [+0.059, +0.898]). Against the count-matched nonlocal control, scan RMS improved −0.589 mm (CI [−0.844, −0.335]).

Support was unchanged from W74: 906/1,160 slots (78.10%), below the required 90%. The gate failed and the policy was not promoted. The B0-relative topology guard found zero retained triangle flips across all 1,856 checked meshes.

## Interpretation

W70–W75 establish a synthetic fixed-photo local-consensus accuracy signal against raw input and a matched nonlocal control. Increasing radius from eight to twelve is a measured plateau, while support remains 11.90 percentage points below the promotion threshold. These findings do not validate capture on a real phone or justify production/UI changes.

## Evidence

- Protocol: [`W75_PROTOCOL.md`](W75_PROTOCOL.md)
- Raw result: [`agent2_w75_radius_twelve_yaw25_result.json`](../agent2_colab_explorer/agent2_w75_radius_twelve_yaw25_result.json)
- Progress: [`agent2_w75_radius_twelve_yaw25_progress.json`](../agent2_colab_explorer/agent2_w75_radius_twelve_yaw25_progress.json)
- Script: [`agent2_w75_radius_twelve_yaw25.py`](../../scripts/agent2_research/agent2_w75_radius_twelve_yaw25.py)
