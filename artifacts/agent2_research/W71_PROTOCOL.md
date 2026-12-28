# W71 — Wider local temporal window

## Motivation and hypothesis

W70 showed a promising local-vs-nonlocal exact-surface difference, but qualifying local neighbors existed in only 29.91% of keyframe slots. Test whether expanding the local time radius from two to four trajectory steps raises support without losing geometric benefit. Keep the yaw gap fixed at 7.5 degrees and the per-keyframe neighbor cap fixed at two.

## Fixed input and comparisons

- Existing RDF-232 synthetic 30-step source-photo trajectories, with the same deterministic scale/blur/eye-line stress as W70. These are not live smartphone recordings.
- Preserve the five uniform selected timestamps and exactly five RGB-derived views passed to each reconstruction.
- Reuse the same detector, eight-anchor 2D similarity alignment, median operator, selected-frame z, reconstruction, scoring and topology guard as W70.
- Compare raw five-view input, W70 radius-two local policy, W71 radius-four local policy, and count-matched yaw-close nonlocal controls. W71 local rule is distinct source, `|dt|<=4`, yaw gap `<=7.5°`, at most two neighbors. Its nonlocal control uses the same neighbor count, yaw gap, and `|dt|>=6`.
- No camera IDs, extrinsics, calibration, depth, cross-subject fitting, or threshold fitting enter inference.

## Endpoints and decision

Report whole 468-landmark RMSE, nose RMSE, exact predicted-to-registered 5,023-triangle surface RMS, `refRatio` APE, `baryRef` APE and predicted `tgtRatio`. Use 10,000 paired subject bootstrap resamples for W71-minus-raw, W70-minus-raw, W71-minus-nonlocal, and W71-minus-W70. Report neighbor support, all per-subject metrics, and exact retained triangle flips.

Pass only if W71 local support is at least 90% of slots; scan RMS CI upper bounds are below zero against raw and its nonlocal control; whole and nose upper bounds are no greater than +0.05 mm; neither ratio APE shows a clear regression; and zero triangle flips remain. Otherwise reject this setting. A result applies only to the synthetic fixed-photo sweep and cannot promote production behavior.

## Execution budget

One Colab Pro NVIDIA L4 run using existing staged data, installed runtime dependency, and checksum-verified FaceLandmarker asset. No new dataset download, training, RDF-11 tuning, or external-cohort fitting.

## Outcome

The L4 run completed with zero retained flips across 928 meshes. Radius four improved scan RMS by 0.664 mm vs raw (95% CI [−0.883, −0.466]), 0.244 mm vs W70 radius two ([−0.374, −0.129]), and 0.449 mm vs the nonlocal control ([−0.618, −0.297]). Support rose to 410/1,160 slots (35.34%) but remained below the 90% gate, so the setting was not promoted. Full results are in [`W71_REPORT.md`](W71_REPORT.md).
