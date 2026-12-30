# W72 — Wider yaw tolerance

## Motivation and hypothesis

W71 increased the local time radius from two to four steps and improved exact surface RMS, but support reached only 35.34%. Test whether increasing the yaw-gap tolerance from 7.5° to 15° at the same four-step temporal radius raises support while preserving accuracy. Keep the distinct-source rule and two-neighbor cap fixed.

## Comparisons

- Same 232 RDF subjects and synthetic 30-step source-photo trajectories; same five uniform selected timestamps.
- Score raw five-view input; W70 (radius two, yaw 7.5°); W71 (radius four, yaw 7.5°); W72 candidate (radius four, yaw 15°); and W72 count-matched nonlocal control (radius gap at least six, yaw 15°).
- Apply the same eight-anchor similarity alignment, per-keyframe pointwise median, existing `fuseShape`, exact registered 5,023-triangle scoring, B0-relative topology guard and paired 10,000-subject bootstrap.
- Every reconstruction receives exactly five RGB-derived landmark views. No camera identifiers, calibration, depth, or cross-subject fitting enter inference.

## Endpoints and decision

Report whole and nose RMSE, exact scan RMS, `refRatio` APE, `baryRef` APE, predicted `tgtRatio`, support, and triangle flips. Bootstrap candidate-minus-raw, candidate-minus-W70, candidate-minus-W71 and candidate-minus-nonlocal pairs.

Pass only if support reaches 90%; exact scan RMS CIs favor W72 over raw, W71 and nonlocal; whole/nose upper bounds are <= +0.05 mm; neither ratio APE shows a clear regression; and retained triangle flips equal zero. Otherwise reject the setting. Evidence remains limited to fixed-photo synthetic resampling; no live-phone-video claim or production change.

## Budget

One Colab Pro NVIDIA L4 run. Reuse existing Colab-staged data, runtime dependencies and checksum-verified model. No dataset download, training, RDF-11 tuning, or external-cohort fitting.

## Outcome

W72 completed on L4. It lowered exact scan RMS by 0.982 mm vs raw (95% CI [−1.237, −0.728]), 0.318 mm vs W71 ([−0.514, −0.128]), and 0.599 mm vs the nonlocal control ([−0.813, −0.398]). Local support reached 658/1,160 slots (56.72%), still below the 90% gate. All 1,160 meshes retained zero flips. Overall gate failed; no promotion. Full results: [`W72_REPORT.md`](W72_REPORT.md).
