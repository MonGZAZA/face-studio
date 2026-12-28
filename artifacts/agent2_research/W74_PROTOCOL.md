# W74 — Wider temporal radius at 25° yaw

## Motivation and hypothesis

W73 support reached 72.84% at radius four and 25° yaw, but it did not preserve W72 whole/nose accuracy. Test whether a radius of eight at the same yaw tolerance yields the remaining support needed while avoiding further geometry loss. Only temporal radius changes.

## Comparisons

- Same 232 RDF subjects, synthetic 30-step fixed-photo trajectories, and five uniform selected views.
- Compare raw; W70 (radius 2, 7.5°); W71 (radius 4, 7.5°); W72 (radius 4, 15°); W73 (radius 4, 25°); W74 candidate (radius 8, 25°); and a count-matched W74 nonlocal control (`|dt|>=10`, yaw gap `<=25°`).
- Keep distinct-source requirement, max two neighbors per selected view, eight-anchor similarity alignment, pointwise median and selected-view z fixed. Use the same reconstruction, exact registered scan scorer, B0-relative topology guard and paired 10,000 subject bootstrap.
- Every method still reconstructs exactly five RGB-derived views; no calibration, depth, camera IDs, or cross-subject fitting.

## Endpoints and gate

Report whole/nose RMSE, exact 5,023-scan RMS, `refRatio` APE, `baryRef` APE, `tgtRatio`, support and triangle flips. Bootstrap W74-minus-raw, W74-minus-W72, W74-minus-W73 and W74-minus-nonlocal pairs.

Pass only if support reaches 90%; scan RMS CIs favor W74 over raw, W73 and nonlocal; whole/nose upper CIs <= +0.05 mm; no clear ratio regression; and zero flips remain. Otherwise reject this radius. Fixed-photo synthetic evidence cannot establish live phone-video performance or authorize a production change.

## Budget

One Colab Pro NVIDIA L4 run using already staged data and packages. No new download or training.

## Outcome

Completed on L4 with zero flips across 1,624 meshes. Support reached 906/1,160 (78.10%), below the 90% gate. Exact scan RMS improved by 1.121 mm vs raw (95% CI [−1.419, −0.813]), 0.283 mm vs W73 ([−0.396, −0.177]), and 0.615 mm vs nonlocal ([−0.855, −0.376]); difference vs W72 was inconclusive (−0.138 mm, CI [−0.335, +0.054]). Overall gate failed; no promotion. See [`W74_REPORT.md`](W74_REPORT.md).
