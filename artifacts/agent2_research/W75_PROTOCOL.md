# W75 — Radius twelve at 25° yaw

## Hypothesis

With the yaw gap fixed at 25°, increasing local temporal radius from eight to twelve steps will lift support beyond W74's 78.10% while preserving the exact-surface benefit. This tests the last prespecified widening in this local-burst sweep; no production claim follows.

## Comparisons

- Same RDF-232 synthetic fixed-photo trajectories and five uniform selected views.
- Compare raw; W70 radius two/7.5°; W71 radius four/7.5°; W72 radius four/15°; W73 radius four/25°; W74 radius eight/25°; W75 radius twelve/25°; and a matched nonlocal control (`|dt|>=14`, yaw gap `<=25°`).
- Keep distinct-source requirement, at most two neighbors, similarity alignment, pointwise median, selected-view z, current reconstruction, exact scan scoring, B0-relative topology and paired 10,000-subject bootstrap fixed.
- Each method sends exactly five RGB-derived keyframes to reconstruction; no calibration, depth or camera identifiers.

## Metrics and gate

Report whole/nose RMSE, exact 5,023-scan RMS, `refRatio` APE, `baryRef` APE, `tgtRatio`, local/control support and retained triangle flips. Bootstrap candidate-minus-raw, candidate-minus-W72, candidate-minus-W74 and candidate-minus-nonlocal.

Pass only if support >=90%; scan CIs favor W75 over raw, W74 and nonlocal; whole/nose upper CIs <= +0.05 mm; neither ratio APE has a clear regression; and zero flips remain. Otherwise reject. No live phone-video or production inference from this synthetic sweep.

## Budget

One Colab Pro NVIDIA L4 run, existing staged data and packages only.

## Outcome

Completed, exit 0, 448.16 s. Radius 12 was numerically identical to W74 radius 8 across all reported endpoints, so it did not add scan improvement. Support remained 906/1,160 (78.10%), below the 90% gate; overall gate failed and no promotion was made. Zero flips across 1,856 checked meshes. Full results and synthetic/live claim boundary: [`W75_REPORT.md`](W75_REPORT.md).
