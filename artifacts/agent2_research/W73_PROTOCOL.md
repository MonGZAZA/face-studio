# W73 — Further yaw tolerance

## Motivation and hypothesis

W72's 15° tolerance increased support to 56.72% while preserving a significant scan benefit over W71 and the count-matched nonlocal control. Test a single further change: 25° tolerance at the same four-step radius. Keep the two-neighbor maximum and distinct-source rule fixed.

## Comparisons

- Same RDF-232 subjects, 30-step synthetic fixed-source-photo trajectories, and five uniform keyframes.
- Reconstruct raw, W70 radius-two/7.5°, W71 radius-four/7.5°, W72 radius-four/15°, and W73 radius-four/25° policies, plus a count-matched W73 nonlocal control (`|dt|>=6`, yaw gap `<=25°`).
- Keep eight-anchor similarity alignment, pointwise median, selected-frame z, existing `fuseShape`, exact registered-scan metric and B0-relative topology guard unchanged.
- Every reconstruction receives exactly five RGB-derived landmark views. No camera IDs, calibration, depth, or cross-subject fitting.

## Metrics and gate

Report whole/nose RMSE, exact scan RMS, `refRatio` APE, `baryRef` APE, predicted `tgtRatio`, support and retained flips. Use 10,000 paired subject-bootstrap resamples for W73-minus-raw, W73-minus-W70, W73-minus-W71, W73-minus-W72 and W73-minus-nonlocal.

Pass only if W73 support reaches 90%; scan RMS CIs favor it over raw, W72 and nonlocal; whole and nose upper CIs are <= +0.05 mm; neither ratio APE has a clear regression; and zero triangle flips remain. Otherwise reject this yaw tolerance. This synthetic fixed-photo experiment cannot establish live phone-video performance or promote production.

## Budget

One Colab Pro NVIDIA L4 run; existing Colab staged data, packages and checksum-verified detector model only. No new dataset download or training.

## Outcome

Completed on L4 with zero retained flips across 1,392 meshes. Support increased to 845/1,160 slots (72.84%), up from 56.72%, but stayed below 90%. W73 improved scan RMS over raw by 0.838 mm (95% CI [−1.117, −0.558]) and over nonlocal by 0.401 mm ([−0.649, −0.148]); compared with W72, the scan delta was +0.144 mm ([−0.024, +0.317]) and whole/nose errors were significantly higher. Overall gate failed; no promotion. See [`W73_REPORT.md`](W73_REPORT.md).
