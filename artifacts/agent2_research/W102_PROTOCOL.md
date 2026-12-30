# W102 protocol: non-nasal support for the fold-mean correction

**Status: completed.** The frozen non-nasal arm reduced scan RMS by 0.377 mm [−0.405, −0.348], improved whole RMSE and `refRatio`, held nose RMSE exactly fixed, and retained zero flips. See [`W102_REPORT.md`](W102_REPORT.md). It proceeds to one locked RDF-11 check only.

## Question

Does the W99 train-fold mean residual retain any exact scan-surface gain on v11.2 OOF when its correction is forced to zero on the complete topology-labeled nose region, eliminating W101's nasal regression by construction?

## Frozen design

- Use the same W100 v11.2 OOF cache, W3 raw OOF cache, geometric/scan caches, exact topology, W3 fold assignments, screened beta 0.05 operator, 0.15 cm per-vertex cap, and topology guard as W101.
- Estimate each correction from W3 training identities only. After smoothing and vertex capping, set every vertex with `region_labels == 3` to exactly zero correction. Transfer the remaining delta to the matching v11.2 OOF subjects and apply the existing zero-flip guard.
- Compare against v11.2 on whole-face, nose, exact 5,023-triangle scan RMS, `refRatio` APE, and `baryRef` APE with 10,000 paired subject-bootstrap resamples. No RDF-11 or external targets.
- No beta, mask, or correction-strength sweep. The region and all settings are fixed before this run.

## Gate

Report the scan-surface interval and all clinical/ratio endpoints. Nose RMSE should be unchanged by the forced-zero nasal correction, and retained flips must be zero. A scan gain alone does not pass if whole-face or ratio endpoints materially regress. Even a pass is RDF-232 development evidence only and cannot promote a production model.
