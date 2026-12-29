# W148 protocol: signed-ratio-error direction diagnostic

## Question

Does W143's fixed weighting move barycentric ratio error toward the target for subjects whose raw ratio is overestimated, but away from the target for subjects whose raw ratio is underestimated (or vice versa)?

## Frozen grouping and comparison

Use the same raw and W143 distinct-weighted guarded meshes as W147. For each subject, define signed raw residual `log(rawRatio / targetBaryRatio)`. Freeze two groups by its sign (`> 0` overestimated, `< 0` underestimated); report any exact-zero cases separately. The target-derived grouping is diagnostic only and cannot enter fusion or candidate selection.

## Metrics and uncertainty

Within each frozen sign group, report subject count and paired weighted-minus-raw changes in signed log-ratio residual, absolute `baryRef` APE, exact 5,023-triangle scan RMS, and whole/nose error. Use 10,000 paired subject bootstrap resamples within each group and a bootstrap CI for the between-group difference in `baryRef` APE change. Also report the aggregate W147 contrast and zero retained flips. Do not tune group thresholds, weights, or the gate.

## Scope

RDF-232 development diagnostic only. RDF-11 and all external cohorts remain closed. Run on the Colab Pro NVIDIA L4 bridge. No subgroup candidate or production claim.

## Motivation

W147 found a systematic denominator-edge correction and improved mean signed log-ratio residual, but aggregate absolute `baryRef` APE had a CI crossing zero. This diagnostic tests for opposing subject-level correction directions without selecting a subgroup model. See [`W147_REPORT.md`](W147_REPORT.md).
