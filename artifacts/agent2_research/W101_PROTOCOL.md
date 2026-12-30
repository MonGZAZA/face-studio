# W101 protocol: paired transfer of W3 residual controls onto v11.2

**Status: completed.** See [`W101_REPORT.md`](W101_REPORT.md). Both transferred arms improved scan RMS but significantly regressed nose RMSE and therefore failed the development gate.

## Question

Do the W3 matched SH9 correction or its W99 train-fold mean-only control improve the exact current CGF-v11.2 RDF-232 OOF meshes when their frozen mesh deltas are transferred onto v11.2 predictions?

The first attempt failed the preflight because fold maps differed; the second stopped before scoring on a NumPy/Torch guard-interface mismatch. These attempts produced no scored metrics. The corrected retry converts the candidate and baseline arrays to the guard's required NumPy format.

## Frozen design

- Use the W100 exact v11.2 OOF cache, W3 frozen RDF-232 raw/candidate cache, geometric cache, exact 5,023-triangle scan cache, and canonical 468-vertex topology. Require identical subject IDs and targets and five valid subject-disjoint folds in each cache before scoring. The v11.2 and W3 fold maps may differ because their frozen seeds differ; each transferred candidate remains out of fold for its subject, and paired metrics use the same subjects and targets.
- Transfer the W3 matched delta (`candidate - W3 raw`) to v11.2 held-out predictions. Separately recompute W99's fold-training-only mean residual from W3 raw and targets, then apply the same screened beta 0.05 operator and 0.15 cm per-vertex cap. Both arms use the exact topology guard against v11.2. The fold mean must exclude each held-out subject.
- Score v11.2 raw, matched-delta transfer, and mean-only transfer on whole-face RMSE, nose RMSE, exact prediction-to-scan RMS, `refRatio` APE and `baryRef` APE. Use 10,000 paired subject bootstrap resamples for both candidate-minus-v11.2 and matched-minus-mean-only. Require zero retained flips for both candidates.
- RDF-11 and all external cohorts remain unopened. No production files or weights are changed.

## Gate

Report every endpoint, confidence interval, topology count, identity/fold verification, source/cache hashes and all failed attempts. A development win requires zero flips, scan improvement CI wholly below zero, and no material whole/nose or ratio regression. This RDF-232 transfer experiment can only nominate a frozen candidate for later locked/external evaluation; it cannot authorize production promotion.
