# W146 protocol: fresh-seed null sensitivity for distinct-view weights

## Question

Does W143's fixed candidate retain its exact-surface advantage against a fresh block of 20 deterministic within-subject weight-permutation nulls, or was W145's narrow mean-null result sensitive to its ten selected null draws?

## Frozen candidate and nulls

Recompute the exact W143 candidate: align the other four views by the fixed upper-face anchors, form the median normalized 2D residual, compute `exp(+r / median(r))`, normalize once to mean one, then clip once to `[0.5, 2.0]`. Do not change fusion, guard, or candidate. Generate 20 distinct nonidentity permutations per subject with seeds `20261461` through `20261480`, offset by frozen RDF-232 row index. No anchor transfer or target/scan access in candidate construction.

## Evaluation and gates

Score raw, the fixed weighted candidate, and each of 20 null arms on all 232 RDF-232 subjects and exactly five views. Use the exact 5,023-triangle scan RMS, whole/nose error, `refRatio` and `baryRef` APE, and 10,000 paired subject-bootstrap resamples. Primary null comparison is weighted candidate minus the subject-wise mean of the 20 null metrics; report all individual null contrasts. Keep W145's gates unchanged: scan gain over raw and mean null; whole/nose noninferiority within 0.05 mm; both ratio APE CIs upper bounds at or below zero; all inputs finite; zero retained triangle flips. No seed selection or gate relaxation.

## Scope

RDF-232 development only. RDF-11, HSRD beyond the already-opened pilot, and every external cohort remain closed. Colab Pro NVIDIA L4 only. No production change or promotion claim.

## Motivation

W145's candidate-minus-mean-of-ten-null scan CI was [−0.25863, −0.00023] mm, but only three individual null contrasts were significant and the ratio gate remained unresolved. A fresh 20-seed block is a predeclared sensitivity check, not an alternate candidate search. See [`W145_REPORT.md`](W145_REPORT.md).
