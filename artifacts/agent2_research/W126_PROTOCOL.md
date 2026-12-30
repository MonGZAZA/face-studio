# W126 protocol: `refRatio` versus `baryRef` target disagreement audit

## Question

How different are the per-subject target ratios used by `refRatio` and `baryRef`, and does that target disagreement track the W125 post-fusion anchor candidate's paired per-subject change in either ratio APE?

## Frozen analysis

Use only the existing RDF-232 geometric cache and W125 per-subject result. For each subject, derive the barycentric target ratio from `tr_b_target` using vertices 129, 358, 133, and 362; compare it to the stored `tr_b_ref_ratio`. Report signed and absolute relative target disagreement. Join W125 post-fusion candidate and raw per-subject ratio APEs by subject ID, then report paired mean differences and Spearman associations with target disagreement. No parameter fitting, subgroup-based retuning, new candidate selection, or outcome-driven exclusions.

## Statistics and limits

Use all 232 subjects and 10,000 subject bootstrap resamples for the mean signed/absolute target disagreement, candidate-minus-raw APE differences, and Spearman association CIs. Report medians, quartiles, sign counts, and exact cache provenance. RDF-11 and established external cohorts remain unopened. This is a metric-definition diagnostic; it cannot validate a model candidate or replace the frozen W125 gate.

## Compute

Run on Colab Pro NVIDIA L4 through `research/colab_bridge.py`, with no new data or weights downloaded.
