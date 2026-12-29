# W137 protocol: topology-guard minimum-Jacobian sensitivity audit

## Question

W133 showed the topology guard accounts for the W125 full-anchor scan gain, and W136's hybrid failed both ratio gates. W137 checks whether local-versus-full-anchor scan and ratio differences are stable across three prespecified topology-guard minimum-Jacobian thresholds.

## Frozen settings and arms

Use W124 cached raw/local fusions for all 232 RDF-232 subjects. For each threshold `min_ratio ∈ {0.05, 0.10, 0.20}`, apply the existing local-Jacobian guard (12 steps) separately to W77 local and the W125 full-anchor edit (copy raw positions at `[129,358,133,362]`). Do not change any other guard code, fit a threshold, or select a setting. Threshold 0.10 remains the original W125 condition; the other values are sensitivity checks only.

## Evaluation

At every threshold, report whole/nose RMSE, exact registered 5,023-triangle scan RMS, `refRatio` APE, `baryRef` APE, guard displacement retention, and flips. Report paired full-anchor-minus-local subject-bootstrap CIs (10,000 resamples) and across-threshold changes from the 0.10 result. Verify fixed subject order and finite metrics. No threshold selection or candidate promotion.

## Boundaries and execution

Development-only RDF-232 robustness audit. RDF-11 and external cohorts remain unopened. Run only on Colab Pro NVIDIA L4 via `research/colab_bridge.py`, using existing caches; no downloads.
