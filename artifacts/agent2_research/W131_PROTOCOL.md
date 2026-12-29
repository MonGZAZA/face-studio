# W131 protocol: anchor correction direction versus exact scan residual

## Question

W129 numerator-only transfer significantly regressed both ratio metrics; W130 denominator-only transfer improved `refRatio` but left `baryRef` inconclusive. W131 asks whether each raw-minus-local anchor displacement points toward or away from that anchor's nearest point on the registered scan, and whether raw is closer than local at each of the four ratio vertices.

## Frozen diagnostic

For every RDF-232 subject and anchor `[129,358,133,362]`, use only the cached raw and W77 local five-view fused positions as the two evaluated predictions. Query each position's exact nearest point on the registered 5,023-triangle scan. Define local-to-scan vector `q_local - local`, prediction displacement `raw - local`, their cosine, and the paired nearest-surface distance change `distance(raw, scan) - distance(local, scan)`. Negative distance change favors raw. This is an evaluation-only diagnostic: no mesh edits, thresholds, arm selection, or tuning are permitted.

## Statistics and boundaries

Report per-anchor and pooled subject-level means, fractions with positive alignment cosine and lower raw scan distance, plus 10,000-resample paired subject-bootstrap CIs. Verify all 232 subject IDs and zero non-finite values. Use only the existing RDF-232 development scans and cached fusions; keep RDF-11 and external cohorts unopened. This diagnostic makes no model or production claim.

## Execution

Run only on Colab Pro NVIDIA L4 through `research/colab_bridge.py`, with explicit result/progress collection. No new data downloads.
