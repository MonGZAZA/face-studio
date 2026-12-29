# W142 protocol: cross-view consistency as a per-view surface-error signal

## Question and hypothesis

Does the frozen W141 per-view normalized cross-view landmark residual positively predict the exact scan RMS of a `fuseShape` mesh reconstructed from that one RGB view alone, within a subject, and outperform a fixed within-subject residual permutation null?

## Frozen analysis

Use W124's five `raw` landmark inputs and dimensions for every RDF-232 subject. Recompute the W141 residual exactly: align the other four views to each held-out view using the eight fixed upper-face anchors; take the median 2D pointwise consensus residual over 468 landmarks; normalize by that view's interocular pixel distance. Do not compute or apply reliability weights.

Run the existing Face Studio `fuseShape` path separately on each of the five single-view inputs, with weight 1.0 and the frozen production priors. Apply the same B0-relative topology guard. Compare each guarded mesh with its subject's exact scan using the W125 5,023-triangle scan RMS implementation. No view selection or missing-view replacement.

## Statistic and control

Within each subject, center the five residuals and five per-view scan RMS values by their subject means. Compute pooled Spearman correlation over the 1,160 centered view observations. Construct one deterministic within-subject permutation null by permuting the five residuals separately for each subject with seed 2026142. Report matched and null correlations and their paired difference using 10,000 subject-cluster bootstrap resamples, resampling complete five-view subject blocks. Also report missingness and retained triangle flips.

## Decision boundary

A positive result requires the matched residual-error correlation's bootstrap 95% CI to be entirely above zero and the matched-minus-permuted correlation CI to be entirely above zero. Otherwise conclude that this residual is not validated as a per-view surface-quality proxy on RDF-232. No thresholds, weights, or models are fitted. RDF-11 and all external cohorts remain closed; no production changes or promotion claim.
