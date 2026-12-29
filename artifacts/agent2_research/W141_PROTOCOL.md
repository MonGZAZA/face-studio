# W141 protocol: input-derived cross-view landmark reliability weights

## Question and hypothesis

Can a deterministic per-view reliability weight derived only from the five RGB-view landmark inputs improve the exact RDF-232 surface/ratio gate over uniform weights, while beating a within-subject permuted-weight null?

## Frozen construction

Use the five `raw` 468-point landmark arrays and dimensions from each W124 RDF-232 subject. For each view, similarity-align the other four views into that view using the existing fixed eight upper-face anchors. Compute the view's reliability residual as the median 2D landmark distance from its points to the aligned four-view pointwise median, normalized by that view's interocular pixel distance. Convert the five residuals to weights with `exp(-r / median(r))`, then normalize weights to mean one and clip to [0.5, 2.0]. If a subject has a non-finite or zero scale, fail the run; do not add a fallback or tune a scale.

Run the existing Face Studio `fuseShape` path with the weighted five-view inputs. Normalize weights to mean one, then clip once to [0.5, 2.0] with no subsequent renormalization. Compare to the same raw five views with uniform weights and to a deterministic within-subject permutation of the five derived weights (fixed seed 2026141). Apply the same frozen topology guard to every arm.

## Evaluation and gate

Use all 232 RDF-232 subjects, exact 5,023-triangle scan RMS, whole and nose errors, both `refRatio` and `baryRef` APE, finite-view coverage, and retained triangle flips. Report 10,000-resample paired subject bootstrap 95% CIs for weighted-minus-uniform and weighted-minus-permuted-null. A pass requires scan and both ratio improvements, no significant regression in whole or nose, five finite views for all 232 subjects, zero retained flips, and improvement over the permuted null. No model fitting, hyperparameter search, or outcome-based change to the reliability rule.

## Boundaries

Development-only deterministic input weighting. RDF-11 and all external cohorts remain closed. No production changes or promotion claim. Run only on the Colab Pro L4 through `research/colab_bridge.py`; collect result JSON and incremental progress JSON.
