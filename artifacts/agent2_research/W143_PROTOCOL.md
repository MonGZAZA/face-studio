# W143 protocol: upweighting cross-view-distinct landmark observations

## Hypothesis

W142 found that views with larger normalized residual to the aligned four-view consensus had lower single-view exact scan RMS within RDF-232 subjects. W143 tests whether a fixed weight that favors these more distinct views improves fused exact-surface accuracy over uniform weights and a deterministic within-subject permuted-weight null.

## Frozen construction

Use the five W124 `raw` 468-point RGB landmark inputs per RDF-232 subject. Compute each view's W142 residual using the fixed eight-anchor similarity alignment, median 2D landmark distance to the aligned four-view pointwise median, and normalization by interocular pixel distance. Convert residuals to weights as `exp(+r / median(r))`, normalize to mean one, then clip once to [0.5, 2.0]. No post-clip renormalization, learned coefficients, or outcome-based tuning. Fail on non-finite or zero subject residual scale.

Run the existing Face Studio `fuseShape` path on the weighted five views. Compare with uniform raw fusion and a deterministic within-subject permutation of the five weights (seed 2026143). Apply the same frozen B0-relative topology guard to all arms.

## Evaluation and gates

Use 232 RDF-232 subjects, exact 5,023-triangle scan RMS, whole and nose errors, `refRatio` APE, `baryRef` APE, and 10,000-resample paired subject bootstrap CIs. A pass requires scan and both ratio improvements over uniform, whole and nose noninferiority within 0.05 mm, scan improvement over the permuted null, and zero retained triangle flips. Report all outcomes whether or not the gates pass.

## Boundaries

Development-only test informed by W142. RDF-11 and all external cohorts remain closed. No production changes or promotion claim. Run on Colab Pro L4 through the bridge; collect result and incremental progress JSON.
