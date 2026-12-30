# W142 report: cross-view residual as a per-view surface-error signal

## Result

Completed on Colab Pro NVIDIA L4 in 98.926 seconds. All 232 RDF-232 subjects × five views were scored (1,160 single-view meshes); 10,000 subject-block bootstrap resamples were used. Every guarded mesh retained zero triangle flips.

Within-subject-centered Spearman correlation between normalized cross-view landmark residual and single-view exact scan RMS was **−0.7064** [95% CI −0.7363, −0.6753]. The deterministic within-subject permuted-residual null was 0.0663 [−0.0038, +0.1349]. Matched-minus-null correlation was −0.7727 [−0.8484, −0.6946]. Higher residual therefore predicted lower, not higher, single-view scan error in this development cohort.

## Decision

Reject the interpretation of this residual as a reliability penalty. The association is consistent with cross-view difference marking useful view information, but it does not establish that weighting such views improves fused reconstruction. W143 will test that distinct, preregistered hypothesis against uniform fusion and a within-subject weight permutation.

## Evidence

- Protocol: `artifacts/agent2_research/W142_PROTOCOL.md`
- Result: `artifacts/agent2_colab_explorer/agent2_w142_crossview_residual_surface_error_association_result.json`
- Runner: `research/agent2_w142_crossview_residual_surface_error_association.py`
- Job: `20261229_040514_agent2_w142_crossview_residual_surface_error_association` (exit 0)
