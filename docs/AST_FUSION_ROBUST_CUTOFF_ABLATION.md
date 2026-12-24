# AST-Face Robust Fusion Cutoff Ablation

## Question

Can a much tighter Huber cutoff reduce multi-view reconstruction error, and can stronger or region-specific nasal evidence avoid losing nose shape?

## Protocol

- Dataset: the frozen five-photo AST-Face replay, 96 subjects.
- Evaluation: seven subject-disjoint folds (`subject ID mod 7`). Each fold selected a setting using only the other six folds, then scored the held-out subjects.
- Alignment: one rigid fit using seven fixed landmarks; no scale fit and no ICP.
- Metrics: corresponding-vertex error and fixed eye, nose, and lower-face regions; facial measurement errors are reported separately.
- The existing default cutoff is 2 robust standard deviations. Candidate experiments use 0.01 globally, with either extra nasal landmark weights or local nasal cutoff scales.

## Results

The global 0.01 cutoff reduced mean whole-mesh error from 4.569 to 4.222 mm (paired change -0.347 mm; 95% subject bootstrap interval -0.379 to -0.316). Lower-face error fell from 7.670 to 6.391 mm. Nose-region error rose from 2.646 to 3.533 mm.

Two nasal safeguards were evaluated. Multiplying the selected nose landmark weights up to 128 still left nose-region error at 3.302 mm. Giving nasal vertices their own robust cutoff, while keeping 0.01 elsewhere, selected the smallest tested nasal cutoff (0.025) in every fold; nose-region error was 3.498 mm. Neither safeguard recovered the default nose accuracy. The global low cutoff also did not yield a clear improvement in alar-width error.

## Interpretation

The low cutoff appears to shrink noisy vertices toward the canonical prior. That helps the whole mesh and lower face on this controlled replay, while flattening or misplacing nasal detail. The nasal weighting and local-cutoff variants do not resolve that tradeoff. This is a mixed research result, not evidence that the reconstruction is more accurate for phone captures or independent scans.

The default remains unchanged. The array-valued cutoff is an optional experimental API in `src/reconstruct/fusion.ts`; no application flow uses it. The prediction files and generated build output are local research artifacts under ignored `research-data/` and `work/` directories.

## Reproduction

Run `node research/run_ast_fusion_robust_threshold.mjs` followed by `python research/score_ast_fusion_robust_threshold.py` for the global cutoff sweep. Run `node research/run_ast_fusion_regional_robustness.mjs` followed by `python research/score_ast_fusion_regional_robustness.py` for the landmark-weight safeguard. Run `node research/run_ast_fusion_local_cutoff.mjs` followed by `python research/score_ast_fusion_local_cutoff.py` for the regional cutoff safeguard.

These are research runners, not unit tests. No external scan accuracy claim is made because this experiment uses AST-Face's registered reference meshes and does not test phone-to-scan transfer.
