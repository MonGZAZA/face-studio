# Phone-cohort transfer of five-view fusion smoothing

## Question

Does the AST-Face-selected local smoothing pattern improve the five-view app reconstruction on held-out phone captures? The current `fuseShape` worktree adds a per-vertex smoothing input. AST-Face's seven-fold subject-disjoint outer evaluation selected smoothing 1.0 generally and 0.75 at the 12 indexed nose vertices in six folds, with global 1.0 in the seventh. The candidate was frozen as `AST-selected-regional` before this transfer check.

## Evidence

The five-view input replays were fused with the current worktree implementation. The unchanged Face Studio production estimates are the paired reference. The two Pan Shot cohorts contain 9 and 6 disjoint subjects. The saved evaluator also swept global smoothing values for context, so those sweep results are exploratory and are not treated as an unbiased selection.

| Cohort | Original app MAPE | AST-selected regional MAPE | Paired change | 95% subject-bootstrap CI |
|---|---:|---:|---:|---:|
| Pan Shot final (n=9) | 16.338% | 16.479% | +0.141 pp | [-0.072, +0.343] |
| Pan Shot fresh (n=6) | 13.139% | 14.210% | +1.071 pp | [-0.562, +2.225] |
| Combined disjoint subjects (n=15) | 15.058% | 15.571% | +0.513 pp | [-0.161, +1.141] |

The exact AST-selected pattern did not transfer: it was worse at the point estimate on both phone cohorts, but the pooled interval includes zero, so the size of the transfer regression remains uncertain. Global smoothing 0.5 reproduces the existing regional-weight audit values (15.992% on Pan Shot final, 13.815% on fresh) and likewise does not help the combined 15-subject set. Global smoothing 0.0 shows a final-cohort gain but is essentially tied on fresh captures; because the parameter grid was inspected on these same subjects, that post-hoc setting is exploratory and not a candidate to promote.

## Decision

Do not change the production smoothing default based on this experiment. This is a ratio-only phone-photo check: the references are capture-specific depth/eye measurements, not full independent scans, and the cohorts are small. It does, however, answer the transfer question for the current AST-selected regional setting: synthetic registered-mesh gains do not carry over to these phone captures.

Reproduce with `node research/score_pan_shot_fusion_smoothing_transfer.mjs`. Per-subject predictions, all grid settings, paired intervals, and pooled results are in `research-data/pan-shot-fusion-smoothing-transfer.json`.

