# W145 protocol: distinct-view weights against ten permutation nulls

## Hypothesis

W143's fixed input-derived weights improve exact surface RMS over uniform fusion and over the subject-wise mean of ten within-subject weight-permutation nulls, while satisfying the existing ratio, regional, and topology gates.

## Frozen intervention and nulls

Recompute W143 exactly from the cached five raw views: align each other view to the held-out view with the fixed eight upper-face anchors, use the median normalized 2D landmark residual, compute `exp(+r / median(r))`, normalize once to mean one, then clip once to `[0.5, 2.0]`. The candidate and fusion path are unchanged from W143. For each subject, create ten distinct nonidentity permutations of its five weights using deterministic seeds `20261451` through `20261460` plus the frozen subject row index. No anchor transfer, target, scan, ratio target, or outcome enters weights or fusion.

## Evaluation and gates

Use the 232 RDF-232 subjects and exactly five views. Score raw, distinct-weighted, and all ten null fusions through the same `fuseShape` path and B0-relative topology guard. Report exact 5,023-triangle scan RMS, whole/nose error, `refRatio` and `baryRef` APE, and `tgtRatio`. Use 10,000 paired subject-bootstrap resamples. Primary null contrast is candidate minus each subject's arithmetic mean across its ten null-arm metrics; also report each seed separately. Require scan improvement over raw and mean null, whole/nose noninferiority within 0.05 mm, no significant regression on either ratio APE, all five views finite, and zero retained triangle flips. No seed selection.

## Scope

Development-only. RDF-11, AST-Face, 3dMDLab, Multiface, Pan Shot, HSRD beyond the already opened pilot, and all other external cohorts stay closed. No production changes or promotion claim. Execute only through the Colab Pro NVIDIA L4 bridge and collect result/progress JSON.

## Pre-wave scout

See [`LITERATURE_SCOUT_W145_2026-12-29.md`](LITERATURE_SCOUT_W145_2026-12-29.md). Recent uncertainty-calibration and view-selection work is relevant conceptually but not a direct face-surface validation. No newly reviewed public dataset meets the current protocol and access requirements.
