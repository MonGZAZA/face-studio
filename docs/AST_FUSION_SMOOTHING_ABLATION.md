# Subject-held-out mesh smoothing ablation

## Question

Does stronger smoothing of the fused mesh's displacement from the canonical
face improve reconstruction accuracy without damaging the nose?

## AST-Face selection and evaluation

I replayed the exact frozen five-photo AST-Face inputs for 96 subjects and
scored against their registered 468-point meshes. The candidate grid was
`{0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1}`. Smoothing is the one-pass
adjacency average already implemented in `fuseShape`; 0.5 is the current
default. Seven subject folds selected smoothing by minimizing the training
mean of whole-mesh and nose-region corresponding-vertex error. The held-out
fold was not used for selection.

Every fold selected full smoothing (1.0). On held-out subjects, relative to
the current 0.5 default:

| Metric | Default 0.5 | Selected 1.0 | Paired change (95% subject bootstrap CI) |
|---|---:|---:|---:|
| Whole mesh vertex error | 4.569 mm | 4.384 mm | -0.185 mm [-0.193, -0.178] |
| Nose-region vertex error | 2.646 mm | 2.698 mm | +0.052 mm [+0.016, +0.087] |
| Eye-region vertex error | 3.470 mm | 3.200 mm | -0.271 mm [-0.290, -0.251] |
| Lower-face vertex error | 7.670 mm | 7.572 mm | -0.098 mm [-0.134, -0.061] |
| Alar-width absolute error | 1.646 mm | 1.616 mm | -0.031 mm [-0.116, +0.056] |
| Nose-length absolute error | 4.458 mm | 4.028 mm | -0.430 mm [-0.447, -0.413] |
| Nasal-height absolute error | 5.340 mm | 4.382 mm | -0.958 mm [-0.975, -0.941] |
| Alar/inner-eye ratio MAPE | 14.214% | 12.429% | -1.785 pp [-1.872, -1.680] |

This is a real controlled-dataset improvement on the selected point and ratio
metrics, with a small but statistically consistent increase in nose-region
vertex error. The grid did not include smoothing values above 1.0 or a
multi-pass operator; none were considered after the endpoint was selected.

## Independent 3dMDLab transfer

Without changing the selected value, I reran `fuseShape` on the exact two
photos for each of four iBUG 3dMDLab subjects. The recomputed 0.5 outputs
matched the frozen baseline meshes exactly (maximum vertex-coordinate
difference 0 cm). The eight scan references were excluded from fitting and
selection.

| Metric | Default 0.5 | Frozen 1.0 | Paired change (95% subject bootstrap CI) |
|---|---:|---:|---:|
| Alar/inner-eye ratio MAPE | 6.824% | 6.244% | -0.580 pp [-1.168, +0.196] |
| Nose surface error | 8.146 %IWD | 8.202 %IWD | +0.056 [-0.129, +0.208] |
| Central-face surface error | 21.010 %IWD | 20.902 %IWD | -0.108 [-0.179, -0.055] |
| Nose-length landmark error | 46.130 %IWD | 46.718 %IWD | +0.588 [+0.313, +0.862] |
| Nasal-height landmark error | 12.033 %IWD | 14.448 %IWD | +2.415 [+2.156, +2.674] |
| Tip-protrusion landmark error | 22.001 %IWD | 21.934 %IWD | -0.067 [-0.259, +0.076] |

Global 1.0 transfers only as a mixed tradeoff: central-face surface error
improves, while nose length and nasal height get worse on all four subjects.
The ratio point estimate is lower, but its uncertainty includes no change.

## Localized smoothing follow-up

The first localized analysis interpolated the globally unsmoothed and fully
smoothed output meshes after `fuseShape` returned. That is not equivalent to
passing a per-vertex coefficient into the smoother because `fuseShape` then
performs a final gauge alignment, which depends on the regional candidate. I
corrected the experiment to run each local candidate through the actual
per-vertex smoothing option and recomputed all AST and 3dMDLab results. The
earlier localized metrics below are superseded. Global scalar smoothing
results above are unchanged.

The corrected grid directly passed a per-vertex coefficient array to
`fuseShape`: global smoothing 1.0, with a separately selected local alpha at
the 12 nose landmarks `{168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327}` or
their one- and two-ring neighborhoods. Fold selection chose the zero-ring
landmark-only alpha 0.75 in six folds and global 1.0 in one fold. Selection on
all 96 AST identities also chose zero-ring alpha 0.75, which was frozen before
external transfer.

On 96 held-out AST-Face subjects, compared with default scalar 0.5, the
nested-fold candidate reached 4.392 mm whole-mesh error (paired change
-0.177 mm; 95% CI [-0.185, -0.170]), 2.691 mm nose-region error (+0.045 mm;
[+0.020, +0.070]), and 13.047% ratio MAPE (-1.168 pp; [-1.241, -1.092]).
Nose-length and nasal-height errors fell by 0.329 mm and 0.638 mm. The
whole-mesh and ratio gains are clear on this controlled cohort, while the
landmark-only local setting increases nose-region vertex error.

On the same four 3dMDLab subjects/eight scans, compared with the exact
Face Studio 0.5 baseline, the corrected frozen candidate changed:

| Metric | Default 0.5 | Local 0.5, global 1.0 | Paired change (95% subject bootstrap CI) |
|---|---:|---:|---:|
| Alar/inner-eye ratio MAPE | 6.824% | 6.460% | -0.364 pp [-0.714, -0.078] |
| Nose surface error | 8.146 %IWD | 8.208 %IWD | +0.061 [-0.118, +0.209] |
| Central-face surface error | 21.010 %IWD | 20.904 %IWD | -0.106 [-0.174, -0.053] |
| Nose-length landmark error | 46.130 %IWD | 46.302 %IWD | +0.172 [-0.004, +0.348] |
| Nasal-height landmark error | 12.033 %IWD | 13.102 %IWD | +1.070 [+0.895, +1.245] |
| Tip-protrusion landmark error | 22.001 %IWD | 21.818 %IWD | -0.183 [-0.340, -0.061] |

All four subjects improved on ratio, central-face surface, and tip
protrusion. Nasal-height error worsened on all four, nose-length change was
uncertain, and nose-surface error had a small uncertain regression. This is
mixed external transfer on four subjects, not a general reconstruction
upgrade. Keep the candidate research-only and retain the current 0.5
production default until larger, diverse scan evaluations confirm the joint
geometry and measurement gain.

## Reproduction

```text
node research/run_ast_fusion_smoothing.mjs
python research/score_ast_fusion_smoothing.py
node research/run_3dmdlab_smoothing_transfer.mjs
python research/score_3dmdlab_smoothing_transfer.py
```

Machine-readable predictions and scores are ignored under `research-data/`:
`ast-fusion-smoothing-predictions.json`,
`ast-fusion-smoothing-results.json`,
`3dmdlab-smoothing-transfer-predictions.json`, and
`3dmdlab-smoothing-transfer-score.json`.
