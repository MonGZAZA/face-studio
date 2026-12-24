# Yaw-symmetric endpoint head ablation

This is a controlled follow-up to the yaw-ordered endpoint head. The earlier
head regresses 12 endpoint-coordinate corrections from the full 40-value
five-view residual vector. Because the real training cohort contains only nine
subjects, this ablation compresses the residuals before fitting:

- per-endpoint residual mean;
- signed-yaw slope;
- frontal-view residual;
- residual spread; and
- symmetric/antisymmetric outer- and inner-view terms.

The target, detector, UVFaceFusion mesh, five input photos, training cohort,
leave-one-subject-out folds, ridge grid, Pan Shot transfer cohort and MAPE
definition are unchanged from `score_endpoint_yaw_ordered.py`. No Pan Shot
truth is used for fitting or model selection.

## Executed result

| Method | Features | Real training subjects | Pan Shot MAPE | Difference vs original |
|---|---:|---:|---:|---:|
| Original Face Studio | production replay | — | 16.3379% | reference |
| Yaw-ordered endpoint head | 41 raw residual features | 9 | 14.7420% | −1.5959 pp |
| Yaw-symmetric endpoint head | 65 compressed features | 9 | 17.0384% | +0.7005 pp |

The compact representation worsened the Pan Shot result. This is a negative
result, not evidence that symmetry-aware compression improves accuracy. It
supports retaining the original pipeline for production and treating the
endpoint head as an open research direction requiring a larger scan-supervised
training cohort.

The machine-readable output is
`research-data/endpoint-symmetry-head.json` and the implementation is
`research/score_endpoint_symmetry_head.py`.
