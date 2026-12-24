# RealDenseFace nasal-region weighting ablation

## Question

Can increasing the influence of calibrated dense multi-view UV observations near the nose improve nose measurements while preserving full-face geometry?

## Data and selection

- RealDenseFace-Ava256: 232 official training subjects for selection and 11 complete official validation subjects for held-out evaluation.
- The fitted output is a 468-vertex Face Studio-topology mesh. Nose width, nose length, nasal height and nose depth are computed from that same mesh.
- The existing calibrated reprojection fit was held fixed (prior strength 100, smoothness 0, UV residual cutoff .006, reprojection cutoff 16 px). The only changed term multiplies observation confidence by `1 + weight` within two mesh-edge rings around vertices 129, 358, 168, 4 and 2.
- Tested nasal weights: 0, .5, 1, 2, 4 and 8. Train-only selection used both mean four-anchor-aligned corresponding-vertex error and nose-width/inner-canthal ratio MAPE against the registered scan mapped to Face Studio topology.
- The 11 validation scans were not used to choose the weight. Their surface comparison uses the fixed four scan-derived anchors and symmetric surface distance; no free ICP.

## Training result

The selected nasal weight is 0 for both geometry and the mapped-target width ratio. Every nonzero setting was worse on both training criteria:

| Nasal weight | Aligned vertex error (mm) | Mapped nose-width ratio MAPE |
| ---: | ---: | ---: |
| 0 | 5.746 | 4.355% |
| 0.5 | 5.749 | 4.456% |
| 1 | 5.766 | 4.670% |
| 2 | 5.814 | 5.206% |
| 4 | 5.916 | 6.168% |
| 8 | 6.071 | 7.648% |

Thus the nose-local reweighting hypothesis is not supported by this experiment. The reason may be that the dense UV correspondences are biased around the nose endpoints, so emphasizing them strengthens the wrong local evidence. This explanation remains a hypothesis; the current ablation does not identify the source of the bias.

## Held-out comparison

Because weight 0 reproduces the already tested visibility/smooth refinement, the frozen validation result is the same as that baseline:

| Method | Whole-face surface error (mm) | Nose-width ratio MAPE |
| --- | ---: | ---: |
| Face Studio raw | 44.392 | 14.950% |
| Visibility/smooth fit (also nasal-weight selected) | 44.313 | 9.919% |
| UVFaceFusion | 43.543 | 7.823% |
| VGGT-Face | 44.506 | 12.932% |

Against raw Face Studio, the refinement changes surface error by -0.079 mm (paired bootstrap 95% interval -0.169 to +0.017) and width-ratio MAPE by -5.031 percentage points (interval -6.894 to -2.973). UVFaceFusion remains better on both point estimates: 0.770 mm lower surface error and 2.097 percentage points lower ratio MAPE. The latter paired interval spans zero (-2.093 to +7.093 pp), so this small validation cohort does not establish a significant ratio difference from UVFaceFusion.

Mapped-to-Face-Studio-topology nasal measurement MAE on the 11 validation subjects (mm):

| Mesh | Alar width | Nose length | Nasal height | Nose depth |
| --- | ---: | ---: | ---: | ---: |
| Face Studio raw | 2.619 | 4.060 | 2.802 | 13.324 |
| Visibility/smooth fit | 4.310 | 2.911 | 7.234 | 19.356 |

These mapped measurements are a secondary diagnostic, not equivalent to direct clinical landmarks on raw scans: the registered scan-to-Face-Studio topology transfer is uncertain. They show a trade-off: the fit helps nose length but worsens width, height and depth under this convention. The external scan-derived width ratio is reported separately above.

## Research implications

REALY evaluates nose-region reconstruction separately from other face regions, supporting a regional score alongside whole-face geometry. Its images are rendered from scans, however, so it is not a substitute for real-photo external validation. The NoW benchmark is a recognized real-image benchmark, but its public page says test ground-truth scans are not released; it cannot satisfy the current requirement for accessible 3D ground truth for local scoring. A 2025 modular evaluation study reports that ICP-based estimators can change rankings, reinforcing the choice to keep alignment fixed and report it explicitly.

The next useful experiment is not another scalar confidence increase. Estimate a subject-disjoint, scan-supervised nose-endpoint correction with region-specific targets (alar width, bridge-to-tip length, nasal height and depth), and test whether a constrained correction can lower nose measurement error without degrading scan-surface error. Retain the same 232/11 split, then seek a larger independent real-photo plus scan cohort before making a competitive claim.

## Reproducibility artifacts

- Runner: `research/score_realdenseface_nasal_weight_refinement.py`
- Predictions and PLY mesh: `research-data/realdenseface-nasal-weight-refinement-predictions.json` and `research-data/realdenseface-nasal-weight-refinement-meshes/`
- Held-out score: `research-data/realdenseface-nasal-weight-refinement-surface-score.json`
- Shared scorer: `research/score_realdenseface_shape_correction_surface.py`

## Sources checked

- [REALY benchmark project](https://realy3dface.com/) — high-quality topology-consistent scans and region-aware nose, mouth, forehead and cheek evaluation; rendered multi-view portraits.
- [NoW benchmark](https://now.is.tue.mpg.de/) — real-image reconstruction evaluation and scan-to-mesh metric; test scans are not publicly released.
- [3D Face Reconstruction Error Decomposed (2025)](https://arxiv.org/abs/2505.18025) — modular evaluation study; reports that ICP-based estimators can change method rankings.
- [NeRSemble single-view benchmark](https://kaldir.vc.cit.tum.de/nersemble_benchmark/benchmark/svfr) — real captured images and multi-view-stereo point clouds, with fixed landmark-based rigid alignment and millimeter Chamfer metrics; access conditions must be checked before adding it to this local cohort.
