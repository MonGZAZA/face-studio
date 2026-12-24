# Learned local nasal residual correction

## Research question

Can a second-stage model learn the residual nose displacement left by a global scan-trained shape correction, while constraining its changes to a smooth nasal region?

## Method and leakage controls

- Dataset: 232 RealDenseFace-Ava256 official training identities and 11 held-out validation identities.
- Stage one is the selected rank-50, ridge-10 coordinate-only correction.
- Stage-two residual targets are generated with nested subject-held-out predictions: for each outer fold, first-stage residual targets for its training set come from five inner subject folds. Thus the stage-two model is not trained on in-sample stage-one residuals and never sees the outer held-out scan target.
- Stage two predicts a low-rank ridge residual from the raw 468-point mesh. The output is multiplied by a Gaussian mask around alar/bridge/tip points; width, length, height and depth are calculated from the output mesh.
- 324 candidates cross three mask widths (.20, .40, .60 cm), three residual ranks (5, 10, 20), four ridge penalties (.1, 1, 10, 100), and nine displacement scales (0 to 1). The outer five-fold predictions select all candidates; the 11 validation subjects remain untouched.
- The joint selector required whole-face and mask-weighted nose errors within .20 mm of their respective best OOF values, then minimized the mean normalized MAE over alar width, nose length, nasal height and nose depth. Separate geometry, nose-region and width-ratio candidates are reported.

## Training result

The joint candidate selected sigma .60 cm, rank 20, ridge 1 and residual scale .5. Relative to the global correction's OOF measurement MAEs (1.714, .774, 1.688, 1.692 mm for width, length, height and depth), its OOF MAEs were 1.622, .771, 1.688 and 1.687 mm. Whole-face OOF error changed from 3.562 to 3.559 mm. Mapped width-ratio MAPE changed from 4.597% to 4.519%.

This is a small train-only signal, not evidence of an independent win. The separately geometry-selected candidate lowered alar-width MAE further (1.601 mm) but increased nose-length, height and depth errors slightly, so its measurement trade-off differs from the joint candidate.

## Held-out validation

| Method | Whole-face surface error (mm) | Nose-width ratio MAPE |
| --- | ---: | ---: |
| Face Studio raw | 44.392 | 14.950% |
| Global scan-trained correction | 43.031 | 11.601% |
| Learned local correction, geometry selected | 43.105 | 12.063% |
| Learned local correction, ratio selected | 43.071 | 11.919% |
| Learned local correction, joint selected | 43.067 | 11.830% |
| UVFaceFusion | 43.543 | 7.823% |

The joint candidate is 0.036 mm worse in whole-face surface error than the global correction (paired bootstrap 95% interval for global minus joint: -0.067 to -0.006 mm) and 0.229 percentage points worse in width-ratio MAPE (global minus joint interval: -0.728 to +0.292 pp). It does not improve either primary metric over the global correction. UVFaceFusion's ratio point estimate remains substantially lower.

Against UVFaceFusion, the joint candidate's surface point estimate is 0.477 mm lower, but the paired interval for candidate minus UVFaceFusion is -1.086 to +0.165 mm. Its width-ratio MAPE is 4.008 pp higher (paired interval -0.671 to +9.919 pp). Neither comparison establishes superiority on the 11-person cohort.

Compared with the global correction, the joint candidate improves each mapped-topology component MAE: width 2.717 to 2.650 mm; length .988 to .965 mm; nasal height 2.062 to 2.051 mm; nose depth 1.831 to 1.668 mm. The geometry-selected candidate gives 2.584, .944, 2.039 and 1.528 mm, respectively, but its full-surface result is slightly worse. These component values are secondary because the registered scan-to-Face-Studio topology transfer may introduce endpoint error. Crucially, their improvement did not translate into better external scan-derived width-ratio MAPE.

## Measurement-reference audit

The validation scan's mapped-to-Face-Studio width ratio differs from the separate scan-derived reference ratio: mean 1.118 versus 1.042, with 8.514% MAPE across these 11 subjects. The global correction's ratio is 6.036% MAPE against the mapped target ratio but 11.601% against the scan-derived reference. This disagreement shows that topology-transfer endpoints and scan-derived anchors are not interchangeable labels. It may explain why mapped component errors improve while the scan-derived ratio score worsens, but it does not prove which reference is closer to anatomical truth. Directly annotated nose-width and inner-canthal endpoints on the same scans are needed before selecting ratio corrections from transferred topology.

## Interpretation

This is the first learned local residual experiment in the RealDenseFace external scan cohort. It establishes that training-only local residual fitting can make small changes to mapped individual distances, but it did not transfer a win in whole-face surface error or scan-derived ratio MAPE. It does not beat UVFaceFusion overall and is not a production change. The discrepancy between mapped-topology component errors and scan-derived ratios is a key unresolved measurement-reference issue. A larger independent scan cohort and manually or clinically verified nasal endpoints are needed to determine whether the component gains reflect the actual nose.

The protocol follows the lesson from region-aware scan evaluation: report nose geometry and whole-face geometry separately, and keep alignment fixed. REALY uses region-specific evaluation but its portrait inputs are rendered from scans; it cannot replace the current real-photo validation. The [NoW benchmark](https://now.is.tue.mpg.de/) is a valuable real-image benchmark but does not publish its test scans. The [2025 modular evaluation study](https://arxiv.org/abs/2505.18025) reports that ICP-based estimators can alter rankings, so the existing fixed-anchor result remains the primary score here.

## Reproducibility artifacts

- Runner: `research/score_realdenseface_learned_local_nasal_residual.py`
- Predictions: `research-data/realdenseface-learned-local-nasal-residual-predictions.json`
- Held-out score: `research-data/realdenseface-learned-local-nasal-residual-surface-score.json`
- PLY meshes: `research-data/realdenseface-learned-local-nasal-residual-meshes/subject-*.ply`
- Paired scorer: `research/score_realdenseface_shape_correction_surface.py`
