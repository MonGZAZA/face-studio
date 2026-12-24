# PRDL-Style Nose Contour Supervision

**Status: negative/mixed development ablation; no broad accuracy claim.** This experiment tests whether 2D nose-part segmentation can supplement the existing registered-scan supervision.

## Motivation and method

Wang et al. (CVPR 2024) define Part Re-projection Distance Loss (PRDL) by representing a predicted semantic mesh part and its image segmentation as point sets, then matching minimum, mean, and maximum distances to a grid of image anchors. Their paper uses semantic mesh annotations for BFM/FaceVerse, so it does not directly provide a nose region for Face Studio's 468-point topology. We used the official MediaPipe `FACEMESH_NOSE` connections as a 24-vertex set and selected 50 Face Studio triangles containing at least two of those vertices. The candidate mesh's nose triangles are filtered using the rendered z-buffer; the FaRL nose mask is intersected with registered-scan valid pixels. For each view, descriptors use an 8×8 anchor grid and are normalized by projected interocular distance.

FaRL CelebM/448 supplies pseudo nose masks from RGB only. The mask cache covers all 232 RealDenseFace training identities and their 1,160 views at 128×128. Its checkpoint SHA-256 and per-image provenance are recorded in `research-data/farl-realdenseface-nose-masks.json`. No scan-derived label enters the RGB mask predictor.

The separate feasibility audit on 11 reused validation identities covers 55 views: face detection succeeded on all 55, but only 173/270 finite projected seed landmarks lay inside the FaRL nose class. Those projections are not visibility-filtered and this is not a mask accuracy metric; the mismatch motivates the z-buffer filter but also shows that pseudo-label quality remains uncertain. Details: `research-data/farl-nose-mask-validation-audit.json`.

## Training protocol

All contour arms were initialized from the same area-guard5 corrector and used two-view inputs, dense scan point-map loss 0.1, topology-validity weight 20, and the same subject-disjoint early-stop rule. The only planned arm difference was PRDL-style contour weight 1.0, 0.1, or 0.01 versus the previously trained dense-only control at weight 0.0. The mask term was not part of checkpoint selection; selection remained the average of early-stop balanced measurement score and sampled surface Chamfer ratio. Validation identities have already been used in development and are not a locked final test.

## Matched validation results against dense-only control

All differences are PRDL candidate minus dense-only control, paired by the same 11 identities. Surface distances use identical scan alignment and sampling.

| Metric | Weight 1.0 difference (95% CI) | Weight 0.1 difference (95% CI) |
| --- | --- | --- |
| Whole-surface error | +10.370 mm [+8.403, +11.784], worse 11/11 | +1.256 mm [+0.584, +1.995], worse 9/11 |
| Face-region surface error | +4.293 mm [+3.256, +5.510], worse 11/11 | +0.671 mm [+0.335, +1.004], worse 9/11 |
| Nose length MAE | +2.026 mm [+1.364, +2.690], worse 11/11 | +0.857 mm [+0.482, +1.208], worse 10/11 |
| Tip projection MAE | +4.118 mm [+2.290, +5.971], worse 10/11 | +0.292 mm [−0.124, +0.704], worse 8/11 |
| Nasal height MAE | +0.908 mm [−1.628, +3.518], worse 7/11 | −0.905 mm [−1.527, −0.144], better 9/11 |
| Alar width MAE | +1.326 mm [−1.315, +3.933], worse 6/11 | −1.838 mm [−2.916, −0.481], better 9/11 |
| Alar-width/IOD ratio MAPE | +2.149 pp [−3.761, +7.771], worse 7/11 | −0.459 pp [−1.175, +0.185], better 8/11 |

The weight-0.01 arm selected epoch 9 (early-stop score 0.764). Relative to dense-only, paired validation differences were: whole-surface error +0.874 mm (95% bootstrap CI [+0.751, +0.999], worse 11/11); face-region error +0.083 mm ([+0.025, +0.144], worse 8/11); corresponding-vertex error +0.019 mm ([+0.002, +0.040], worse 7/11); nose-length MAE +0.126 mm ([+0.048, +0.190], worse 9/11); tip-projection MAE +0.170 mm ([+0.112, +0.224], worse 11/11); nasal-height MAE −0.182 mm ([−0.315, −0.014], better 9/11); alar-width MAE −0.411 mm ([−0.625, −0.120], better 9/11); and ratio MAPE −0.086 pp ([−0.273, +0.099], better 8/11). Surface metrics were recomputed from the saved meshes with the same scan samples, alignment, and evaluation code used for the other arms. The file `research-data/skullptor-normal-estimator/surface-aware-farl-nose-prdl-w0p01-two-view.json` contains the run output.

At weight 1.0 the contour term pulled the mesh strongly away from the dense-only model and damaged both whole-face geometry and nasal dimensions. At 0.1 the lateral nose measurements improved, but whole-surface, face-surface, and nose-length errors were significantly worse; tip projection did not improve. At 0.01, surface and nose-length regressions were smaller but still consistently worse, and tip projection also regressed. The 0.1 and 0.01 arms had better early-stop scores than dense-only (0.724 and 0.764 versus 0.787) yet lost on several validation metrics, showing that this selection score did not protect against the pseudo-label mismatch.

## Frozen 3dMDLab transfer

The weight-0.1 checkpoint was run on the same two-view four-identity 3dMDLab diagnostic pilot with no adaptation. Compared with dense-only, subject-macro nose surface changed by −0.098 pp IWD (CI [−0.316, +0.095]), and face surface was effectively unchanged (−0.003 pp, CI [−0.239, +0.439]). Ratio APE worsened +0.720 pp (CI [+0.150, +1.398], worse 3/4), nose-length error worsened +1.688 pp IWD (CI [+1.088, +2.253], worse 4/4), and tip-protrusion error worsened +3.713 pp IWD (CI [+3.365, +3.917], worse 4/4). The four-person pilot is not a final test, but it rules out treating the low-weight in-domain alar/height gains as general improvement.

## Decision

Reject weights 1.0, 0.1, and 0.01. The two lower weights improved alar width and nasal height but worsened nose length, tip projection, and whole-surface error; the 0.01 arm also had a small but consistent face-region regression. This PRDL port does not demonstrate an overall model win. Do not continue scalar weight tuning against the reused validation set. Any reconsideration should first audit FaRL masks against manually checked pixel labels and verify the semantic triangle region, especially on profile views. A fresh external scan cohort is still required for generalization claims.

## Reproduction artifacts

- Mask preparation: `research/prepare_farl_nose_masks.py`
- Training: `research/train_surface_aware_projected_corrector.py`
- Weight 1.0 output/comparison: `research-data/skullptor-normal-estimator/surface-aware-farl-nose-prdl-two-view.json` and `research-data/skullptor-normal-estimator/surface-aware-farl-nose-prdl-matched-comparison.json`
- Weight 0.1 output/comparison: `research-data/skullptor-normal-estimator/surface-aware-farl-nose-prdl-w0p1-two-view.json` and `research-data/skullptor-normal-estimator/surface-aware-farl-nose-prdl-w0p1-matched-comparison.json`
- Weight 0.01 output and exported validation meshes: `research-data/skullptor-normal-estimator/surface-aware-farl-nose-prdl-w0p01-two-view.json` and `research-data/skullptor-normal-estimator/surface-aware-farl-nose-prdl-w0p01-two-view-meshes/`
- Weight 0.1 same-input competitors and external transfer: `research-data/skullptor-normal-estimator/surface-aware-farl-nose-prdl-w0p1-competitor-comparison.json`, `research-data/3dmdlab-farl-nose-prdl-w0p1-transfer.json`, and `research-data/3dmdlab-farl-nose-prdl-w0p1-matched-comparison.json`
- Exported candidate meshes are in the matching sibling `*-meshes/` directories.

