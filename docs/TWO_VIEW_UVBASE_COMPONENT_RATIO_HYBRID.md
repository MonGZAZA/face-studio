# Two-View UV Surface and Ratio Hybrid

## Hypothesis

A fixed UVFaceFusion-to-Face-Studio surface blend may transfer better geometrically than a full scan-trained shape correction, while a ratio model trained from scan measurements can restore alar-width measurement accuracy. The output remains a 468-vertex mesh; the predicted ratio is realized by a smooth local warp around the two alar endpoints.

## Frozen protocol

- Base mesh: 0.5 blend between the two-view Face Studio mesh and the UVFaceFusion surface projected onto Face Studio topology by canonical barycentric mapping. The alpha=0.5 blend was selected previously by subject-held-out AST-Face geometry validation, not by either cohort evaluated here.
- Ratio features: log nose length, nasal height and nose depth, each divided by inner-canthal distance and measured from the same base mesh.
- Ratio model: ridge regression trained only on the 232 RealDenseFace two-view training scans. Five-fold subject-held-out CV chooses among six ridge penalties by scan-derived width/intercanthal ratio MAPE.
- External evaluation: frozen transfer to four 3dMDLab subjects and eight registered expression scans. No 3dMDLab scan labels were used for fitting or model selection.

## Results

Lower is better. The surface metric is the existing scan-aligned, scan-masked symmetric Chamfer in percent intercanthal width (%IWD); the ratio metric is scan-defined alar-width/intercanthal MAPE.

| Cohort and method | Whole surface | Nose surface | Central-face surface | Ratio MAPE |
| --- | ---: | ---: | ---: | ---: |
| RealDenseFace held-out: Face Studio | 44.189 mm | 23.027 %IWD | n/a | 11.490% |
| RealDenseFace held-out: UVFaceFusion | 43.490 mm | 18.091 %IWD | n/a | 7.844% |
| RealDenseFace held-out: dense-shape correction | **42.383 mm** | **8.911 %IWD** | n/a | **5.516%** |
| RealDenseFace held-out: UV surface plus ratio hybrid | 43.911 mm | 20.182 %IWD | n/a | 8.007% |
| 3dMDLab: Face Studio | n/a | 8.146 %IWD | 21.010 %IWD | 6.824% |
| 3dMDLab: UVFaceFusion | n/a | **7.476 %IWD** | **18.018 %IWD** | 9.202% |
| 3dMDLab: UV surface plus ratio hybrid | n/a | 7.601 %IWD | 19.433 %IWD | **4.713%** |

On 3dMDLab, the hybrid reduced nose-surface error by 0.545 %IWD (95% subject bootstrap CI [-0.842, -0.309]) and central-face error by 1.577 %IWD ([-2.389, -0.732]) versus Face Studio. Its ratio MAPE point estimate was 2.112 percentage points lower, but the interval crossed zero ([-9.796, +4.587]). Versus UVFaceFusion, the hybrid's ratio difference was -4.489 pp ([-9.483, +0.425]), nose-surface difference +0.125 %IWD ([-0.091, +0.390]), and central-face difference +1.416 %IWD ([+1.016, +1.816]). Thus it does not show joint superiority over UVFaceFusion; it exchanges a much lower ratio point estimate for worse central-face shape, while the ratio and nose-surface intervals remain uncertain.

On the 11 held-out RealDenseFace scans, this hybrid is worse than the dense-shape corrector on all three reported primary metrics. The ratio model trained on the dense-surface blend selected ridge=100 and had 7.796% OOF training MAPE; held-out MAPE was 8.007%, higher than the competing two-view UVFaceFusion result (7.844%) and much higher than the selected dense-shape correction (5.516%).

## Interpretation

This experiment shows that keeping a strong externally transferable surface prior and correcting the ratio separately can improve the Face Studio point estimates on one tiny external cohort. It does not beat UVFaceFusion on whole regional geometry, and paired evidence does not establish ratio superiority. It also underperforms the selected end-to-end shape corrector in the RealDenseFace cohort. Keep the hybrid research-only and do not select it as the best model. The strongest result remains the in-domain dense-shape corrector; the cross-domain generalization gap remains open.

## Reproduction

```powershell
python research/experiment_two_view_uvbase_component_ratio_hybrid.py
python research/score_realdenseface_two_view_scan_comparison.py
python research/score_3dmdlab_face_studio_surface.py
```

The experiment's mesh outputs and predicted ratios are in `research-data/two-view-uvbase-component-ratio-hybrid.json`. Related full evaluation artifacts are `research-data/realdenseface-two-view-scan-comparison.json` and `research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json`.

## Alar-warp radius ablation

The first run fixed the Gaussian warp radius at 0.12 inner-eye widths. To check whether the local warp was causing the surface tradeoff, I reran the ratio model with a training-only radius selection. Ridge was selected by five-fold scan-ratio MAPE; radius was selected within that ridge by five-fold whole-vertex scan-target error. The selected settings were ridge 100 and radius 0.04 IWD, with 7.796% OOF ratio MAPE and 8.897 mm OOF whole-vertex error.

Reducing the radius from 0.12 to 0.04 barely changed held-out RealDenseFace whole-surface error (43.911 to 43.911 mm), nose-region error (20.182 to 20.181 %IWD), or ratio MAPE (8.007% unchanged). On 3dMDLab, nose-surface error changed slightly from 7.601 to 7.605 %IWD, central-face error from 19.433 to 19.432 %IWD, and ratio MAPE remained 4.713%. The shape/ratio tradeoff therefore comes mainly from the projected base mesh and component predictor, not from the Gaussian radius. The original fixed-radius artifact is preserved as `research-data/two-view-uvbase-component-ratio-hybrid-sigma012.json`; the current primary artifact contains the training-selected radius.
