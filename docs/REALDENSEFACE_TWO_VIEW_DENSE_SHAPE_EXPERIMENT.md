# Matched Two-View Dense-Shape Correction Experiment

## Question

Does adding UVFaceFusion's predicted dense mesh as an input cue help a learned Face Studio mesh correction when both methods receive the same two photographs? The earlier correction mixed a five-view Face Studio predictor with two-view UVFaceFusion geometry. This experiment removes that capture-count mismatch during training and in-domain validation.

## Data and split

- Training: 232 RealDenseFace identities with accessible registered 3D scans.
- Held-out validation: 11 identities, subject-disjoint from training.
- External transfer: four 3dMDLab identities, two views each, never used for fitting or hyperparameter selection.
- The exact original photos at indices 0 and 4 drive both Face Studio and UVFaceFusion. Image hashes and inference inputs are recorded in the two-view input artifact.
- Scan-derived direct alar and inner-canthal anchors define a common similarity alignment. No ICP is used in the primary comparison.

## Method

We predict scan-registered targets on the 468-vertex Face Studio topology. The correction model takes the Face Studio coordinates plus the corresponding dense UVFaceFusion surface projected to that topology. Subject-held-out cross-validation selects among coordinate-only and dense-cue ridge candidates, plus a residual shrinkage coefficient from 0 to 1. The expanded grid contained 60 combinations; it selected `coordinates_plus_dense_shape`, ridge 100.0, and blend alpha 1.0. Thus the training-only sweep did not support shrinking the correction toward the raw Face Studio mesh. Ratios and nose measures are computed from each reconstructed mesh, so the method returns both a full mesh and geometry-derived measurements.

## Held-out RealDenseFace results

Mean over 11 independent subjects; lower is better. Paired intervals are bootstrap confidence intervals over subjects.

| Method | Whole surface error (mm) | Nose surface error (% intercanthal width) | Scan-anchor ratio MAPE |
| --- | ---: | ---: | ---: |
| Face Studio, two views | 44.189 | 23.027 | 11.490% |
| UVFaceFusion, two views | 43.490 | 18.091 | 7.844% |
| Coordinate-only correction | 42.871 | 10.681 | 9.919% |
| **Dense-shape correction** | **42.383** | **8.911** | **5.516%** |

Dense-shape correction versus Face Studio: whole-surface difference -1.806 mm (95% CI [-2.354, -1.354]); nose-surface difference -14.115 %IWD ([-16.758, -11.614]); ratio-MAPE difference -5.974 percentage points ([-11.246, -1.492]).

Versus UVFaceFusion: whole-surface difference -1.107 mm ([-1.671, -0.503]); nose-surface difference -9.179 %IWD ([-10.975, -7.418]); ratio-MAPE difference -2.328 percentage points ([-4.144, -0.319]). These are promising paired in-domain results, not universal accuracy claims. Scan-anchor measurements also favored the dense correction for alar width (1.99 mm MAE), nose length (0.85 mm), nasal height (1.36 mm), and nose depth (1.49 mm), against the registered targets with direct scan anchors. These specific measurement MAEs should not be confused with independently annotated clinical measurements.

## External 3dMDLab transfer

The frozen two-view model was applied without refitting to the existing four-subject, two-view 3dMDLab pilot. Ratio MAPE was 7.207% versus Face Studio's 6.824% and UVFaceFusion's 9.202%. Against Face Studio, the paired ratio change was +0.383 pp (95% CI [-3.236, 5.355]), so it is inconclusive. Nose surface error increased by 2.086 %IWD (95% CI [+1.329, +2.842]); whole-face surface error increased by 5.926 mm (95% CI [+3.538, +8.168]). So the in-domain geometry gain did not transfer and must remain research-only.

The measurements diverge by region on transfer: nose-length change versus Face Studio was -1.482 mm with an interval crossing zero; nasal-height error increased by 21.243 mm (95% CI [+16.214, +26.801]). This shows why a single ratio score cannot stand in for nose geometry. Do not claim external superiority from the lower ratio MAPE versus UVFaceFusion; nose and whole-face scan metrics worsen, and the sample has only four subjects.

The correction shrinkage sweep also failed to select a conservative blend in the training data: alpha 1.0 had the lowest five-fold training error. Applying the selected alpha unchanged therefore reproduces the same external regression. The current evidence does not support the simple residual-shrinkage fix; any further transfer method needs a training signal that captures capture-domain shift, not a blend coefficient chosen on the same studio cohort.

## Per-vertex residual shrinkage follow-up

To test whether a spatially varying correction could preserve the in-domain gain while limiting overcorrection, per-vertex alpha values were estimated from subject-held-out training residuals. The 11-subject validation set then selected among global, scalar, and spatially smoothed alpha maps. The selected `vertex_shrink_0.75` reduced held-out whole-mesh error from 3.311 to 3.237 mm and nose-region error from 1.485 to 1.427 mm, but ratio MAPE rose slightly from 5.516% to 5.717%. Because this map was selected on these 11 validation subjects, these are exploratory selection results rather than an independent confirmation.

Transfer to the separate four-subject 3dMDLab pilot did not establish a general improvement. Ratio MAPE was 7.048% versus 6.824% for Face Studio (paired change +0.224 percentage points, 95% CI [-3.258, +4.901]). Nose surface error rose from 8.146 to 10.160 %IWD (+2.014, CI [+1.274, +2.684]); central-face error rose from 21.010 to 26.522 %IWD (+5.511, CI [+3.169, +7.821]). Tip protrusion improved by 1.466 %IWD, while nasal-height error worsened by 20.853 %IWD. This mixed regional transfer means the per-vertex map remains research-only and does not justify a production reconstruction change.

Reproduction:

```powershell
python research/experiment_realdenseface_two_view_vertex_shrinkage.py
python research/transfer_realdenseface_two_view_vertex_shrinkage.py
python research/score_3dmdlab_face_studio_surface.py
```

The experiment artifact is `research-data/realdenseface-two-view-vertex-shrinkage.json`; external transfer is recorded in `research-data/3dmdlab-two-view-vertex-shrinkage-transfer.json`.

## Reproduction

From the repository root, using the verified UVFaceFusion environment for inference:

```powershell
research-data/uvff-venv/Scripts/python.exe research/run_dense_benchmark.py uvfacefusion --data research-data --capture-set research-data/realdenseface-two-view-train --batch-size 2
research-data/uvff-venv/Scripts/python.exe research/run_dense_benchmark.py uvfacefusion --data research-data --capture-set research-data/realdenseface-two-view-validation --batch-size 2
python research/score_realdenseface_two_view_dense_shape_correction.py
python research/score_realdenseface_two_view_scan_comparison.py
python research/transfer_realdenseface_two_view_correction_to_3dmdlab.py
python research/score_3dmdlab_face_studio_surface.py
```

Primary artifacts are `research-data/realdenseface-two-view-shape-inputs.json`, `research-data/realdenseface-two-view-shape-targets.json`, `research-data/realdenseface-two-view-dense-shape-correction-predictions.json`, `research-data/realdenseface-two-view-scan-comparison.json`, and `research-data/3dmdlab-two-view-dense-shape-correction-transfer.json`.

## Decision

Keep the model and mesh outputs as an in-domain research result, not as a general Face Studio upgrade. The result supports the hypothesis that a dense geometry cue can improve both reconstructed surface and derived ratios when the capture protocol matches. It does not explain or solve cross-dataset nose geometry failure. Next experiments should use a larger external scan cohort, stratify by capture/view quality, inspect per-subject nose-depth and nasal-height residuals, and evaluate with the M3DFB metric-sensitivity protocol in addition to the fixed scan-anchor primary metric. Avoid adding ratio-specific tuning until that external geometry failure is understood.

### Separate geometry and ratio hybrid (two-view transfer)

A frozen alpha=0.5 projected UV surface blend (alpha chosen earlier on AST-Face, not on the current evaluation cohorts) was paired with a component ratio predictor trained only on the 232 RealDenseFace two-view training scans. It retained Face Studio topology and output both a mesh and a scan-trained ratio warp. On 11 RealDenseFace validation identities it underperformed the selected dense-shape correction (43.911 mm / 20.182 %IWD / 8.007% ratio MAPE versus 42.383 mm / 8.911 %IWD / 5.516%). On four external 3dMDLab subjects, it improved raw Face Studio's nose and central-face surface errors by 0.545 and 1.577 %IWD, while its ratio MAPE was 4.713% versus 6.824%; the ratio interval crossed zero. It remained worse than UVFaceFusion on nose and central-face surfaces, with a wide ratio interval crossing zero. This is a useful geometry-measurement tradeoff, not joint superiority. Full results and the frozen protocol are in [`TWO_VIEW_UVBASE_COMPONENT_RATIO_HYBRID.md`](TWO_VIEW_UVBASE_COMPONENT_RATIO_HYBRID.md).
