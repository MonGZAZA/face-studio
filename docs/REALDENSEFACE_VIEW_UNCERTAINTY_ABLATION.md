# RealDenseFace view-omission uncertainty ablation

**Run date:** 2026-12-23  
**Status:** negative ablation; research only

## Hypothesis

A fused mesh does not expose how sensitive each location is to the selected photos. For each identity, I removed one of the five views in turn, reconstructed the mesh from the other four, rigidly aligned that mesh back to the five-view reconstruction using seven semantic anchors, and computed per-vertex jackknife variation. The hypothesis was that these per-view stability cues could help a scan-supervised corrector predict the true shape better than fused coordinates alone.

## Protocol

- Dataset: 232 complete RealDenseFace-Ava256 training identities and 11 complete official validation identities.
- Five-view replay was checked against the saved Face Studio input mesh (maximum coordinate difference <= 0.00002 cm). Each of the five leave-one-view-out meshes was generated from the same saved detector landmarks and photo-mode fusion settings.
- The base model is a rank-50 PCA/ridge shape corrector. The augmented ridge head predicts target shape coefficients from the fused-mesh PCA scores plus either (a) 1,404 per-vertex XYZ jackknife-standard-deviation features or (b) 468 per-vertex uncertainty magnitudes.
- Five-fold subject-held-out training selection chooses uncertainty representation and ridge penalty {0.1, 1, 10, 100}. The 11 validation scans are excluded from all selection.
- Validation geometry uses the same four scan-derived anchor similarity alignment and symmetric surface distance as the existing RealDenseFace scan benchmark; no free ICP is used.

Implementation: `research/run_realdenseface_view_uncertainty_correction.mjs`. Prediction and model-selection artifact: `research-data/realdenseface-view-uncertainty-predictions.json`. Validation scores: `research-data/realdenseface-view-uncertainty-surface-score.json`.

Summary plot: `research-data/realdenseface-view-uncertainty-comparison.png`.

## Results

The coordinate-only correction's training cross-fitted mean vertex error was 3.512 mm. The uncertainty models were worse: scalar magnitude with ridge 10 was selected at 3.776 mm, and the XYZ representation with ridge 100 scored 4.315 mm. The direction held across the tested penalties; adding the uncertainty features reduced cross-validated accuracy.

The scalar-magnitude model was evaluated once on the 11 held-out scans:

| Metric | Coordinate-only correction | View-uncertainty correction | Paired change and 95% CI |
|---|---:|---:|---:|
| Symmetric fixed-anchor surface error | 43.027 mm | 43.017 mm | -0.010 mm [-0.146, +0.114] |
| Nose-width / inner-eye ratio MAPE | 11.752% | 11.600% | -0.153 pp [-1.612, +1.337] |

Neither comparison establishes a held-out gain. UVFaceFusion had 43.543 mm surface error and 7.823% ratio MAPE. The uncertainty model's surface difference from UVFaceFusion was -0.527 mm (95% CI [-1.059, +0.044]); its ratio MAPE was 3.777 percentage points higher (95% CI [-1.288, +9.978]). Thus the hybrid does not demonstrate joint superiority over UVFaceFusion. It does improve over raw Face Studio (44.392 mm, 14.950%) and VGGTFace (44.506 mm, 12.932%) on this cohort, but the coordinate-only correction already supplies those gains.

## Conclusion and next direction

Reject view-omission uncertainty as an improvement to this correction. Both the high-dimensional directional cue and lower-dimensional magnitude cue underperformed the coordinate-only model in training cross-validation; the selected magnitude model then tied the coordinate-only model on held-out surfaces and ratios. Five-view shape sensitivity is not a reliable proxy for scan residuals under this setup.

A more promising next experiment should bring dense image-conditioned correspondences into a geometric fitting stage, with fixed-camera and fixed-anchor comparisons. The existing Pixel3DMM UV-consensus landmark ablation on 3DWF was negative, so any new use must test full-face geometry or uncertainty-calibrated local regions, not simply shift 2D landmarks by local UV agreement. Keep available scan-ground-truth cohorts and output the mesh and all measurements from the same candidate mesh.
