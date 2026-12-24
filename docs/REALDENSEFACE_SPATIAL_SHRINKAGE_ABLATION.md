# RealDenseFace spatial shrinkage ablation

**Run date:** 2026-12-23  
**Status:** negative ablation; research only

## Hypothesis

The existing scan-supervised PCA/ridge shape correction applies the same blend strength at all 468 Face Studio vertices. A per-vertex blend, estimated from subject-held-out training residuals and smoothed on the mesh, could preserve corrections at reliable locations while shrinking unstable corrections near the nose or face boundary.

## Protocol

- Dataset: RealDenseFace-Ava256; 232 complete official training identities and 11 validation identities with exact five-view Face Studio coverage.
- Base correction: fixed PCA rank 50, ridge lambda 1, the previously selected RealDenseFace-only model family.
- Generate five-fold subject-held-out correction predictions for the 232 training identities. Estimate a scalar alpha per canonical vertex from those out-of-fold residuals.
- Smooth the alpha field on canonical triangle adjacency. Select the amount of local shrinkage and smoothing using a second five-fold split of the cross-fitted predictions. Validation scans are excluded from selection.
- Refit the base correction on all 232 training identities and apply the selected alpha field to the 11 validation identities.
- Score the corrected mesh against each registered scan after the same four-anchor similarity alignment used by the existing comparison. This is a fixed-anchor surface score without free ICP. Ratio anchors are derived from registered FLAME surfaces, not manual clinical annotations.

Code: `research/run_realdenseface_spatial_shrinkage.mjs`. Predictions: `research-data/realdenseface-spatial-shrinkage-predictions.json`. Surface and ratio scores: `research-data/realdenseface-spatial-shrinkage-surface-score.json`.

Side-by-side summary: `research-data/realdenseface-spatial-shrinkage-comparison.png`.

## Results

The second cross-validation selected full per-vertex adaptation (shrink=1) with no adjacency smoothing. Its training cross-fitted mean vertex error was 3.472 mm versus 3.505 mm for the global-alpha control, a 0.033 mm point gain. The selected alpha field ranged from 0.013 to 0.997, indicating that training residuals favored very different corrections across vertices.

| Validation metric (n=11) | Global-alpha correction | Spatial alpha | Difference, spatial minus global |
|---|---:|---:|---:|
| Symmetric fixed-anchor surface error | 43.027 mm | 42.959 mm | -0.068 mm; paired 95% CI [-0.154, +0.014] |
| Nose-width / inner-eye ratio MAPE | 11.752% | 11.992% | +0.240 pp; paired 95% CI [-1.003, +1.464] |

Spatial shrinkage remains worse on ratio accuracy than UVFaceFusion (7.823%). Its surface error is 0.584 mm lower than UVFaceFusion's 43.543 mm point estimate, but the paired interval is [-1.195, +0.070] mm and crosses zero. Thus the experiment does not establish a validation improvement over the previous correction or a joint win over the strongest measured baseline.

## Conclusion and next hypothesis

Reject spatial per-vertex shrinkage as the selected improvement. The slight cross-validation surface gain did not reproduce as a reliable held-out gain, and the ratio point estimate moved in the wrong direction. Coordinates of the already fused mesh do not tell the correction reliably enough where the scan surface is wrong.

The next experiment should add image-conditioned local evidence (per-view landmark residuals, visibility, and dense UV/depth confidence) to the correction input, with the coordinate-only shape model as a control. Train and tune those cues only on the 232 training identities, retain all 11 scans as a one-time validation set, and report nose-region surface distance, whole-face distance, alar width, nose length, nasal height, and ratio error. This direction follows the dense-prior literature but must be tested against the risk that model-specific UV or depth confidence is miscalibrated.
