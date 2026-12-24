# Direct scan-anchor supervision for 468-point mesh correction

## Why change the target

The earlier shape corrector trained on closest-surface projections of each Face Studio vertex onto the registered FLAME scan. For the four measured endpoints, this creates a different target from the scan-atlas anchors used for width-ratio scoring. The transfer audit found a consistent mismatch on both splits: mapped alar width is wider by .314 mm (train) and .441 mm (validation), while mapped inner-canthal distance is shorter by 1.656 mm and 1.693 mm. Endpoint positions differ from the matching scan-atlas anchors by about 1.0–2.2 mm on average. The validation ratio discrepancy is 8.514% MAPE. This is a systematic label-definition/correspondence issue, not random validation noise.

## Method

For each subject, the registered scan-anchor positions are transformed back into the observed Face Studio frame using the same four-anchor similarity transform as the original scan-target generation. The 468-point target keeps closest-surface scan projections for all other vertices but replaces the four anchor-index targets (129, 358, 133, 362) with those direct scan-anchor coordinates. A rank-50 coordinate-only ridge correction with the previously selected penalty 10 is trained on the revised target.

The training comparison is five-fold subject-held-out over 232 identities. All 11 validation identities are excluded from model selection. Validation geometry is still evaluated against the registered scan surface with the same four-anchor alignment and symmetric surface score; the ratio uses the separately saved scan-anchor reference. The revised mesh outputs 468 vertices and computes width, length, height, depth and ratios directly from them.

## Results

| Measure | Original mapped-surface target | Direct-anchor target |
| --- | ---: | ---: |
| Train OOF whole-vertex error (mm) | 3.562 | 3.565 |
| Train OOF scan-anchor ratio MAPE | 9.407% | **6.505%** |
| Validation whole-face surface error (mm) | 43.031 | **43.019** |
| Validation scan-anchor ratio MAPE | 11.601% | **8.752%** |

On validation, direct-anchor supervision reduces the ratio MAPE by 2.848 percentage points versus the original correction; paired 95% interval for old minus new is [-1.037, +6.289] pp, so the small 11-person cohort does not establish a significant ratio gain. Whole-face surface error changes by -0.012 mm (new minus old; paired interval [-0.069, +0.041]), effectively tied.

UVFaceFusion scores 43.543 mm surface error and 7.823% ratio MAPE. Direct-anchor supervision has a lower surface point estimate by .524 mm (paired interval for new minus UVFaceFusion [-1.110, +.092]) but remains .930 percentage points higher in ratio MAPE (paired interval [-3.208, +5.532]). It is closer to UVFaceFusion on ratio and keeps the mesh score essentially unchanged; this is promising but not a demonstrated win over the competitor.

## Target-specific hyperparameter follow-up

Because the target definition changed, I also selected rank and ridge penalty using only five-fold training predictions over ranks {25, 50, 75} and penalties {.1, 1, 10, 100}. Among models within .1 mm of the best training whole-vertex error, rank 75 / ridge 10 was selected for its 6.354% OOF scan-anchor ratio MAPE (3.555 mm OOF whole-vertex error). The fixed rank-50/ridge-10 control had 6.505% OOF ratio MAPE and 3.565 mm error.

The tuned rank-75 model transferred worse than the fixed control: on validation it scored 10.053% ratio MAPE and 43.034 mm surface error, while fixed rank-50/ridge-10 scored 8.752% and 43.019 mm. This is a clear small-cohort selection/generalization warning. The runner exports the tuned, fixed and geometry-selected meshes so the comparison is reproducible. Do not select rank 50 based on these validation results for future claims; it remains an explicitly preselected control.

## Two-view external transfer to 3dMDLab

I trained the direct-anchor target models on all 232 RealDenseFace training identities, froze both the preselected rank-50/ridge-10 control and the training-CV-selected rank-75/ridge-10 candidate, and applied them to the already frozen Face Studio meshes for the four-person 3dMDLab cohort. No 3dMDLab scan label was used to fit or tune either model. The external inputs contain two photos per person, while the RealDenseFace training replay contains five views, so this is a small domain-shift pilot rather than a definitive generalization test.

The transfer failed on both objectives. Raw Face Studio scored 6.824% scan-ratio MAPE and 8.146% nose-region symmetric surface error (% of inner-canthal distance, IWD). Rank 50 scored 10.959% and 12.537%; rank 75 scored 10.812% and 13.595%. The rank-50 increase in nose-surface error over Face Studio was +4.391 %IWD (subject bootstrap 95% CI [+3.432, +5.349]); its ratio-MAPE increase was +4.134 percentage points with a wide interval [-1.113, +9.382]. UVFaceFusion scored 9.202% ratio MAPE and 7.476 %IWD nose-surface error. Thus, this anchor-corrected mesh model did not improve the external mesh or ratio score and remains behind UVFaceFusion on both metrics in this pilot. The prior RealDenseFace validation gain did not transfer; the two-view/five-view mismatch and only four independent external identities limit diagnosis.

Both predicted 468-vertex meshes and ratios derived from those meshes are exported per subject. The scorer evaluates those meshes after the same seven-point non-nasal alignment as the other Face Studio variants; ratio scoring uses the scan-defined alar and inner-canthal anchors. Keep the external result as a negative transfer finding, not a reason to retune on 3dMDLab.

## Re-testing dense UV reliability cues with the corrected targets

Since direct-anchor targets change which vertices matter for the primary ratio, I reran the earlier image-conditioned dense-UV cue ablation against the revised targets. For each subject, five UVFaceFusion maps provide per-vertex mean atlas residual, residual variation across views, inverse-map pixel spread, and supported-view count. Five-fold subject-held-out CV on the 232 training identities selected feature mode and ridge; the 11 validation scans were not used in selection. The search covered coordinate-only, coordinate plus mean residual, and coordinate plus all four cues, at ridge strengths 0.1, 1, 10, and 100.

Coordinate-only rank 50/ridge 10 again won, at 3.565 mm OOF vertex error and 6.505% scan-anchor ratio MAPE. Adding the mean UV residual scored at best 4.048 mm; adding all four UV cues scored at best 4.901 mm. The held-out selected model therefore equals the fixed coordinate control: 43.019 mm surface error and 8.752% ratio MAPE. UVFaceFusion remains 43.543 mm and 7.823%. This rejects these reliability cues as a way to improve the direct-anchor corrector; they were not informative enough to overcome the target-coordinate model, and the selected model does not beat UVFaceFusion on both metrics.

The experiment still supports returning both outputs: per-subject 468-vertex PLY and JSON geometry are retained, and all nose distances/ratios are measured from the predicted mesh. It does not support a claim that the image-conditioned variant improved either output.

Against direct scan-anchor-corrected component targets, the revised model changes validation MAEs only slightly versus the original correction: alar width 3.454 to 3.453 mm; nose length .988 to .988 mm; nasal height 2.062 to 2.053 mm; nose depth 1.831 to 1.832 mm. The main observed benefit is ratio calibration from using endpoint-consistent scan supervision, not a large change in measured distances. These absolute component errors remain limited by the automatic Face Studio-to-scan transfer for bridge/tip endpoints.

## Conclusion and next validation

This corrects a supervision mismatch and yields a promising ratio point estimate without sacrificing whole-face surface accuracy. Keep it research-only: the paired interval crosses zero, the validation set has 11 people, and UVFaceFusion still has the lower ratio MAPE point estimate. Next, verify the same anchor protocol on a larger independent cohort and inspect endpoint positions against raw scans or independent manual labels. Do not tune on these 11 validation subjects.

### Frozen transfer to Pan Shot phone cohorts

To check phone-domain transfer, I fitted the rank-75/ridge-10 model selected
on the RealDenseFace training split to all 232 training subjects' direct
scan-anchor targets, then froze it on the separate Pan Shot final (9 people)
and fresh (6 people) cohorts. Five-view hashes were checked; no phone labels
were used for fitting or selection. Ratios were remeasured from the corrected
468-point mesh. This is a ratio check against triangulated, interval-valued
phone references; it is not a dense scan-surface evaluation.

| Cohort | Raw MAPE | Corrected MAPE | Corrected minus raw (paired subject-bootstrap 95% CI) | Improved subjects |
| --- | ---: | ---: | ---: | ---: |
| Pan Shot final (n=9) | 15.355% | 24.063% | +8.707 pp [+6.845, +10.515] | 0/9 |
| Pan Shot fresh (n=6) | 13.226% | 19.676% | +6.450 pp [-0.576, +10.883] | 1/6 |

The complementary reference-interval sensitivity intervals crossed zero for
both cohorts (final [-3.478, +7.837] pp; fresh [-5.212, +8.106] pp), reflecting
the broad triangulated reference intervals. The point-reference result is a
clear regression on both cohorts, and the model changes the mesh by about
7.7–7.8 mm mean vertex displacement. The scorer uses the exact Python
PCA/ridge implementation used for model selection; the generated phone input
meshes were checked against the established transfer runner subject by
subject. Thus direct scan-anchor targets repair a
training-domain supervision mismatch but do not transfer as a phone
correction. Do not use this model on the phone path. Full per-subject results
and hash-checked runners are in
`research-data/realdenseface-anchor-corrected-panshot-transfer.json`,
`research/run_realdenseface_anchor_corrected_panshot.mjs`, and
`research/score_realdenseface_anchor_corrected_panshot.py`.

## Reproducibility

- Endpoint transfer audit: `research/audit_realdenseface_ratio_reference_transfer.py`
- Training and mesh runner: `research/score_realdenseface_anchor_corrected_shape.py`
- Endpoint audit output: `research-data/realdenseface-ratio-reference-transfer-audit.json`
- Tuned, fixed-control and geometry-selected predictions/PLYs: `research-data/realdenseface-anchor-corrected-shape-predictions.json` and `research-data/realdenseface-anchor-corrected-shape-meshes/`
- Paired held-out score: `research-data/realdenseface-anchor-corrected-shape-surface-score.json`
- Frozen 3dMDLab transfer runner: `research/transfer_anchor_corrected_to_3dmdlab.py`
- External meshes and mesh-derived ratios: `research-data/3dmdlab-anchor-corrected-transfer.json` and `research-data/3dmdlab-anchor-corrected-meshes/`
- Same-protocol external scan comparison: `research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json`
- Corrected-target UV-cue ablation: `research/score_realdenseface_anchor_corrected_uv_cues.py`, `research-data/realdenseface-anchor-corrected-uv-cues-predictions.json`, and `research-data/realdenseface-anchor-corrected-uv-cues-surface-score.json`
- Shared scorer: `research/score_realdenseface_shape_correction_surface.py`

## Dense-shape correction transfer to 3dMDLab

The rank-50/ridge-100 correction selected on RealDenseFace train-only CV was applied unchanged to the four-person 3dMDLab cohort using the matched two-view Face Studio and UVFaceFusion outputs. It was not adapted on any 3dMDLab scan. Its ratio MAPE was 6.858%, effectively tied with raw Face Studio at 6.824% (candidate-minus-raw +0.033 pp; subject-bootstrap 95% CI [-2.831, +2.656]). Its nose surface error was worse: 10.403 versus 8.146 %IWD (difference +2.256; CI [+1.501, +2.992]); central-face error was 26.203 versus 21.010 %IWD (difference +5.192; CI [+2.999, +7.385]). The pilot therefore shows no external geometric gain despite the held-out RealDenseFace result. Compared with UVFaceFusion, ratio error was lower by 2.344 pp but the interval narrowly crossed zero [-4.207, +0.139], and nose surface error was worse by 2.926 %IWD [1.975, 3.679]. Nose length and height diagnostics also trade off; width-ratio improvement does not imply better nasal shape.

This is a failure of cross-domain geometric transfer, not evidence for general superiority. The direct-anchor correction is trained from five-view RealDenseFace inputs and tested on two-view 3dMDLab inputs, and there are only four independent external subjects. The output still contains a mesh and mesh-derived ratios. The result argues for training/evaluating with matched two-view inputs and explicitly keeping nose length, height, protrusion and local surface error beside the width ratio.

Reproduce the frozen transfer with `research/transfer_dense_shape_correction_to_3dmdlab.py`; meshes and measurements are in `research-data/3dmdlab-dense-shape-correction-transfer.json` and `research-data/3dmdlab-dense-shape-correction-meshes/`.
