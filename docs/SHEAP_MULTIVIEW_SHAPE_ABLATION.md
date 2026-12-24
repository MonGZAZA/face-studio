# Five-view shape averaging with SHeaP

## Question

Does averaging the identity-shape predictions from five calibrated RealDenseFace views improve a recent single-image FLAME head predictor over its frontal-view prediction?

## Protocol

- Model: released SHeaP paper checkpoint, run independently on each of the five images using the repository's SCRFD crop and 224 x 224 input.
- Input: all 13 official RealDenseFace-Ava256 validation identities, five views per subject.
- Candidate: arithmetic mean of the five 300-dimensional FLAME identity shape codes, decoded with the matching MICA FLAME2020 template and first 300 shape directions.
- Controls: the frontal-view shape code and the mean of the five independently evaluated view errors.
- Target: the corresponding 5,023-vertex registered FLAME mesh for the neutral source frame.
- Metric: for each prediction, fit one least-squares similarity transform over corresponding vertices and compute per-vertex Euclidean errors in millimetres. Report per-subject mean, median and p90, then macro-average over subjects. Bootstrap paired per-subject differences with 20,000 resamples.

## View-averaging result

| Metric | Frontal view | Five-view mean shape | Five-view minus frontal (95% subject bootstrap CI) |
| --- | ---: | ---: | ---: |
| Mean vertex error | 4.984 mm | 4.944 mm | -0.040 mm (-0.145, +0.070) |
| Median vertex error | 4.292 mm | 4.291 mm | -0.001 mm (-0.113, +0.114) |
| Per-subject p90 vertex error | 8.268 mm | 8.120 mm | -0.148 mm (-0.271, -0.009) |

The five-view mean reduced the per-subject p90 error for 10 of 13 identities. Mean and median changes are small and uncertain. The p90 result is a modest reduction in large local shape deviations, not a broad reconstruction improvement.

## Scan-trained shape calibration

I then fit a standardized multi-output ridge map from the five-view mean SHeaP shape code to FLAME shape coefficients fitted to the registered scans. Alpha was chosen by nested subject folds on the 243 official training identities only (five outer folds, four inner folds); every outer fold and the final training-only selection chose alpha 1,000 from the expanded grid. The untouched official validation set was scored once.

| Validation comparison | Raw five-view SHeaP | Ridge calibrated | Difference, calibrated minus raw (95% subject bootstrap CI) |
| --- | ---: | ---: | ---: |
| Canonical FLAME correspondence mean error | 4.615 mm | 3.343 mm | -1.272 mm (-1.651, -0.914) |
| Registered scan after independent per-mesh similarity alignment | 4.944 mm | 3.827 mm | -1.117 mm (-1.441, -0.810) |

The training-mean identity prior scored 4.672 mm on the same scan-aligned metric. Ridge calibration was 0.845 mm lower (95% paired interval -1.116 to -0.589 mm), which indicates the mapping uses subject-specific SHeaP evidence instead of only pulling every prediction toward an average head.

## Blend with the existing dense reconstruction

I transferred the calibrated SHeaP identity-shape displacement from its 5,023-vertex FLAME mesh to UVFaceFusion's 6,986-vertex topology through the Pixel3DMM FLAME UV atlas. The static mismatch between the two canonical templates is removed by rebasing the transferred identity displacement onto UVFaceFusion's own canonical mesh. Before rebasing, the affine-mapped neutral templates still differ by a mean 26.4 mm and p99 62.9 mm over the dense topology, so this transfer remains an approximation and needs inspection before broader use; 13 of 6,986 vertices use a nearest-UV-edge fallback. The blend weight was selected from the 243 training identities by minimum scan-aligned surface error; training-only selection also chose the same weight for the scan ratio. Training SHeaP shape codes are outer-fold out-of-sample predictions, so each scan subject's shape prior was generated without fitting the ridge calibration on that identity.

| Official validation result (13 subjects) | UVFaceFusion | Blended at alpha 0.25 | Paired difference, blend minus UVFaceFusion (95% subject bootstrap CI) |
| --- | ---: | ---: | ---: |
| Similarity-aligned mean surface error | 4.153 mm | 3.954 mm | -0.199 mm (-0.280, -0.127) |
| Scan-anchored alar-width / inner-eye ratio MAPE | 7.545% | 6.927% | -0.619 pp (-2.857, +1.738) |

Surface error fell for all 13 validation subjects. Ratio error fell for 8 of 13, but its paired interval includes zero. The measured evidence supports a small studio-domain dense-surface gain; it does not establish a ratio gain. The ratio truth uses the frozen official scan labels, including their UV vertical-flip convention.

### Train-learned per-vertex blend

The global blend applies one alpha everywhere. I tested a canonical per-vertex alpha field estimated from subject-aligned training residuals, shrunk toward 0.25 and optionally graph-smoothed. Five-fold subject-held-out training selected no shrinkage and no smoothing (mean surface error 3.515 mm, versus 3.814 mm for fixed alpha 0.25). The alpha field was then fitted on all 243 training identities and evaluated once on the untouched 13 validation identities.

| Held-out validation metric | UVFaceFusion | Global alpha 0.25 | Learned vertex alpha | Vertex field minus global, paired 95% CI |
| --- | ---: | ---: | ---: | ---: |
| Similarity-aligned mean surface error | 4.153 mm | 3.954 mm | 3.610 mm | -0.344 mm (-0.395, -0.294) |
| Scan-anchored ratio MAPE | 7.545% | 6.927% | 5.201% | -1.726 pp (-3.250, -0.446) |

The learned field improved dense surface error for all 13 subjects and ratio MAPE over the global blend for 8 of 13. Its ratio difference from raw UVFaceFusion is -2.344 pp with a paired 95% interval of -5.181 to +0.530, so the ratio advantage over the raw reconstruction remains uncertain. The learned alpha values span 0 to 1 (mean 0.313, SD 0.303); the broad variation is a reason to treat the field as a research candidate and inspect its spatial pattern. Across five training folds, field correlations averaged 0.9979; per-vertex fold SD averaged 0.0085 (median 0.0065, p90 0.0197). So the high spatial variation is stable across folds within RealDenseFace, though the small external 3dMDLab test shows it does not automatically transfer better than a global weight. This experiment does not demonstrate phone dense-surface accuracy.

On the same four-subject 3dMDLab cohort, applying the frozen vertex field without retuning gave local surface error 10.41% IWD, between raw UVFaceFusion at 11.87% and the global blend at 10.20%. It improved over raw for all four subjects, but was 0.21% IWD worse than the global blend on average (paired 95% CI -0.17 to +0.59); there is no evidence that it improves this external cohort beyond the simpler global blend. Ratio MAPE was 8.94%, also between raw 9.20% and global 8.08%, with only two of four subjects improved over raw. This small transfer set supports a surface gain over raw but argues against claiming the learned field is generally superior.

### Mesh-quality regularization follow-up

I audited local triangle areas and orientation relative to the raw UVFaceFusion mesh on the 13 RealDenseFace validation identities. The unregularized field reduced mean point-to-scan error to 3.610 mm, but reversed the local orientation of 2,426 triangles (210 for global alpha 0.25); this is a mesh-quality warning even though it does not itself prove self-intersection. Shrinking the learned field halfway toward the global value (`alpha = 0.25 + 0.5 * (alpha_vertex - 0.25)`) reduced the reversal count to 886 and retained a validation error of 3.742 mm. It still beat global alpha (3.954 mm) by 0.212 mm (paired 95% CI -0.238 to -0.186; all 13 subjects). Ratio MAPE was 5.448% versus 6.927% for global (delta -1.479 pp, CI -2.341 to -0.675; 9/13 improved).

On frozen transfer to the four 3dMDLab subjects, the shrunk field scored 10.285% IWD local surface error, compared with 10.204% for global alpha and 10.413% for the unregularized field. Its paired difference from global was +0.082% IWD (CI -0.109 to +0.272; two subjects improved and two worsened). Ratio MAPE was 8.332% versus 8.080% for global (paired delta +0.870 pp, CI -2.466 to +4.206; two subjects improved and two worsened). Shrinkage improves mesh regularity while retaining most in-domain gain, but does not establish external superiority. The selection is post hoc and the external sample remains four subjects; treat this as a safer research candidate, not a validated replacement. Reproduce the mesh audit with `research/audit_sheap_vertex_blend_mesh_quality.py` and transfer metrics with `research/evaluate_sheap_uvfacefusion_3dmdlab.py`.

I then selected regularization on five-fold subject-held-out training folds using a two-axis rule: minimize aligned surface error under fixed budgets for local orientation reversals, expressed as fractions of the unregularized field's training-fold reversal count. This selection did not use the 13 validation subjects. Here `shrinkage=4` means the raw fitted field's deviation from alpha 0.25 is divided by 5 before clipping; graph smoothing is off. The 25% budget selected this setting: training OOF surface error was 3.704 mm and mean reversals were 23.9 per subject, versus 3.814 mm and 14.6 for global alpha. On the untouched validation split, it scored 3.838 mm versus 3.954 mm for global, and total reversals were 349 versus 210 (the unregularized field had 2,426). A 50% budget selected shrinkage 1: validation surface 3.705 mm, 977 reversals. A 10% budget selected shrinkage 16: 3.918 mm and 223 reversals. No tested per-vertex setting met the 5% budget. Thus regularization yields a tunable accuracy/mesh-quality curve, but none of these settings beats the global blend on the reversal count itself.

External transfer of the correctly refitted training-selected settings to four 3dMDLab subjects regressed local surface error: shrinkage 4 scored 10.378% IWD versus 10.204% for global (paired difference +0.174, 95% CI +0.008 to +0.337; one subject improved, three worsened). Shrinkage 16 scored 10.252% IWD (paired difference +0.049, CI +0.001 to +0.097; one improved, three worsened). Ratio MAPE was 8.205% for shrinkage 4 and 8.111% for shrinkage 16, versus 8.084% global; those ratio differences are uncertain with four subjects. The training-selected spatial regularization therefore does not transfer as a surface improvement to this small external cohort. Reproduce the training-only sweep with `research/select_sheap_blend_regularization.py` and transfer with `research/evaluate_sheap_uvfacefusion_3dmdlab.py`; detailed outputs are in ignored `research-data` artifacts.

### Cross-view uncertainty gating

I reran the frozen SHeaP checkpoint on the existing train and validation images and saved all five per-view shape codes. A scalar uncertainty gate based on normalized code disagreement had near-zero correlation with each training subject's best scalar blend weight (Pearson r = 0.065). Its nested training CV was slightly worse than the fixed 0.25 blend (3.81465 vs 3.81428 mm); the selected full-training gate changed validation surface error by only -0.0024 mm (3.9515 vs 3.9539 mm). This is too small to support a useful gain.

I also computed per-vertex disagreement by mapping each view through a training-only scan calibration, then selected an exponential downweight on the prior using training scans. CV selected lambda 0, meaning no downweighting; every positive tested lambda worsened CV error (from 3.8152 mm at 0 to 3.8841 mm at 1.6). The untouched validation result was consequently identical to global alpha 0.25 to numerical precision. View disagreement did not provide useful confidence information for this prior. Reproduce with `research/experiment_sheap_view_uncertainty_gate.py` and `research/experiment_sheap_local_view_uncertainty.py`; outputs are in ignored `research-data/sheap-view-uncertainty-gate.json` and `research-data/sheap-local-view-uncertainty-gate.json`.

I also selected symmetric weights across the five views using five-fold subject-held-out training surface error with the ridge calibration fixed at its previously selected alpha 1,000. Of 51 weight patterns, training selected `[0.175, 0.175, 0.30, 0.175, 0.175]`, versus `[0.20, 0.20, 0.20, 0.20, 0.20]` equal weights. The OOF gain was only 0.0033 mm (3.8221 vs 3.8254); on validation the selected weights were 0.0062 mm worse (3.8334 vs 3.8272, paired 95% CI -0.0077 to +0.0203; 6/13 improved). The equal five-view mean remains preferable to this tuning result. Reproduce with `research/experiment_sheap_view_weighting.py`; per-candidate metrics are in ignored `research-data/sheap-view-weighting.json`.

As a view-count stress test, I reran SHeaP inference on only RealDenseFace views 0 and 4, keeping the five-view-trained ridge map and the learned per-vertex field frozen. On the same 13 validation identities, the global blend scored 3.947 mm and the vertex field 3.615 mm (paired delta -0.332 mm, 95% CI -0.383 to -0.282; all 13 improved). Ratio MAPE was 7.068% and 5.264%, respectively (vertex minus global -1.804 pp, 95% CI -3.427 to -0.421; 11/13 improved). This shows the field still helps when only two SHeaP views are used within the same studio cohort, but the ridge calibration and field were trained on five-view data; it is not an independent external validation. Reproduce with `research/evaluate_sheap_blend_two_view.py`.

Reproduce with `research/experiment_sheap_vertex_blend.py`; results are written to the ignored `research-data/sheap-uvfacefusion-vertex-blend.json`. The independent transfer is in `research/evaluate_sheap_uvfacefusion_3dmdlab.py` and its ignored JSON output.

The same alpha 0.25 was then applied without retuning to the independent iBUG 3dMDLab four-subject cohort. Its local normalized nasal-surface diagnostic fell from 11.87% to 10.20% of inner-canthal distance (paired 95% subject interval -2.15 to -1.19 percentage points; all four subjects improved). Nominal ratio MAPE changed from 9.20% to 8.08%, but the paired interval was -3.51 to +1.27 points and only two of four subjects improved. This is encouraging surface-transfer evidence, with only four independent subjects and two images per person; the scan-based diagnostic is not the official dense benchmark metric.

I also froze the same blend weight and transferred it to three staged Pan Shot phone cohorts. Among 22 subjects with usable ratio references, nominal MAPE fell from 27.01% to 24.47% (-2.54 percentage points; paired subject-bootstrap 95% CI -2.86 to -2.25; 22/22 improved). A uniform-within-interval sensitivity analysis estimated a smaller average improvement of -1.10 points (paired subject and reference sampling 95% CI -1.95 to -0.07), but this depends on an unverified probability assumption. The exact average paired-error change can range from -3.36 to +4.78 points across the full allowed reference intervals; no subject is guaranteed to improve for every truth value in their interval. Eight subjects were excluded because their references were explicitly marked unusable. So this is a nominal phone ratio signal, not robust evidence of phone-domain gain and not a dense surface evaluation. The correction and blend weight were both learned/selected on RealDenseFace, not these phone cohorts.

The frozen per-vertex field produced phone ratio MAPE of 21.96%, versus 24.47% for global alpha 0.25 and 27.01% for raw UVFaceFusion on the same 22 usable subjects. Its nominal improvement over the global blend was 2.51 points (paired 95% CI -3.05 to -1.86; 21/22 subjects improved). Uniform interval sampling estimated a -2.08-point change (95% CI -3.80 to -0.05), but exact paired-error bounds over the full intervals range from -6.53 to +9.59 points; no subject is guaranteed to improve for all permitted truth values. As with the global blend, this remains uncertain phone ratio evidence and says nothing about dense phone surfaces. The per-vertex field also did not beat the global blend in the small external 3dMDLab surface cohort.

The ridge model lowered aligned mean error for all 13 validation identities. Its nested train-fold mean error was 3.333 mm, compared with 4.494 mm for the raw SHeaP codes. This is evidence that a scan-domain identity-shape correction can improve SHeaP's fitted FLAME shape on the matched studio domain. It does not establish absolute camera reconstruction or phone transfer, and 13 validation identities remain a small evaluation set.

## Limits and next step

This experiment evaluates neutral identity shape only. Similarity alignment removes global pose and scale, so it does not measure absolute camera reconstruction, metric scale, expression, or the Face Studio surface-fusion output. RealDenseFace targets are registered FLAME fits, not raw independent ground-truth surfaces. The SHeaP model was trained/evaluated on NoW under a different protocol, so this result must not be compared numerically with its reported NoW error. The validation set has 13 subjects, and SHeaP's noncommercial research license keeps this experiment research-only.

Treat the scan-trained ridge shape correction as a candidate identity prior for the existing multi-view fusion. The UVFaceFusion validation blend and small 3dMDLab surface pilot support further study; phone ratio improvement is not robust to reference uncertainty and phone dense-surface accuracy remains unmeasured. Do not replace the current reconstruction based on this ablation alone. Neither this SHeaP experiment nor its NoW paper score is directly comparable to Skullptor's multi-view normal-guided reconstruction metric.

## Reproduction

```powershell
research-data/dense-cuda-build-venv/Scripts/python.exe research/eval_sheap_multiview_scan.py
research-data/dense-cuda-build-venv/Scripts/python.exe research/extract_sheap_shape_codes.py --split both
research-data/dense-cuda-build-venv/Scripts/python.exe research/fit_sheap_shape_calibration.py
research-data/dense-cuda-build-venv/Scripts/python.exe research/blend_sheap_shape_with_uvfacefusion.py
research-data/dense-cuda-build-venv/Scripts/python.exe research/evaluate_sheap_uvfacefusion_3dmdlab.py
```

The runners verify pinned source/checkpoint hashes, the MICA decoder hash, 5,023-vertex FLAME topology, and frozen input hashes. Per-subject results and shape codes are written under ignored `research-data/`.

Sources: [SHeaP paper](https://arxiv.org/abs/2504.12292), [SHeaP code and checkpoint release](https://github.com/nlml/SHeaP), [RealDenseFace-Ava256 dataset](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256).
