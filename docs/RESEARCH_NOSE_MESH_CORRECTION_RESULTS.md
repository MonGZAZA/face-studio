# Nose focused mesh and ratio research findings

## Current goal and status
The aim is a reconstruction that outputs a full 468-vertex face mesh and measurements calculated from that same mesh, with better 3D geometry and nose measurements than strong alternatives. The scan-trained native corrector now has strong 11-subject in-domain results across several nose measurements. The goal is still open because its nasal surface error regresses on a four-subject external scan subset.

## Native scan corrector: multi-ratio result

A scan-trained native mesh corrector was fit on the 232 RealDenseFace training identities using UVFaceFusion geometry mapped into the 468-point Face Studio topology. It outputs a full 468-vertex mesh. The ratio and dimension audit in `research-data/realdenseface-mesh-measurement-ratio-study.json` scores the same 11 held-out registered scans.

| Mesh-derived measurement | Native correction MAPE | UVFaceFusion MAPE | Paired difference (95% subject bootstrap CI) |
|---|---:|---:|---:|
| Alar width / inner-canthal distance | 5.40% | 8.06% | -2.67 pp [-5.33, +0.02], better on 8/11 |
| Nose length / inner-canthal distance | 3.35% | 21.81% | -18.46 pp [-22.75, -14.50], better on 11/11 |
| Nasal height / inner-canthal distance | 2.51% | 9.04% | -6.53 pp [-11.37, -1.87], better on 8/11 |
| Tip-to-bridge projection / inner-canthal distance | 2.24% | 16.38% | -14.14 pp [-17.66, -10.48], better on 11/11 |

Absolute dimension MAE is 0.84 mm for alar width, 0.61 mm for nose length, 0.62 mm for nasal height, and 0.55 mm for tip-to-bridge projection. The respective UVFaceFusion errors are 1.58, 6.60, 3.65, and 4.13 mm. Paired candidate-minus-UVFaceFusion changes and 95% CIs are -0.74 mm [-1.23, -0.24], -5.99 mm [-6.92, -5.11], -3.02 mm [-4.32, -1.80], and -3.59 mm [-4.49, -2.71]. Whole-vertex error is 2.318 mm vs 6.447 mm, and 12-nose-vertex error is 0.976 mm vs 3.748 mm.

The projection metric uses the normal to the plane through the four eye-corner vertices (33, 133, 362, 263), oriented toward the scan target nose. The legacy canonical z-depth ratio is worse for this corrector (60.46% vs 25.63% MAPE), so it is reported separately and is not treated as the tip-protrusion measurement. The width ratio uses direct scan anchors; length and height ratios use the scan-mapped 468-point target.

On six external Multiface 3D-landmark cases, width-ratio MAPE is 5.28% vs 8.50% for UVFaceFusion, with paired difference -3.23 pp (95% CI [-4.88, -1.89], better on 6/6). On four separate external registered scan surfaces, however, the corrector's nasal ROI error is 2.64 mm vs 1.69 mm for UVFaceFusion. This strong in-domain multi-ratio result is promising, but its external scan-surface regression keeps it from being a complete cross-dataset win.

## Balanced external candidate: local alar endpoint correction
The selected method starts from UVFaceFusion's dense predicted mesh, maps it to Face Studio's 468-vertex topology, predicts an alar-width ratio using a scan-trained correction, then transfers 75% of the predicted ratio adjustment onto a smooth local field around the two alar endpoints. The field width is 0.3 inner-canthal distances. These settings were selected using five-fold subject-grouped cross-validation on 232 RealDenseFace training subjects. The gate required whole-vertex OOF error to stay within 0.10 mm of the unmodified UVFaceFusion mesh. No validation or Multiface labels were used to select settings.

| Test and metric | Local alar correction | UVFaceFusion | Paired difference |
|---|---:|---:|---:|
| RealDenseFace validation, 11 scans: nose-width / inner-canthal ratio MAPE | 5.63% | 8.06% | -2.44 pp; 95% CI [-4.47, -0.41], better on 9/11 |
| RealDenseFace validation: 12-nose-vertex mean error | 3.695 mm | 3.748 mm | -0.053 mm; 95% CI [-0.105, -0.003] |
| RealDenseFace validation: whole 468-vertex mean error | 6.379 mm | 6.447 mm | -0.068 mm; 95% CI [-0.147, 0.006], not statistically distinct |
| Multiface external 3D-landmark ratio test, 6 identities: ratio MAPE | 6.09% | 8.50% | -2.41 pp; 95% CI [-3.65, -1.41], better on 6/6 |
| Multiface registered scan surface, 4 identities: fixed nasal ROI symmetric error | 1.696 mm | 1.691 mm | +0.0048 mm; 95% CI [-0.0155, 0.0252], statistically tied |

The result most directly addresses the complaint that the nose width is inaccurate. It reduces ratio error on both cohorts and remains tied with UVFaceFusion on the small scan-surface subset. Its whole-mesh vertex difference on RealDenseFace is also statistically tied with UVFaceFusion.

## Cross-dataset tradeoffs

- **UVFaceFusion-native scan correction:** On the same 11 RealDenseFace validation scans, the corrected mesh has 2.318 mm mean whole-vertex error versus 6.447 mm for UVFaceFusion and 0.976 mm 12-nose-vertex error versus 3.748 mm. The ratio MAPE is 5.395% versus 8.064% (paired difference -2.669 pp; CI [-5.314, 0.027], borderline). On six external Multiface ratio labels it scores 5.275% versus 8.500% for UVFaceFusion, with a paired difference of -3.225 pp (CI [-4.876, -1.892]). On the four Multiface scan surfaces, however, its nasal surface error is 2.635 mm versus 1.691 mm for UVFaceFusion. It improves mapped RealDenseFace correspondence metrics but loses on the available independent scan-surface comparison.
- **Mixed-domain shape correction:** It reaches 1.41% ratio MAPE versus 8.50% for UVFaceFusion on the six Multiface identities. Its mean nasal scan-surface error is 2.714 mm versus 1.691 mm for UVFaceFusion on the four scan surfaces; paired difference +1.023 mm (CI [+0.808, +1.238]). This is a ratio-only strong result, not a joint geometry-and-ratio winner.
- **Normal-guided mesh refinement:** Three regularization settings were compared on 46 RealDenseFace development subjects. The best setting by face region and ratio reduced face-region error by 1.39 mm (CI [-1.55, -1.23]) and reduced ratio MAPE by 2.06 pp, but did not reduce full-head error. Applied to the stronger UVFaceFusion-native corrected mesh, the train-selected strong-preservation setting increased whole-surface error by 0.239 mm (CI [+0.160, +0.311]), showed no face-region change (+0.020 mm, CI [-0.072, +0.111]), and increased ratio MAPE from 5.395% to 7.575% (+2.181 pp). This loss should not be kept as a refinement of that corrected mesh.

## Metric protocol and limits
- RealDenseFace validation has 11 identities with registered scan meshes. Mesh geometry is compared with the same fixed four scan-derived alar and inner-eye anchors; no ICP is allowed. Whole-vertex and 12-nose-vertex errors use mapped scan correspondences. Ratio MAPE compares the mesh-derived alar width divided by inner-canthal distance with the scan reference.
- The six-subject Multiface cohort supplies independently triangulated 3D alar and inner-eye landmarks, so it supports an external ratio test but not a six-person full-surface test.
- Four Multiface identities have local registered scan surfaces. Their fixed nasal ROI is a surface diagnostic, not a full-face leaderboard. It is the relevant check for whether ratio correction harms the actual nasal surface.
- All exported PLYs have 468 vertices and 898 triangles. Measurement values in the accompanying JSON come from the corresponding PLY's vertices. PLY coordinates are in centimeters in the model's export frame.

## New frozen multi-objective transfer to 3dMDLab

The `coordinates_plus_dense_shape`, rank-100, ridge-100 correction selected by five-fold RealDenseFace training CV was applied unchanged to four iBUG 3dMDLab identities, each with two image inputs and two scan references. No external scan labels entered training or selection. The output still includes a full 468-vertex mesh and mesh-derived measurements.

| External metric | Frozen correction | Face Studio | UVFaceFusion |
|---|---:|---:|---:|
| Width/IWD ratio MAPE | 7.46% | 6.82% | 9.20% |
| Nasal surface Chamfer (%IWD) | 10.21 | 8.15 | 7.48 |
| Central-face surface diagnostic (%IWD) | 26.10 | 21.01 | 18.02 |
| Nose length error (%IWD) | 40.14 | 46.13 | 56.22 |
| Nasal height error (%IWD) | 27.05 | 12.03 | 28.02 |
| Tip-protrusion error (%IWD) | 21.40 | 22.00 | 30.82 |

The paired nasal surface regression is +2.07 %IWD versus Face Studio (95% subject-bootstrap interval [+1.32,+2.87]) and +2.74 versus UVFaceFusion ([+1.83,+3.54]). Central-face error also increases by +5.09 %IWD versus Face Studio ([+3.08,+7.10]) and +8.08 versus UVFaceFusion ([+5.38,+10.79]). Nose length and tip protrusion improve compared with both alternatives; nasal height worsens relative to Face Studio. The width ratio is not reliably better than Face Studio in this four-person sample. This rejects direct transfer of the five-view correction into this two-photo cohort. Mean vertex displacement is 7.8 mm on RealDenseFace validation and 9.1 mm on 3dMDLab, so displacement magnitude alone does not explain the regression. View-count/domain shift remains a hypothesis, not a finding.

External meshes are in `research-data/3dmdlab-realdenseface-multiobjective-meshes/`; the full per-scan scores and paired deltas are in `research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json`.

The central-face score uses uniform triangle-surface samples for all methods; an initial run passed the new mesh as raw vertices while the baselines were sampled. After correcting the sampling, its central-face result is 26.10 %IWD. The earlier 48.55 value is invalid and should not be reused.

### UV-mesh blend ablation

To test whether shrinking the correction toward the mapped UVFaceFusion mesh improves transfer, I ran a fixed 21-alpha grid with alpha chosen by five-fold RealDenseFace training OOF whole-vertex error. The selected alpha was 1.00 (2.877 mm whole-vertex, 1.315 mm 12-nose-point, 3.427% ratio MAPE). Alpha 0.75 gave nearly the same ratio MAPE (3.445%) but worse geometry (3.683 mm and 1.996 mm); on the 11-person validation set alpha 1.00 remained better (2.839 mm / 1.208 mm / 4.225% vs alpha 0.75 at 3.731 mm / 1.894 mm / 4.452%). The full-alpha model was already tested externally and regressed on scan surfaces, so this training-only blend study does not justify choosing an external alpha. Reproduce with `research/experiment_realdenseface_multiobjective_uv_blend.py`; results are in `research-data/realdenseface-multiobjective-uv-blend-ablation.json`.

## Next research step
Compare training-fold, RealDenseFace validation and 3dMDLab per-region residuals, then check units, camera framing and topology. The measured displacement magnitude is similar across validation and external subjects, so it cannot alone justify an OOD gate. Select any attenuation or domain gate only inside training folds. Keep the local alar correction as the surface-preserving external candidate and the native scan corrector as the best multi-ratio in-domain candidate. Add independent scans with matching images, full surface and landmark measures before making cross-domain claims. Continue scoring nose length, nasal height and face-normal tip projection. The normal prior experiment remains a negative refinement result unless a new loss reverses its whole-surface and ratio regressions.

## Reproducibility and mesh outputs
- Primary measurements and comparisons: `research-data/uvfacefusion-local-alar-refinement-results.json`
- Primary experiment: `research/experiment_uvfacefusion_local_alar_endpoint_refinement.py`
- Surface check: `research-data/multiface-fixed-anchor-nasal-surface-score.json`
- Native correction: `research-data/uvfacefusion-native-mesh-correction-results.json`
- Normal-guidance pilot: `research-data/skullptor-normal-estimator/normal-guided-mesh-validation-corrected-init-fixed-metrics.json`
- User-facing mesh and ratio bundle: `outputs/face-studio-native-scan-corrector/nose-focused-mesh-and-ratio-results.json`

## Latest quality-constrained normal refinement (23 Dec 2026)

The differentiable normal-guided refinement now locally projects updates at vertices touching an orientation-reversing triangle. Hyperparameters were selected on 44 training identities and frozen for the 11-subject validation run. Face-region symmetric surface mean improved by 0.469 mm (paired subject-bootstrap 95% CI [−0.579, −0.370]; all 11 improved). Whole-scan change was −0.019 mm (CI [−0.101, +0.063]), so that score is statistically tied. The validation mesh audit found zero degenerate triangles, orientation reversals, or extreme triangle-area ratios among 9,878 triangles; self-intersections were not checked.

This run emits a 468-vertex mesh per subject plus nose width, nose length, nasal height, tip projection, and four corresponding IWD-normalized ratios calculated from that same mesh. Width/IWD MAPE improved from 15.09% to 13.73%, but remained 5.91 percentage points worse than UVFaceFusion. Mean face-region error for the refined mesh was 16.45 mm, versus 15.73 mm for UVFaceFusion and 17.07 mm for VGGTFace: better than VGGTFace and worse than UVFaceFusion on this metric. Measurement MAEs were 3.71 mm alar width, 3.13 mm nose length, 1.89 mm nasal height, and 11.29 mm tip projection. This is not a joint win over the strongest competitor. It also uses oracle scan-anchor alignment and does not establish phone-capture accuracy.

Reproducible output: `research-data/skullptor-normal-estimator/normal-guided-mesh-validation-localproj-final.json`; PLYs: `research-data/skullptor-normal-estimator/normal-guided-mesh-meshes/validation/`. The result supersedes the earlier unconstrained normal mesh claim. Next, compare a scan-supervised, training-fold-selected region-weighted residual objective for nose surface plus width, length, height, and face-normal protrusion, with all measurements recomputed from each candidate PLY. Keep 3dMDLab locked until selection is complete.

## Nasal-weighted reprojection ablation (23 Dec 2026)

The follow-up tested a different mechanism: upweight dense multi-view image reprojection residuals for a fixed nasal patch around bridge, tip, subnasale and alar vertices. On 232 RealDenseFace training subjects, 48 prior/smoothness/region-weight configurations were selected with a five-component joint error objective. The chosen region weight was 0. The data therefore did not support extra nasal reprojection emphasis.

On the untouched 11-person validation split, the selected unweighted multi-view fit reduced fixed-anchor whole-face vertex error by 0.078 mm (95% paired bootstrap CI [−0.125, −0.027]) and 12-point nose vertex error by 0.135 mm ([−0.235, −0.039]) relative to raw Face Studio. Width/IWD MAPE improved by 1.24 percentage points, but the interval crossed zero ([-4.27, +1.77]). Nose-length APE regressed by 0.69 points ([+0.18, +1.17]); nasal-height APE improved by 0.61 points ([-1.19, -0.08]). It does not satisfy the predeclared joint-improvement goal. Against UVFaceFusion mapped into Face Studio topology, it improved whole and nose vertex error and width/IWD ratio in this cohort; those results still need a larger independent external test. The fit requires five calibrated views and should not be presented as a phone-photo result.

Reproduction: `research/experiment_realdenseface_nasal_weighted_reprojection.py`. Results and validation mesh measurements: `research-data/realdenseface-nasal-weighted-reprojection.json`; PLYs: `research-data/realdenseface-nasal-weighted-reprojection-meshes/`.

### Literature check informing the next experiment

The latest source review supports the evaluation choice and the failure analysis. Skullptor predicts cross-view-consistent normals and uses view-facing confidence in inverse-rendering optimization, which supports testing normal cues as geometry supervision; its paper also evaluates dense scan geometry, not nose measurement ratios. Our result therefore needs paired shape and morphometry metrics rather than treating its face-surface gain as sufficient. REALY explicitly reports errors by facial region and provides registered scans and masks, which motivates separate nose and whole-face scores. M3DFB finds that ICP-based evaluation can alter reconstruction-method rankings, so the current fixed-anchor protocol should remain primary and any ICP score should be a separate sensitivity result. Sources: [Skullptor paper](https://arxiv.org/abs/2602.21100), [Skullptor official code](https://github.com/ubisoft/ubisoft-laforge-Skullptor), [REALY](https://arxiv.org/abs/2203.09729), [M3DFB](https://arxiv.org/abs/2505.18025).

## Nose-weighted correction experiment (23 Dec 2026)

To test whether the shape corrector underfit the nose, I added canonical vertex weights to the target space before PCA and ridge fitting. The 12 alar/bridge/tip vertices received weights from 1× to 16×; the rest of the mesh stayed at 1×. The five-fold subject-held-out sweep covered 432 mode/rank/ridge/weight settings. Selection minimized the mean of width-ratio, nose-length, nasal-height and tip-depth APE while requiring whole-face and 12-point nose errors to remain within 0.10 mm of their best CV settings. The selected setting was 16× nasal weight, rank 100, ridge 100.

On 11 held-out RealDenseFace identities, the selected model scored 2.014 mm whole-vertex error, 0.763 mm 12-point nose error and 4.035% width/IWD ratio MAPE. Compared with the previous unweighted rank-100 correction (2.005 mm, 0.769 mm and 4.225%), the differences are small and mixed: whole-face error +0.009 mm, nose error −0.006 mm and ratio MAPE −0.190 percentage points by point estimate; a paired interval for this exact comparison was not recomputed. Against the earlier rank-50 dense-cue baseline, paired changes were −0.071 mm whole-face (95% bootstrap CI [−0.117, −0.018]) and −0.137 mm nose (CI [−0.215, −0.040]); ratio MAPE fell 0.726 points but its interval crossed zero. Against UVFaceFusion mapped to the same topology and aligned on the same targets, it was lower on whole error (2.014 vs 6.447 mm), 12-point nose error (0.763 vs 3.748 mm) and width ratio MAPE (4.035% vs 8.064%). These are 11-person in-domain results using scan-mapped correspondences, not external proof.

The frozen 16× model transferred to four 3dMDLab subjects with no external fitting or selection. Width/IWD MAPE was 7.82%, worse than raw Face Studio at 6.82%, though lower than UVFaceFusion at 9.20%. Nasal surface error was 10.23 %IWD, worse than Face Studio at 8.15% and UVFaceFusion at 7.48%; central-face error was 26.12 %IWD. Thus the nasal emphasis did not solve external mesh fidelity and did not deliver a joint improvement. The four-subject external cohort is small, so treat these as a warning signal rather than a final population estimate.

Conclusion: the selected weight reached the edge of the expanded search grid, yet its extra in-domain gain over weight 1 was negligible and external transfer regressed. Do not continue raising the nose weight or deploy it. The more important next test is to explain capture-domain shift and increase independent scan coverage before another shape correction sweep. Reproduce with `research/experiment_realdenseface_dense_cue_multiobjective_sweep.py`, `research/transfer_realdenseface_multiobjective_to_3dmdlab.py`, and `research/score_3dmdlab_face_studio_surface.py`. Results are in `research-data/realdenseface-dense-cue-multiobjective-sweep.json`, `research-data/3dmdlab-realdenseface-multiobjective-transfer.json`, and `research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json`.

## Two-view reprojection refinement: held-out validation and external rejection (23 Dec 2026)

The controlled RealDenseFace two-view ablation selected its nasal weight only on the 232-subject train split. On the 11 held-out scans, the frozen candidate improved whole-face fixed-anchor vertex error by 0.159 mm, while nose12 and width/IWD changes had paired intervals crossing zero. Nose-length APE regressed by 2.28 percentage points (95% paired CI [+1.17, +3.29]); nasal-height APE improved 1.66 points with a near-zero upper confidence limit. It does not jointly improve over raw Face Studio. It did beat mapped UVFaceFusion on all five selected point metrics in this controlled split.

The unchanged candidate was transferred to four real 3dMDLab identities using two views and camera poses estimated from non-nasal UV correspondences. The initial centimeter/millimeter mismatch generated malformed meshes; those outputs were rejected. After rescaling camera-model geometry into the frozen Face Studio frame and millimeter units, all four outputs passed finite-coordinate and plausible alar-width checks. On the independent scan pilot, however, width/IWD MAPE was 9.74% (raw Face Studio 6.82%, UVFaceFusion 9.20%), nose surface error was 8.82 %IWD (8.15%, 7.48%), and whole central-face error was 21.65 %IWD (21.01%, 18.02%). The candidate-minus-UVFaceFusion nose-surface regression was +1.34 %IWD (95% subject-bootstrap CI [+0.56, +2.23]). Its nose-length error had a favorable point estimate but no resolved paired benefit. This is direct negative transfer evidence; do not integrate this refinement as a general two-view improvement.

Artifacts: `research-data/realdenseface-two-view-nasal-reprojection.json`, `research-data/3dmdlab-two-view-nasal-reprojection-transfer.json`, `research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json`; implementation: `research/experiment_realdenseface_two_view_nasal_reprojection.py` and `research/transfer_two_view_reprojection_to_3dmdlab.py`.

A camera sensitivity check then enforced one shared focal-length scale across the two estimated 3dMDLab views. It passed physical-width sanity checks for only three of four identities; the fourth produced a 25.17 cm alar width and was rejected. No complete-cohort score was computed and no external scan was used to select the camera setup. This does not fix the external regression; it identifies camera scale/pose estimation as a remaining weakness.

## Current research direction: scan-scored 3DDFA-V3 baseline (22 Dec 2026)

The current two-view reprojection candidate is not a general improvement: it wins all five selected metrics against mapped UVFaceFusion on 11 controlled RealDenseFace subjects, but it significantly worsens nose-length APE relative to raw Face Studio (+2.28 percentage points), and its frozen 3dMDLab transfer loses on width/IWD and nasal-surface error. I am retaining it as a research candidate, not replacing the production model.

The literature search identifies 3DDFA-V3 as the most actionable next mesh baseline. Its CVPR 2024 paper introduces part re-projection distance loss, reports separate frontal and side nose-region scan errors on REALY, and the official repository emits full OBJ meshes and provides pretrained assets. Those published results are useful motivation but cannot be compared directly with Face Studio's RealDenseFace values because the benchmark and scoring protocol differ. The relevant experiment is to run 3DDFA-V3 on the exact same held-out RealDenseFace photographs, convert its BFM mesh into a common physical frame without using scan geometry for fitting, then score dense scan surface distances and mesh-derived nose width, nose length, nasal height, and tip protrusion with the existing protocol. Keep single-image and multi-view conditions separate. The first gate is a reproducible inference smoke test and verified checkpoint/asset access; only then run the paired cohort.

### Asset and license gate checked 28 Dec 2026

I inspected the current official repository and its asset instructions. The
inference code is MIT licensed and can emit full meshes and dense landmarks.
The authors point to public Hugging Face assets, but the dataset card does not
state an asset license. Its `face_model.npy` is described as based on BFM,
Exp_Pca and Deep3D. The Basel Face Model's own published license is limited to
internal non-commercial research/evaluation/testing and prohibits distributing
the model or derivatives. That does not establish the terms of this separately
packaged asset. I cloned only the small code repository; I did not download
the model assets or run inference. Keep 3DDFA-V3 as a candidate until the
authors' asset terms or an already-authorized model copy are confirmed. This
avoids spending time on an unmatched baseline whose required topology cannot
yet be used with clear authorization. Sources: [official 3DDFA-V3
repository](https://github.com/wang-zidu/3DDFA-V3), [official asset
instructions](https://github.com/wang-zidu/3DDFA-V3/blob/main/assets/README.md),
[Hugging Face data card](https://huggingface.co/datasets/Zidu-Wang/3DDFA-V3),
and [Basel Face Model license](https://faces.dmi.unibas.ch/bfm/content/basel_face_model/downloads/BFM_NonCommercial_License_Agreement.pdf).

This direction has a method-level hypothesis: semantic part reprojection can reduce nose-region image/shape misalignment, while the current correspondence-driven refinement loses nose length under a joint objective. Falsification: 3DDFA-V3 does not beat frozen Face Studio on the same-subject nasal surface and mesh-derived measurement suite, or improves 2D nose alignment without improving 3D scan error. A future hybrid should only be tried after that baseline and should be selected using grouped training folds, with the held-out RealDenseFace and 3dMDLab cohorts left for final evaluation.

Related evidence: [CVPR 2024 paper and official 3DDFA-V3 repository](https://github.com/wang-zidu/3DDFA-V3); [REALY benchmark](https://realy3dface.com/); [ToFu ICCV 2021 project and code](https://github.com/tianyeli/tofu); [FaceLift ICCV 2025 paper and code](https://github.com/weijielyu/FaceLift). ToFu requires calibrated multi-view input and its official repository says trained model access is by request. FaceLift reconstructs a Gaussian head from one image and evaluates image/identity quality in its main tables, so conversion and scan-surface scoring would be required before treating it as a geometric competitor.

## Cross-metric audit of the current external candidate set (22 Dec 2026)

The shared 3dMDLab scorer contains 20 candidates on the same four people and eight scan references. The best nose-surface point estimate is UVFaceFusion at 7.48 %IWD; raw Face Studio is 8.15 %IWD. The UV-projected surface blend plus component ratio warp is at 7.60 %IWD, statistically tied with UVFaceFusion (paired change +0.13 %IWD, 95% subject-bootstrap CI [−0.08, +0.39]) and significantly worse on whole-face surface error (19.43 vs 18.02 %IWD; candidate-minus-UVFaceFusion CI [+1.01, +1.81]). Its width/IWD ratio MAPE is 4.71% versus UVFaceFusion's 9.20%, but the paired interval crosses zero (−4.49 percentage points, CI [−9.48, +0.42]).

This candidate does have a repeatable measurement-side signal against UVFaceFusion in this pilot: nose-length APE improves by 5.34 percentage points (95% CI [−7.15, −3.97]), nasal-height APE by 8.06 points (CI [−9.87, −6.25]), and tip-protrusion APE by 4.44 points (CI [−7.85, −1.50]). All three pointwise subject changes favor the candidate. Four identities are still too few to claim population-level superiority; use this method as the strongest current multi-measurement hypothesis for a preregistered larger transfer test, while retaining UVFaceFusion as the external nasal-surface baseline.

## Smooth local nasal residual patch (22 Dec 2026)

I tested whether a Gaussian-weighted local blend of the two-view scan-trained mesh residual can improve all nasal measurements while preserving the mapped UVFaceFusion surface elsewhere. Rank/ridge (75/10), patch radius, and blend strength were selected using five-fold subject-held-out RealDenseFace training OOF only. The frozen patch parameters were radius 0.35 IWD and full residual strength. The training selection objective was the equal-weight geometric mean of APEs for width/IWD, nose length/IWD, nasal height/IWD, and tip protrusion/IWD, subject to whole-face and 12-nose-point OOF vertex errors staying within 0.10 mm of the mapped UVFaceFusion base. Tip protrusion was measured from the mesh nose tip to the four-eye-corner plane.

On the 11-person RealDenseFace validation split, the patch reduced whole-vertex error from 10.31 to 8.92 mm (paired change −1.39 mm, 95% bootstrap CI [−1.57, −1.19]) and 12-nose-point error from 6.36 to 2.00 mm (−4.36 mm, CI [−5.15, −3.72]). Nose-length/IWD APE fell from 21.77% to 4.65% (−17.12 pp, CI [−19.32, −14.75]); nasal-height/IWD APE fell from 8.48% to 4.58% (−3.90 pp, CI [−7.95, −0.13]). Width/IWD APE was 8.28% vs 7.63% (difference +0.65 pp, CI [−2.62, +4.13]), and tip-protrusion/IWD APE was 19.79% vs 16.30% (difference +3.49 pp, CI [−4.96, +14.60]). Thus it improved geometric point errors and two ratios, but did not improve all four measures.

On the four-person/eight-scan 3dMDLab transfer pilot, ratio MAPE was 9.18% vs 9.41% for the *mapped 468-point UVFaceFusion base* and 6.82% for raw Face Studio; the candidate-minus-base CI crossed zero. Nose surface error was 7.94 vs 7.66 %IWD (difference +0.28, CI [−0.08, +0.66]), and central-face error was 19.05 vs 18.92 %IWD (difference +0.12, CI [−0.06, +0.38]); both were statistically unresolved. Nose-length APE was 34.32 vs 56.22 %IWD for UVFaceFusion (−21.90 pp, CI [−24.59, −19.16]) and 46.13 for raw Face Studio (−11.81 pp, CI [−14.35, −9.27]). Nasal-height APE was 22.50 vs 28.02 %IWD for UVFaceFusion (−5.52 pp, CI [−6.77, −4.72]), but worse than raw Face Studio at 12.03% (+10.47 pp, CI [+7.76, +13.19]). Tip-protrusion APE was 28.48 vs 30.82 %IWD for UVFaceFusion (difference −2.35, CI [−7.78, +3.08]) and worse than raw Face Studio at 22.00% (+6.47, CI [+2.84, +10.53]). The common-scorer comparison against the full UVFaceFusion mesh is reported below.

Interpretation: local scan-trained residuals improve nose length across these cohorts and nasal height relative to UVFaceFusion, but do not beat raw Face Studio on the full external measurement set or improve external nasal surface error. This remains a research candidate, not a general model replacement. The 11-person validation cohort has been reused in previous experiments and is no longer an untouched project-wide test set; the four external identities remain a small pilot. All 15 generated PLYs were reopened, confirmed as 468-vertex triangle meshes, and their saved mesh measurements were recomputed (maximum absolute discrepancy 3.46e−7 cm). Reproduce with research/experiment_two_view_uvfacefusion_local_nasal_patch_3dmdlab.py; result JSON and PLYs are under research-data/two-view-uvfacefusion-local-nasal-patch*.

I round-trip parsed all four independent-focal PLYs and the three valid shared-focal sensitivity PLYs, then recomputed each saved ratio and mesh measurement. Maximum absolute discrepancies were 2.96e-9 in ratio and 8.54e-9 cm in measurement, consistent with float formatting. The fourth shared-focal subject was rejected before PLY export by the dimensional guard.


## Shared external-score audit of the local nasal patch (22 Dec 2026)

I added the frozen two-view UVFaceFusion local nasal residual patch to the shared 3dMDLab scorer and reran it with the same scan samples, masks, alignment anchors, and 20 existing candidate definitions. This is an evaluation-only transfer; no 3dMDLab scan was used to train or select the method. The patch emits the Face Studio 468-vertex topology, and the scorer checks topology before comparing it.

Against full UVFaceFusion on the same two photos, the patch has 9.18% width/IWD ratio MAPE versus 9.20% for UVFaceFusion (paired 95% subject-bootstrap CI for candidate-minus-UVFaceFusion: −3.48 to +3.44 percentage points, unresolved). Nose-surface error is 7.92 versus 7.48 %IWD (difference +0.45, CI [+0.09, +0.77]); whole central-face surface error is 19.18 versus 18.02 %IWD (difference +1.17, CI [+0.96, +1.37]). So the patch regresses on both geometric surface measures against the full competitor.

Its three landmark measurements remain mixed. Nose-length APE is 34.32 versus 56.22 %IWD for UVFaceFusion (difference −21.90 pp, CI [−24.59, −19.16]); nasal-height APE is 22.50 versus 28.02 (−5.52 pp, CI [−6.77, −4.72]); tip-protrusion APE is 28.48 versus 30.82 (−2.35 pp, CI [−7.78, +3.08], unresolved). Compared with raw Face Studio, it improves nose length (46.13 to 34.32; CI [−14.35, −9.27]) and central-face surface error (21.01 to 19.18; CI [−3.17, −0.50]), but worsens nasal-height and tip-protrusion error (both CIs above zero). The overall width-ratio difference versus raw Face Studio is unresolved.

This reconciles the earlier local-patch transfer numbers: the patch’s own experiment scores its corrected 468-point base against the *mapped 468-point UVFaceFusion mesh*. The shared scorer also evaluates the full, higher-resolution UVFaceFusion mesh. These are different comparisons, and only the latter is the direct full-model competitor comparison. Keep the patch as a nose-length correction candidate; do not call it an overall geometric improvement. The strongest 3dMDLab multi-measurement lead remains the separate UV-projected surface blend plus component ratio warp (4.71% ratio MAPE, 7.60 %IWD nose surface, versus 9.20% and 7.48% for UVFaceFusion), with a worse whole-face surface score (19.43 vs 18.02 %IWD).

The revised shared result is [the full candidate comparison JSON](../outputs/face-studio-native-scan-corrector/3dmdlab-shared-candidate-comparison-after-local-patch.json). Reproduce it with `python research/score_3dmdlab_face_studio_surface.py`.

### Baseline update from current literature

Pixel3DMM is now an ICLR 2026 method: it predicts per-pixel UV and surface-normal cues and fits a FLAME mesh; its paper says training spans over 1,000 identities and 976,000 images. The NeRSemble single-view benchmark currently lists RealDenseFace at 1.610 mm Chamfer-L1 and Pixel3DMM at 1.659 mm for its 20-person neutral/posed evaluation. Those results are not directly comparable to our two-view 3dMDLab pilot or AST-Face diagnostic, but they make RealDenseFace and Pixel3DMM a more relevant mesh baseline pair than treating 3DDFA-V3 as the only next competitor. NoW's official evaluation also reports scan-to-mesh distance after landmark initialization and rigid alignment; NeRSemble uses landmark initialization, ICP, directional mesh distance, and normal similarity. We should predefine our matched protocol and report its custom regional metrics separately instead of implying they are official leaderboard scores.

Sources: [ICLR 2026 Pixel3DMM paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/527dad0b9159805289906d5740a0bdd3-Abstract-Conference.html), [NeRSemble single-view benchmark](https://kaldir.vc.cit.tum.de/nersemble_benchmark/benchmark/svfr), and [official NoW metric description](https://now.is.tue.mpg.de/).

## Dense mesh preserving nasal correction (22 Dec 2026)

The 468-point local residual patch had a measurable nose-length benefit but regressed against the full UVFaceFusion surface. To preserve the competitor's high-resolution geometry, I lifted the same frozen residual onto the dense UVFaceFusion mesh. The residual prediction remained selected from RealDenseFace alone; lift parameters were selected by five-fold subject-held-out RealDenseFace predictions, subject to whole-face and 12-nose-point vertex error gates. The selected lift uses one nearest canonical control with softened inverse-distance interpolation (softening 0.005 inner-canthal distances). The separate alar-width ratio predictor was also selected on RealDenseFace training folds. Neither correction used 3dMDLab scans for fitting or selection.

On the four-person/eight-scan 3dMDLab pilot, the combined dense correction plus alar ratio warp measured 5.11% width/IWD MAPE versus 9.20% for full UVFaceFusion and 6.82% for raw Face Studio. Candidate-minus-UVFaceFusion was −4.09 pp (subject bootstrap 95% CI [−7.56, −0.75]); however, the Student-t interval was [−10.42, +2.24] and the exact two-sided subject sign-flip p was 0.25. With only four independent people, the width result is promising but not statistically secure at a conventional 0.05 threshold.

Nose surface error was 7.74 versus 7.48 %IWD for UVFaceFusion (difference +0.27, bootstrap CI [−0.10, +0.64], t interval [−0.45, +0.98], exact p=0.50). Whole central-face surface error was 18.12 versus 18.02 %IWD (difference +0.10, bootstrap CI [−0.13, +0.35], t interval [−0.38, +0.58], exact p=0.75). The earlier significant surface regressions of the 468-point patch were no longer present after lifting onto the dense mesh.

Nose-length error fell from 56.22 to 34.32 %IWD (difference −21.90, bootstrap CI [−24.59, −19.16], t interval [−27.02, −16.77], exact p=0.125). Nasal-height error fell from 28.02 to 22.51 (difference −5.52, bootstrap CI [−6.76, −4.72], t interval [−7.57, −3.46], exact p=0.125). Tip-protrusion error was 28.47 versus 30.82 (difference −2.35, bootstrap CI [−7.78, +3.08], t interval [−13.05, +8.35], exact p=0.50). Length and height changes have the same direction for all four subjects, but the exact test cannot reach p<0.05 with n=4.

Relative to the 468-point UV-surface blend plus component ratio warp, this dense candidate has similar width MAPE (5.11 vs 4.71%, paired t interval for change [−1.56, +2.37] pp), similar nose surface, lower whole-face surface error (paired bootstrap change −1.31 %IWD, CI [−1.89, −0.96]), and lower nose-length error (change −16.56 pp, CI [−17.73, −14.34]); nasal-height error is higher by 2.55 pp (CI [+1.47, +4.28]). It is a promising Pareto candidate in this pilot, not a broad superiority claim.

The eight exported dense PLY meshes preserve UVFaceFusion topology: four patch-only and four patch-plus-ratio-warp outputs. Full per-subject evidence is in the [same-protocol comparison JSON](3dmdlab-shared-candidate-comparison-after-local-patch.json), the [dense transfer record](two-view-uvfacefusion-local-nasal-patch-dense-transfer.json), and the [RealDenseFace-only lift-selection grid](two-view-uvfacefusion-local-nasal-patch-dense-lift-selection.json). The mesh folder is [here](meshes/two-view-uvfacefusion-local-nasal-patch-dense/). Reproduce with `research/select_dense_nasal_patch_lift.py`, `research/experiment_lift_local_nasal_patch_to_uvfacefusion.py`, and `research/score_3dmdlab_face_studio_surface.py`.

Next research step: freeze this candidate and evaluate it on a larger untouched 3D-scan cohort with the same 2D views for Face Studio and UVFaceFusion. For a paper-grade claim, expand independent sample size and report exact subject-level tests alongside bootstrap and parametric intervals; do not use the four-person pilot to retune it.
