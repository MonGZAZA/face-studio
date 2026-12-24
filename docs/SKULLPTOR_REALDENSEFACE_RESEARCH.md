# Multi-view normal reconstruction research: Skullptor transfer

## Why this is the next reconstruction experiment

Skullptor (CVPR 2026) is a recent method that directly targets the weak point in the current scan-trained correction: it predicts surface normals jointly across views with camera-aware cross-attention, then refines a mesh against those normals. Its paper evaluates 3 to 26 views and uses calibrated camera poses. That is closer to the current five-view reconstruction problem than a single-image FLAME regressor. The published method was trained on private data, so the paper checkpoint is not available for an exact reproduction. The public repository provides the DAViD monocular normal model as a lower-quality initialization and documents training a multi-view model on a custom scan corpus.

This is a method and data-domain match, not yet an accuracy result. Skullptor's primary capture is a light stage with known cameras. RealDenseFace is also calibrated studio capture; it is a strong place to test the model mechanics, but it cannot establish transfer to casual phone photos. Its high-resolution remeshing output also differs from Face Studio's 468-vertex mesh, so compare both fixed-anchor surface error and mesh-derived nose measurements after a documented correspondence/registration step.

## Prepared paired corpus

`research/prepare_skullptor_realdenseface.py` creates Skullptor's expected `textured/`, `normals/`, and `camera_params.npy` structure from the locally staged RealDenseFace-Ava256 data. It renders smooth scan normals from the registered 5,023-vertex FLAME meshes using the official per-camera intrinsics and extrinsics. RGB and normal maps use the same center crop and 512 x 512 resize. The scan target is used only to create training labels and later to score the untouched validation subjects.

Prepared corpus:

| Split | Subjects | Views each | RGB/normal pairs | Use |
| --- | ---: | ---: | ---: | --- |
| Official train | 243 | 5 | 1,215 | Training and training-only selection |
| Official validation | 13 | 5 | 65 | Frozen subject-disjoint evaluation |

The cached-FaRL masked corpus is now generated for all 243 training and 13 validation subjects (five 512 x 512 views each). Every input image SHA-256 matches its staged source, every target is present at 512 x 512, and source-subject IDs are disjoint between splits. Visible scan-normal coverage ranges from 554 to 131,266 pixels per training view (median 69,013) and 1,405 to 118,525 per validation view (median 73,232). Three training and one validation views have fewer than 3,000 pixels; these are explicitly retained in the manifest for review. Three training views had multiple detector hits and use the largest face box. The FaRL mask retains face components, ears, and neck while excluding background, clothing, hair, glasses, and hats, then intersects that result with the rendered registered-scan silhouette. FaRL masks are pseudo-labels, not independent ground truth; the low-overlap and multi-face cases need review before drawing accuracy conclusions.

I generated a separate set of runtime masks for the same 1,280 RGB views with FaRL using RGB only. These do not intersect the scan silhouette and can be used for inference/remeshing without leaking held-out scan geometry. The audited manifest has all 256 subjects and 1,280 masks at 512 x 512, each binary with 25,844–144,789 visible pixels (median 80,939). Reproduce using `research/prepare_skullptor_runtime_masks.py`; output is under ignored `research-data/skullptor-realdenseface/*/neutral/masks/` and `runtime-mask-manifest.json`.

To check the pseudo-mask against an independent label source, `research/audit_skullptor_visibility_masks.py` compares it with official Ava-256 segmentation on the five selected training subjects whose original segmentation tar files are locally present (25 views). Both masks are intersected with the same rendered scan silhouette. Macro per-view IoU is 0.798, precision 0.978, and recall 0.814; IoU p10/median/p90 is 0.634/0.837/0.959. This is useful evidence that FaRL masks are conservative and mostly align with Ava labels, but five subjects are a small, availability-selected subset and the Ava labels themselves may contain errors. The report is ignored under `research-data/skullptor-realdenseface/visibility-mask-audit.json`.

Reproduce preparation with:

```powershell
research-data/dense-cuda-build-venv/Scripts/python.exe research/prepare_skullptor_realdenseface.py --split both --visibility-source farl
```

## Evaluation plan

1. The independent-view DAViD evaluation is complete. Its calibrated held-out mean is 29.90 degrees. A separately trained Face Studio camera-conditioned U-Net reaches 15.97 degrees on the same studio validation identities.
2. Run the same mesh optimization for the local U-Net and the unmodified Face Studio fusion. DAViD is currently a weaker normal prior. Compare with UVFaceFusion and VGGTFace under fixed alignment, surface sampling, and nose measurement definitions.
3. Select all optimizer settings on the 243 training subjects only. Keep the 13 validation subjects out of model, loss, smoothing, or renderer selection.
4. If the five-view studio experiment improves on the frozen validation split, transfer the fixed model and settings to existing independent phone/scan cohorts only where camera poses can be supplied without scan fitting. Label any cohort without reliable camera calibration as unsupported.

The Skullptor source is already staged locally at `work/skullptor` (revision `ebec9cf6d2b0547a8a15bd4bcfbf45850b7ff105`). Its README pins Python 3.10 and the requirements pin PyTorch 2.4.1 + CUDA 12.1; the existing Windows research environment is Python 3.11 with PyTorch 2.11 + CUDA 12.8. It also lacks `torch_scatter` and `camorph`, and the source imports a compiled `continuous_remeshing` vendor module which is not present. The DAViD Base checkpoint is staged locally at `work/skullptor/.data/david_models/`; the separate Large checkpoint is not needed for the current experiment. The public repository does not redistribute its trained multi-view weights, so even after setup this would test a DAViD-initialized pipeline, not reproduce the paper's private-data-trained Skullptor model. DAViD Base is 428.42 MB; DAViD Large is 1,314.13 MB. Its model card states MIT licensing; Skullptor's source/model license is research-only copyleft. Do not put either model or derived licensed assets in git or the product branch.

## Current status

The scan-normal corpus and separate RGB-derived inference masks are prepared and audited. A local camera-conditioned normal predictor trained from scratch is evaluated below. DAViD Base weights are downloaded locally and evaluated below; inference used CPU ONNX Runtime. The full Skullptor remeshing optimizer remains unavailable in this Windows environment because its required compiled dependency is missing, and its purpose-trained multi-view checkpoint is not redistributed.

Sources: [Skullptor paper](https://arxiv.org/abs/2602.21100), [official code, training instructions, and license](https://github.com/ubisoft/ubisoft-laforge-Skullptor), [DAViD model and license](https://github.com/microsoft/DAViD), [DAViD surface-normal model card](https://github.com/microsoft/DAViD/blob/main/model_cards/surface_normal_model.md).

## DAViD Base normal-estimator baseline

The official DAViD model card reports 428.42 MB for Base versus 1,314.13 MB
for Large. Mean angular error is 17.33° versus 17.15° on Goliath-Face and
15.72° versus 15.37° on Hi4D. Since the reported difference is modest and
those datasets do not establish performance on our target-domain meshes, the
first local run uses Base. The larger checkpoint will be considered only if
Base normal predictions agree with our scan-derived normals and a subsequent
mesh stage looks promising.

The evaluator used 16 deterministic training identities only to resolve
the normal-channel coordinate frame, then scored the untouched 13 validation
identities at five views each. A further affine residual was selected by
four-fold subject-held-out training-only validation. The calibrated held-out
macro mean angular error is 29.90 degrees (subject bootstrap 95% CI
28.58–31.49), median 26.78 degrees, and p90 53.58 degrees. The frame-only mean
was 37.58 degrees. Calibration improved all 13 subjects by a mean 7.68 degrees.
CPU inference averaged 0.91 seconds per view. This remains a normal-prediction
diagnostic, not a 3D mesh result. The public DAViD model card documents BGR float inputs in [0,1]
and 512 x 512 output maps, and its runtime source provides the padding/resizing
implementation used by the evaluator.



## DAViD Base on RealDenseFace

The public Base checkpoint was evaluated with training-only channel-frame and affine calibration. On the 13 held-out subjects, the macro mean angular error was 29.90 degrees (95% subject bootstrap CI 28.58–31.49), median 26.78 degrees, p90 53.58 degrees. Mean CPU inference was 0.91 seconds per view. A separate Face Studio camera-conditioned U-Net, trained on RealDenseFace training identities, scored 15.97 degrees macro mean on these same 13 validation identities. This is a domain-specific normal result, not a mesh win, and the U-Net must still be tested through scan-scored mesh refinement. The DAViD and U-Net outputs are not directly comparable to each other’s published scores on other datasets. Full DAViD result: esearch-data/david-base-realdenseface-normal-eval.json; pixel maps: esearch-data/david-base-realdenseface-validation-normals.npz.



## Local camera-conditioned normal and mesh refinement results

A small U-Net was trained from scratch on the prepared paired corpus. Inputs are RGB, RGB-derived FaRL masks, and the known camera rotation; the target is the registered scan’s rendered world-space normal map. Training used 195 identities, with a subject-disjoint 48-identity training-only early-stop split. The selected checkpoint is epoch 59. On all 13 official held-out identities and five views each, macro mean angular error is 15.97 degrees; pixel median is 12.31 degrees and p90 is 31.57 degrees. These are normal-map diagnostics, not a standalone reconstruction claim.

The mesh experiment starts with the exact FaceStudio 468-vertex five-view reconstruction. A differentiable optimizer matches its rendered normals to the network predictions and its silhouette to the RGB-derived FaRL mask, with displacement and edge-smoothness penalties. Its normal loss uses the Skullptor-style per-pixel view-facing confidence weight with alpha 2. The scan does not enter the optimizer loss. The established four-anchor scan alignment is applied equally to baseline and candidate for evaluation; it is an oracle alignment unavailable in an ordinary phone capture. Optimizer weights were selected on 44 training identities, then frozen before evaluating the 11 validation subjects with complete FaceStudio detections. The other two validation identities lack complete detector coverage.

| Held-out metric (11 subjects) | FaceStudio | Normal-guided | Change |
|---|---:|---:|---:|
| Face-region symmetric surface mean | 16.92 mm | 15.25 mm | -1.67 mm; 95% subject bootstrap CI -1.88 to -1.46; 11/11 improved |
| Whole-scan symmetric surface mean | 44.26 mm | 44.43 mm | +0.18 mm; 95% CI -0.08 to +0.45 |
| Nasal width / inner-eye ratio MAPE | 15.09% | 12.38% | -2.70 percentage points |
| Alar width MAE | 2.34 mm | 3.29 mm | +0.95 mm |
| Nose length MAE | 4.05 mm | 4.44 mm | +0.39 mm |
| Nasal height MAE | 3.32 mm | 3.34 mm | +0.01 mm |
| Tip projection MAE | 13.24 mm | 5.87 mm | -7.37 mm |

The refined mesh’s face-region surface mean (15.25 mm) is lower than UVFaceFusion (15.73 mm) and VGGTFace (17.07 mm) under the same anchor alignment and scorer. UVFaceFusion remains better on nasal ratio MAPE (7.82% versus 12.38%); the refined mesh is slightly better than VGGTFace (12.93%). The whole-scan result is statistically tied, and three of the four reported nasal measurement MAEs are unchanged or worse. This is a specific in-domain improvement over FaceStudio face-region surface error, not an overall state-of-the-art or phone-photo result.

Training-only selection compared uniform normal weighting with alpha 2 on the same 44 identities. Alpha 2 gave a 1.44 mm mean face-region gain and 8.38% ratio MAPE, versus 1.41 mm and 8.83% with uniform weights. Both remained weaker than UVFaceFusion on the ratio metric. Applying the same normal refinement to an already UV-corrected mesh worsened its face-region error by 0.20 mm (95% CI +0.02 to +0.39) and its ratio MAPE by 5.21 points. The normal cue is therefore useful for the raw FaceStudio initialization in this cohort, but does not improve every initialization or every measurement.

The final validation report is `research-data/skullptor-normal-estimator/normal-guided-mesh-validation-view2.json`. The exploratory uniform-weight result and corrected-initialization negative control are also saved in the ignored research-data directory. Reproduce normal training and diagnostics with `python research/train_realdenseface_camera_normal_predictor.py` and `python research/evaluate_realdenseface_camera_normal_predictor.py`. Reproduce the mesh run in the configured CUDA environment with:

```powershell
research-data/dense-cuda-build-venv/Scripts/python.exe research/experiment_realdenseface_normal_guided_mesh_refinement.py --split validation --silhouette-weight 0.15 --displacement-weight 0.03 --smoothness-weight 0.025 --view-weight-alpha 2 --output research-data/skullptor-normal-estimator/normal-guided-mesh-validation-view2.json
```

The detailed report and baseline/refined PLY meshes remain under ignored `research-data/skullptor-normal-estimator/`. This remains research-only; no production source was changed.

## Triangle-orientation-constrained follow-up

The first held-out normal-guided run above improved face-region distance, but
its mesh-quality audit found 240 orientation reversals among 9,878 triangles.
That candidate is not a safe mesh result. Training experiments rejected a
global per-step backtracking rule because it nearly stalled the optimizer.
Repeated per-step local projection also caused excessive rejected steps. The
selected method instead runs the normal/silhouette optimizer without changing
its updates, then contracts only vertices touching triangles whose signed area
ratio is outside [0.1, 10] relative to the aligned starting mesh. This keeps
the normal-driven deformation intact and repairs the small set of invalid
triangles afterward.

The final projection rule was selected with 44 training identities; the
quality audit uses only IDs listed in the run report because stale mesh
directories from earlier experiments remain on disk. Training face-region
surface distance changed by −1.445 mm (95% subject-bootstrap CI
[−1.656, −1.242]); whole-scan distance changed by +0.343 mm (CI [+0.175,
+0.511]); and nasal-width ratio MAPE changed from 12.22% to 8.08%. The frozen
settings are silhouette 0.15, displacement 0.03, edge smoothness 0.025,
view-facing confidence alpha 2, orientation penalty 0, and final local area
projection enabled. Across 39,512 training triangles, the audit found zero
degenerate triangles, orientation reversals, or area ratios outside [0.1, 10].
The projection corrected 1,443 pre-projection outlier triangles, required a
mean of 3.86 contraction passes per subject, and fell back on none.

On the untouched 11-subject validation set, the constrained candidate reduced
face-region symmetric surface mean by 1.660 mm (95% CI [−1.874, −1.444], all
11 improved). Whole-scan surface mean was statistically tied (+0.178 mm, CI
[−0.078, +0.466]). Ratio MAPE changed from 15.09% to 12.16%, still worse than
UVFaceFusion at 7.82%, but slightly better than VGGTFace at 12.93%. Alar-width
MAE increased from 2.34 to 3.26 mm; nose-length MAE increased from 4.05 to
4.55 mm; nasal-height MAE decreased from 3.32 to 3.20 mm; tip-projection MAE
decreased from 13.24 to 8.96 mm. Across all 9,878 validation triangles, the
audit found zero degenerate triangles, orientation reversals, or area ratios
outside [0.1, 10]. It corrected 306 pre-projection outliers in a mean of 3.64
passes per subject with no fallback. Self-intersections were not tested.

This is a verified quality-constrained improvement on the defined face-region
surface metric over Face Studio under the same oracle four-anchor alignment.
It does not establish a whole-scan or overall nose-measurement win, does not
beat UVFaceFusion on nasal ratio, and does not establish phone-capture
accuracy. Reproduce with:

```powershell
research-data/dense-cuda-build-venv/Scripts/python.exe research/experiment_realdenseface_normal_guided_mesh_refinement.py --split validation --silhouette-weight 0.15 --displacement-weight 0.03 --smoothness-weight 0.025 --view-weight-alpha 2 --orientation-final-projection --output research-data/skullptor-normal-estimator/normal-guided-mesh-validation-finalproj-area.json
research-data/dense-cuda-build-venv/Scripts/python.exe research/audit_realdenseface_normal_mesh_quality.py --split validation --subjects-from research-data/skullptor-normal-estimator/normal-guided-mesh-validation-finalproj-area.json --output research-data/skullptor-normal-estimator/normal-guided-mesh-quality-validation-finalproj-area.json
```

## Local alar calibration on the constrained mesh

The quality-constrained normal-guided mesh still had a 12.16% nasal-width
ratio MAPE. I fit an affine ratio calibration on the 44 training identities,
using five subject-folds, and blended its prediction with the UVFaceFusion
ratio. A smooth local alar displacement changes the FaceStudio mesh while
keeping the rest of the normal-guided surface. The training-only sweep selected
a 30% calibrated-normal / 70% UVFaceFusion ratio blend, full application of
that target, and a Gaussian radius of 0.50 inner-canthal distances. Its OOF
ratio MAPE was 4.94% versus 5.78% for UVFaceFusion alone. Sigma, blend and
correction fraction were chosen on training identities; validation was not
used for selection.

On the same 11 validation identities, the requested target-ratio MAPE was
7.33%, versus 12.16% for the constrained normal-guided mesh and 7.82% for
UVFaceFusion. Re-measuring the actual exported mesh at the four landmarks
gives 7.13% MAPE because the Gaussian alar field also moves the eye anchors
slightly. The actual mesh-ratio comparison versus UVFaceFusion is not
statistically resolved. Face-region surface mean changed from
15.259 to 15.229 mm (−0.030 mm, CI [−0.046, −0.015], better on 10/11). Whole
surface mean changed from 44.436 to 45.173 mm (+0.737 mm, CI [−0.548, +1.929]),
which is statistically tied. Direct PLY re-audit found zero degenerate
triangles, orientation reversals, or triangle-area ratios outside [0.1, 10]
across all 9,878 triangles.

Nose dimensions remain mixed. Against the mapped scan measurements, alar-width
MAE was 2.53 mm (−0.73 mm versus the normal-guided mesh, CI [−3.02, +1.34]);
nose-length MAE was 5.01 mm (+0.47, CI [+0.16, +0.75]); nasal-height MAE was
3.48 mm (+0.28, CI [−0.20, +0.74]); and tip-projection MAE was 9.07 mm (+0.12,
CI [+0.06, +0.17]). The ratio and face-region gains therefore do not imply a
general improvement in nose shape. Reproduce the train-only sweep, held-out
scores, and PLY exports with:

```powershell
research-data/dense-cuda-build-venv/Scripts/python.exe research/experiment_normal_guided_local_alar_correction.py
```

The per-subject multi-ratio audit is saved in `research-data/realdenseface-mesh-measurement-ratio-study.json` and reproduced with `research/score_realdenseface_mesh_measurement_ratios.py`. It compares mesh-derived alar width, nose length, nasal height, and eye-plane-normal tip-to-bridge projection to scan references on all 11 held-out RealDenseFace identities. Keep the separate canonical z-depth ratio labeled separately because it disagrees with the face-normal projection measurement.

## Image-conditioned alar residual with eye-locked mesh realization

I next tested whether the five-view image-crop descriptor adds a residual cue
to the normal-calibrated / UVFaceFusion ratio blend. A ridge head predicts a
log ratio correction from crop features; penalty selection is repeated inside
each subject-held-out fold. The residual fraction is selected from those
out-of-fold predictions only. At inference, a four-anchor radial-basis warp
sets the two alar endpoints to the requested ratio while constraining both
inner-canthal endpoints to remain fixed. This avoids changing the ratio
denominator as a side effect of the local warp.

On the 44-subject training OOF set, actual mesh-ratio MAPE changed from 5.12%
to 4.89%. On all 11 held-out validation identities, actual mesh-ratio MAPE was
6.83%, versus 7.13% for the previous Gaussian-warp hybrid and 7.82% for
UVFaceFusion. The paired change versus the previous hybrid was −0.30 percentage
points (95% CI [−1.25, +0.69], better on 7/11); against UVFaceFusion it was
−0.99 points (CI [−3.20, +1.02], better on 8/11). Neither comparison resolves
a ratio win on this small validation cohort. Crop features were available for
10/11 validation subjects; the method abstained from the crop residual for the
remaining subject.

Whole-surface error changed by +0.008 mm versus the previous hybrid (95% CI
[+0.0001, +0.0159]); face-region error changed by +0.006 mm (CI [+0.0020,
+0.0104]). Both surface differences are tiny and favor the previous hybrid.
Alar-width MAE was 2.45 mm, a nonsignificant −0.08 mm versus the previous
hybrid. Nose-length, nasal-height, and tip-projection MAE were effectively
unchanged. Mesh audit found zero degenerate or flipped triangles and zero
area ratios outside [0.1, 10]. This is a useful consistency improvement to
the correction geometry, not a demonstrated overall accuracy improvement.

I then compared three feature representations selected by the same training
fold protocol: the raw 640-D crop vector, a 128-D mean over the five views,
and a 256-D mean-plus-standard-deviation vector. The 128-D pooled feature had
the best training OOF actual mesh-ratio MAPE (4.84% versus 5.12% before the
crop residual) and was selected without validation labels. It scored 6.78% on
the 11 held-out subjects. Relative to the previous hybrid's actual 7.13%, the
change was −0.36 percentage points (95% CI [−1.34, +0.66], better on 7/11).
Against UVFaceFusion's 7.82%, it was −1.05 points (CI [−3.32, +1.07], better
on 8/11). Neither ratio comparison is statistically resolved. Whole-surface
error increased by 0.012 mm (CI [+0.003, +0.020]) and face-region error by
0.0069 mm (CI [+0.0030, +0.0108]) versus the previous hybrid. Saved PLYs were
re-read directly: their measured ratios match the report exactly and all
9,878 triangles passed the degeneracy, orientation, and area-ratio checks.
The pooled crop residual is therefore a ratio-focused research candidate,
not a broader reconstruction improvement. Reproduce with
`research/experiment_normal_guided_crop_feature_pooling.py`.

## Frozen DINO prior for scan-normal prediction

The from-scratch normal U-Net was the main limitation in the current
normal-guided path. I trained a second decoder on frozen DINO ViT-B/16 patch
features from the already available Pixel3DMM UV checkpoint. Only the DINO
image encoder is reused; the output decoder is newly trained for camera-
conditioned scan normals. The 195 fit identities, 48 early-stop identities,
and 13 official validation identities are subject-disjoint.

The new predictor's macro validation normal error was 14.64 degrees, compared
with 15.97 degrees for the scratch U-Net. The paired DINO-minus-scratch change
was −1.33 degrees (95% subject bootstrap CI [−1.59, −1.04]); all 13 subjects
improved. This is direct evidence that the pretrained visual features improve
normal estimation on this controlled scan cohort.

Using those normals in the existing constrained mesh optimizer gave a more
mixed result. With optimizer weights held fixed, DINO-only meshes reduced
face-region surface error by 0.192 mm against the scratch-normal meshes (95%
CI [−0.362, −0.018]); whole-scan error changed by −0.082 mm (CI [−0.207,
+0.057], tied). Raw DINO mesh width-ratio MAPE increased by 5.67 percentage
points (CI [+0.42, +10.40]). A train-fitted ratio calibration and eye-locked
local warp reduced DINO ratio MAPE from 17.83% to 7.11%, close to the scratch
hybrid's actual 7.13%, but whole-scan error increased by 1.22 mm versus the
uncorrected DINO mesh (CI [−0.14, +2.43]). This correction therefore does not
produce an overall nose-geometry win.

I then blended the calibrated scratch and DINO meshes. The DINO mesh weight
was selected as 0.20 using training scans only, minimizing an equal-relative
objective over whole-surface error, face-region error, and actual mesh-ratio
MAPE. On the 11 held-out validation scans, the blend reduced face-region error
by 0.063 mm versus the scratch hybrid (95% CI [−0.100, −0.026]), while whole-
scan error rose by 0.082 mm (CI [−0.012, +0.180]) and actual width-ratio MAPE
changed by −0.10 points (CI [−0.239, +0.023]). Those latter differences are
not statistically resolved. All output meshes passed the triangle
degeneracy, orientation, and area-ratio checks. This is the strongest new
candidate so far for a small face-region improvement with the width metric
preserved, but it is not a general reconstruction win and has no phone-photo
validation.

Reproduce the DINO normal training with
`research/train_realdenseface_dino_camera_normal_predictor.py`; the frozen
encoder checkpoint was already present at `research-data/dense-weights/uv.ckpt`.
The constrained DINO mesh run uses
`research/experiment_realdenseface_normal_guided_mesh_refinement.py --split validation --normal-predictor dino-vitb16 --orientation-final-projection`.
The ratio calibration and mesh blend are reproduced with
`research/experiment_realdenseface_dino_ratio_recalibration.py` and
`research/experiment_realdenseface_normal_mesh_blend.py`.
Reproduce with `research/experiment_normal_guided_image_crop_blend.py`; output
and validation meshes are under the ignored `research-data/skullptor-normal-estimator/` directory.

## Robust multi-view normal-consensus ablation

Recent multi-view normal-integration work uses consistency across posed views
to recover a shared surface ([SuperNormal, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Cao_SuperNormal_Neural_Surface_Reconstruction_via_Multi-View_Normal_Integration_CVPR_2024_paper.pdf)). I tested a lightweight Tukey-style angular reliability weight: normal pixels beyond a threshold progressively lose influence during mesh optimization. This is a consistency proxy, not a reproduction of SuperNormal's neural surface method.

Thresholds of 30 and 60 degrees were tested with the same optimizer settings and final triangle-area projection as the constrained baseline. Results below are paired on the 44 shared training identities. The current input manifest also supplies two additional usable training identities, which are not part of the paired comparison.

| Normal threshold | Face-region change vs. constrained baseline | 95% paired subject bootstrap CI | Width-ratio MAPE change | Decision |
|---:|---:|---:|---:|---|
| 30° | +1.49 mm | [+1.27, +1.70] | +3.98 pp | Reject |
| 60° | +0.20 mm | [+0.06, +0.34] | +3.02 pp | Reject |

Both settings reduced whole-surface error for some subjects, but neither
matched the baseline face-region or width-ratio results. The held-out
validation set was not used because training evidence already rejected both
settings. Reproduce with `research/experiment_realdenseface_normal_guided_mesh_refinement.py --split train --silhouette-weight 0.15 --displacement-weight 0.03 --smoothness-weight 0.025 --view-weight-alpha 2 --orientation-final-projection --normal-robust-threshold-degrees 30` (replace `30` with `60` for the second run). Reports are saved under ignored `research-data/skullptor-normal-estimator/` files `normal-guided-mesh-train-robust30.json` and `normal-guided-mesh-train-robust60.json`.

## Generic DINOv2 prior and train-selected mesh blend

The earlier Pixel3DMM-DINO normal experiment is not treated as independent
validation: Pixel3DMM's official training data include Ava256, so overlap with
RealDenseFace-Ava256 is possible. I repeated the normal-prediction task with
the public generic DINOv2 ViT-B/14 LVD-142M encoder, without Pixel3DMM's
face-data fine-tuning. DINOv2 is pretrained on 142 million curated images;
exact image or identity overlap with RealDenseFace is unknown. This is a
cleaner comparison, but it does not prove zero pretraining exposure. See the
[official DINOv2 repository](https://github.com/facebookresearch/dinov2) and
[timm model card](https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m).

The decoder, loss, optimizer, fixed 195/48/13 subject split, and early-stop
protocol were held constant. On the untouched 13-subject validation set, the
generic-DINOv2 decoder reached **13.55°** macro mean normal angular error,
versus **15.97°** for the scratch U-Net. The paired difference was −2.42°
(subject-bootstrap 95% CI [−2.80°, −2.04°]); all 13 subjects improved. This
supports a stronger normal prior in this studio cohort, not yet a general
phone-domain claim.

I then used the same camera-conditioned mesh optimizer and scratch-selected
weights, with triangle-area projection. A five-fold train-only calibration
combined the generic-DINOv2 mesh ratio with UVFaceFusion and applied a smooth,
eye-locked alar warp. A further blend weight was selected from 42 training
identities by equal relative weight on whole-surface distance, face-region
distance, and actual mesh-derived nasal-width/inner-eye ratio MAPE, requiring
zero triangle-quality failures. The selected weight was 0.85 for the
ratio-corrected generic-DINOv2 mesh and 0.15 for the raw FaceStudio mesh.

| Frozen validation metric (11 subjects) | FaceStudio | Selected blend | Paired change and 95% CI |
| --- | ---: | ---: | ---: |
| Face-region symmetric surface mean | 16.91 mm | **15.16 mm** | −1.75 mm [−1.96, −1.55], 11/11 improved |
| Whole-scan symmetric surface mean | 42.68 mm | 45.24 mm | +2.57 mm [+2.12, +3.04], 0/11 improved |
| Mesh-derived nasal-width / inner-eye ratio MAPE | 15.09% | **6.96%** | −8.12 pp [−14.01, −2.84], 9/11 improved |
| UVFaceFusion ratio MAPE | 7.82% | 6.96% | −0.86 pp [−3.88, +2.02], unresolved |

The exported PLYs were re-read and checked independently: 11 meshes, 5,148
vertices and 9,878 triangles; no degenerate triangles, orientation flips, or
area-ratio outliers. Recomputed mesh-ratio MAPE exactly matched the report.

## Generic-DINO normals at 128px and dense-region mesh refinement

I compared the released Pixel3DMM normals with the existing generic-DINO
scan-normal decoder at a common 128x128 resolution on the same 11 reused
RealDenseFace development identities and 55 scan-valid views. Using the same
four-eye-anchor frame and valid-pixel mask, Pixel3DMM scored 39.27 degrees
(95% subject-bootstrap CI 34.65 to 44.56); generic DINO scored 11.75 degrees
(10.28 to 13.82). The paired difference was +27.52 degrees (22.72 to 33.04),
and Pixel3DMM was worse on all 11 subjects. Training signals differ: the
generic decoder receives scan-normal supervision from the training split,
whereas Pixel3DMM receives a fitted frame map only. This is a development
normal diagnostic, not a leaderboard or mesh result.

I then froze the generic-DINO decoder and existing optimizer weights
(silhouette 0.15, displacement 0.03, edge smoothness 0.025, view-facing alpha
2) and refined the raw Face Studio mesh on the same 11 scans. The optimizer
uses only predicted normals, RGB-derived masks, and the existing camera
metadata; scan surfaces are used for scoring. Whole-scan surface change was
+0.010 mm (95% paired bootstrap CI -0.248 to +0.263; 5/11 improved), so it is
statistically tied. Face-region error improved by 1.966 mm (CI -2.214 to
-1.720; all 11 improved), reaching 14.946 mm versus 16.912 mm for Face Studio
and 15.732 mm for UVFaceFusion. However, width/IOD ratio MAPE rose from 15.087%
to 22.151% (+7.065 points). Alar-width MAE rose from 2.336 to 5.078 mm,
nose-length MAE from 4.049 to 6.913 mm, and nasal-height MAE from 3.323 to
6.303 mm; tip-projection MAE improved from 13.240 to 7.705 mm. This is a
specific face-region and tip-projection trade-off, not a general or nasal
measurement gain. The 11-person development cohort was reused and this result
does not establish phone-domain transfer.

The first mesh-quality audit exposed that the final projection bounded signed
projected area but did not separately bound unsigned triangle area. I fixed
the guard to require signed orientation above 0.1 and unsigned area ratio in
[0.1, 10]. The guarded rerun retained essentially the same accuracy trade-off
and passed all 9,878 triangle checks: zero degenerates, flips, or area-ratio
outliers. Self-intersections remain unchecked. Reproduce the run with
`research/experiment_realdenseface_normal_guided_mesh_refinement.py
--split validation --normal-predictor generic-dinov2 --silhouette-weight 0.15
--displacement-weight 0.03 --smoothness-weight 0.025 --view-weight-alpha 2
--orientation-final-projection`; the exact report and mesh audit are in
`research-data/skullptor-normal-estimator/normal-guided-mesh-validation-generic-dinov2-area-guard.json`
and `research-data/skullptor-normal-estimator/normal-guided-mesh-quality-validation-generic-dinov2-area-guard.json`.

## Smooth nasal-update suppression

The unrestricted normal optimizer moved the alar, inner-canthal, nasion,
subnasale and tip landmarks enough to worsen measured dimensions. I added a
scan-independent post-optimization spatial gate: the learned mesh update is
smoothly reduced to zero at those seven landmarks and reaches full strength
outside a 0.75-IOD radius. This does not use scan geometry to form the update.

On the same reused 11-person RealDenseFace development set, the gate kept the
starting alar-width/IOD ratio (15.087% MAPE) and all four initial nasal
measurements exactly, while face-region surface error still improved by
1.905 mm (95% paired CI -2.137 to -1.676; all 11 improved). Whole-scan change
was +0.063 mm (CI -0.181 to +0.304; 5/11 improved), so it was tied. Compared
with unrestricted refinement, the gate removes its ratio and nasal
measurement regressions while sacrificing little of its face-region gain.
All 9,878 triangles passed the stricter orientation and area checks.

### Ratio-preservation regularizer with generic-DINO normals

As a second control, I increased the displacement penalty to 0.12 and applied
a weight-10 squared log-ratio preservation term, without the spatial gate.
On the reused RealDenseFace development set, whole-scan error improved by
0.286 mm (95% paired CI -0.419 to -0.153; 10/11 improved) and face-region
error improved by 1.652 mm (CI -1.786 to -1.514). Ratio MAPE was 15.088%,
effectively the unchanged 15.087% input. However, alar-width, nose-length and
nasal-height MAE rose to 2.689, 5.147 and 4.041 mm from 2.336, 4.049 and
3.323 mm; tip-projection MAE improved from 13.240 to 7.960 mm.

The frozen variant was transferred with training-scale face crops to the
already-used four-person 3dMDLab pilot. Nose surface error increased by
1.304 %IWD (95% subject-bootstrap CI +0.628 to +1.760; all four worse),
face-region change was +0.012 %IWD (CI -1.708 to +1.925; two improved), and
ratio MAPE rose by 2.406 percentage points (CI +0.092 to +6.011; three of
four worse). Both mesh audits passed: all 9,878 RealDenseFace and 3,592
3dMDLab triangles had zero degenerates, flips, or area-ratio outliers. This
regularizer can balance the reused in-domain objectives but does not transfer
to the small external cohort. Full JSONs are
`research-data/skullptor-normal-estimator/normal-guided-mesh-validation-generic-dinov2-ratio10-disp012.json`,
`research-data/skullptor-normal-estimator/3dmdlab-generic-dinov2-ratio10-disp012-area-guard-score.json`,
and their matching `*-mesh-quality.json` files.

The frozen gate was then applied to the existing two-view 3dMDLab pilot using
the same RealDenseFace-trained decoder, median training face crop scale, and
scan-independent self-calibrated cameras. It preserved the input ratio exactly
(6.824% MAPE) by construction, but nose surface error increased by 1.550
%IWD (95% subject-bootstrap CI +0.656 to +2.240; all four people worse).
Face-region error increased by 1.047 %IWD (CI -0.953 to +3.915; three of four
worse). All four meshes had zero degenerates, orientation flips, or triangle
area ratios outside [0.1, 10]. Thus this is an in-domain measurement
preservation result, not an external surface improvement; the 3dMDLab pilot
has only four people and has already been reused in method development.

Reproduce the RealDenseFace run with
`research/experiment_realdenseface_normal_guided_mesh_refinement.py --split
validation --normal-predictor generic-dinov2 --silhouette-weight 0.15
--displacement-weight 0.03 --smoothness-weight 0.025 --view-weight-alpha 2
--nasal-suppression-sigma-iod 0.75 --orientation-final-projection`; transfer
with `research/experiment_3dmdlab_generic_dinov2_normal_transfer.py
--train-face-scale --displacement-weight 0.03
--nasal-suppression-sigma-iod 0.75`. The result and score files are
`research-data/skullptor-normal-estimator/normal-guided-mesh-validation-generic-dinov2-nasal-gate075.json`,
`research-data/skullptor-normal-estimator/3dmdlab-generic-dinov2-nasal-gate075-area-guard-transfer.json`,
`research-data/skullptor-normal-estimator/3dmdlab-generic-dinov2-nasal-gate075-area-guard-score.json`,
and `research-data/skullptor-normal-estimator/3dmdlab-generic-dinov2-nasal-gate075-area-guard-transfer-mesh-quality.json`.
Audit any saved transfer with
`research/audit_normal_guided_transfer_mesh_quality.py --transfer <transfer-json>`.
This is an in-domain face-region improvement over FaceStudio with no clear
whole-scan change under the corrected matched-topology audit below. The ratio
difference from UVFaceFusion is not resolved, and the 11 scans share the
RealDenseFace capture domain. It is not a state-of-the-art or phone-photo
result.

The initial whole-scan comparison paired candidate scores sampled with seed
`subject + 1` against a stored FaceStudio baseline sampled with seed
`subject + 11`. Re-scoring FaceStudio with the candidate seed yields 42.68 mm,
so the matched candidate delta is +2.57 mm (subject bootstrap 95% CI [+2.12,
+3.04], 0/11 improved). The earlier +0.99 mm comparison mixed sampling seeds
and is superseded. The face-region mean is stable under this re-score (16.92
mm baseline); the ratio metric is unchanged. This makes the selected blend a
face-region/ratio tradeoff, not a whole-scan geometry improvement.

Reproduce the generic normal predictor and paired evaluation with
`research/train_realdenseface_generic_dinov2_camera_normal_predictor.py` and
`research/compare_realdenseface_normal_predictors.py`. Reproduce the train and
validation mesh runs with
`research/experiment_realdenseface_normal_guided_mesh_refinement.py --normal-predictor generic-dinov2`
plus the frozen mesh parameters in the run reports. Reproduce calibration,
blend selection, and exported-mesh verification with
`research/experiment_realdenseface_generic_dinov2_ratio_recalibration.py`,
`research/experiment_realdenseface_generic_dinov2_mesh_blend.py`, and
`research/audit_realdenseface_generic_dinov2_blend_meshes.py`. Model features,
reports, and PLY outputs are under ignored
`research-data/skullptor-normal-estimator/`; no production inference path was
changed.

## Generic DINOv2 transfer to 3dMDLab

I froze the RealDenseFace-trained generic-DINOv2 normal decoder and its
training-selected mesh and ratio calibration, then evaluated it on the public
iBUG 3dMDLab real images and registered expression scans. Texas 3DFRD was not
used. The 3dMDLab cohort has eight image/scan pairs from four people, so the
independent statistical unit is the person, not each scan.

The public 3dMDLab package does not include camera intrinsics or extrinsics.
The pilot therefore used one shared camera calibration fit from the eight
FaceStudio 468-point meshes and their RGB-image landmarks, without loading any
scan geometry. Its in-sample reprojection RMS was 14.86 px. FaRL masks were
derived from RGB; RetinaFace missed three of eight images, and those views used
five alignment points projected from the FaceStudio mesh for FaRL's mask
alignment. This makes the experiment a useful transfer stress test, but not a
calibrated-camera deployment protocol.

The direct normal-refined mesh regressed the nose-centered surface metric by
**+1.55 percentage points of inner-eye width** (subject-bootstrap 95% CI
[+1.20, +1.91], worse on all four people). Central-face error changed by
**+0.73 points** (CI [−0.81, +2.80], two people improved). Applying the frozen
RealDenseFace ratio calibration and 0.85 mesh blend reduced the ratio MAPE from
6.82% to **6.17%** (−0.65 percentage points, subject-bootstrap CI [−4.09,
+3.47], three of four people improved), while the nose-centered surface
regressed by **+1.14 points** (CI [+0.85, +1.43], all four people worse).
Central-face error was effectively tied (−0.03 points, CI [−1.63, +1.70]).
All eight scan-specific candidate meshes passed the finite-vertex,
degenerate-triangle, orientation-flip, and area-ratio checks.

This is negative transfer evidence for surface accuracy: better ratio
calibration did not recover the local geometry regression. The small cohort,
self-calibrated cameras, and three fallback-aligned masks limit the strength of
the conclusion. The direct and calibrated reports are
`research-data/skullptor-normal-estimator/3dmdlab-generic-dinov2-normal-transfer.json`
and `research-data/skullptor-normal-estimator/3dmdlab-generic-dinov2-calibrated-transfer-score.json`.
Reproduce inference with
`research/experiment_3dmdlab_generic_dinov2_normal_transfer.py` and frozen
calibration scoring with
`research/score_3dmdlab_generic_dinov2_calibrated_transfer.py`. No external
scan labels were used to select parameters, and no production inference path
was changed.

### Framing-normalization follow-up

I tested one input-domain hypothesis without using scan values: the 3dMDLab
faces were larger in the training script's center-square crop. The median
1st-to-99th-percentile face box was 0.463 × 0.533 of the square crop across
1,204 valid RealDenseFace training views, versus 0.584 × 0.707 across the
eight 3dMDLab views. The runner now has an optional per-image landmark crop
that pads the RGB frame, matches the training median face-box scale, and
transforms camera intrinsics to the new crop.

That test did not rescue transfer. With the scale-normalized crop, direct
normal refinement increased nose-centered surface error by **+1.60 %IWD**
(subject-bootstrap 95% CI [+0.77, +2.30], all four people worse) and central
face error by **+0.98 %IWD** (CI [−1.09, +3.81]). Adding the frozen ratio
calibration and mesh blend increased nose-centered error by **+1.23 %IWD**
(CI [+0.58, +1.76], all four people worse); ratio MAPE was 6.88% versus
FaceStudio's 6.82% (difference +0.06 points, CI [−3.57, +4.46]). All eight
scan-specific meshes passed the triangle-quality checks. Crop-scale mismatch
alone therefore does not explain the external surface regression. The
face-scale transfer and score are saved as
`research-data/skullptor-normal-estimator/3dmdlab-generic-dinov2-normal-transfer-face-scale.json`
and `research-data/skullptor-normal-estimator/3dmdlab-generic-dinov2-calibrated-transfer-score-face-scale.json`.
Reproduce with
`research/experiment_3dmdlab_generic_dinov2_normal_transfer.py --train-face-scale`
and pass the resulting transfer JSON to
`research/score_3dmdlab_generic_dinov2_calibrated_transfer.py --transfer ...`.

### Camera-support abstention gate

The two 3dMDLab expressions have almost no view-baseline diversity: maximum
pairwise camera-axis span is 0.47°–4.44°. RealDenseFace training spans range
61.92°–123.27° (10th percentile 75.35°; median 88.46°). I tested a hard
support gate with the cutoff fixed to that 10th training percentile: if a
capture's maximum view span is below 75.35°, return the original FaceStudio
mesh; otherwise apply the frozen ratio-calibrated normal blend. The gate uses
camera rotations only and was not fit to 3dMDLab scan scores.

On the 11 complete RealDenseFace validation meshes, 9 passed. The gated method
preserved a face-region improvement of **1.44 mm** (paired mean delta −1.44 mm,
subject-bootstrap 95% CI [−1.84, −0.96], 9 improved, 2 abstained). Ratio MAPE
improved by **6.16 percentage points** (CI [−11.41, −1.89]; 8 improved, 1
worsened, 2 abstained). The broader surface metric still worsened by **1.16
mm** (CI [+0.37, +2.08]; 1 improved, 8 worsened, 2 abstained), so this is not
an overall mesh win.

All four 3dMDLab subjects failed the support gate and therefore retained the
FaceStudio baseline. This avoids the previously observed surface regression
when the learned refiner is applied with two nearly identical camera views,
but it does not improve accuracy over FaceStudio on that cohort. The result
supports a narrow abstention rule for inputs far outside the model's pose-span
training range. It does not validate interpolation to ordinary phone captures
with sparse or clustered views. Report and reproduction command:
`research-data/skullptor-normal-estimator/generic-dinov2-view-span-gate.json`,
`research/evaluate_realdenseface_view_span_gate.py`.

### Rejected visibility-conditioned residual gate

I tested a per-vertex ridge model that predicts how much of the frozen
normal-guided displacement to apply from canonical vertex position, the
displacement vector, and per-vertex camera visibility, facing, and view-span
support. Scan-derived residual projections supplied training labels. Ridge
strength and graph smoothing were selected with five-fold subject-held-out
training scans; validation and 3dMDLab were excluded from selection.

This model did not improve the held-out RealDenseFace objective. Its selected
training-fold candidate had a balanced relative score of 1.135 versus 1.0 for
the frozen blend baseline. Validation whole-surface error rose from 42.68 to
44.18 mm and ratio MAPE from 15.09% to 19.55%; face-region surface error fell
from 16.92 to 15.91 mm. Mesh quality checks found no degenerate faces,
orientation flips, or extreme area changes. Predicted blend weights nearly
collapsed to a constant (validation subject means 0.548–0.579), indicating
these features did not provide a useful per-vertex or pose-conditioned gate.

An anchor-fit check on one scan gave 1.00 mm RMS across the four fitting
landmarks, which does not indicate a gross frame mismatch. The experiment is
therefore rejected as an accuracy improvement. It does not change the
camera-support abstention result above and is not part of the production
reconstruction pipeline. Reproduce with
`research/experiment_realdenseface_pose_support_normal_residual.py`; raw
results are in
`research-data/skullptor-normal-estimator/generic-dinov2-pose-support-normal-residual.json`.

### Spatial normal-blend map

To address the failed feature-conditioned gate, I estimated one shared
per-vertex blend map from training-scan residual labels, with shrinkage toward
a global prior and mesh smoothing selected by five-fold subject-held-out
scoring. The selected map used prior shrinkage 100 and no smoothing. On held
out validation, it scored 44.43 mm whole-surface, 15.67 mm face-region and
7.97% ratio MAPE. The frozen 0.85 global blend scored 45.24 mm, 15.16 mm and
6.96%, respectively. Relative to the spatial map, the global blend has better
face-region error by 0.51 mm and ratio MAPE by 1.01 points; the spatial map has
0.81 mm lower whole-surface error. Relative to FaceStudio under the same
sampling path, the spatial map still raises whole-surface error by 1.76 mm
(95% CI [+1.46, +2.06]) while improving face-region error by 1.25 mm and ratio
MAPE by 7.12 points. It is a tradeoff, not an overall improvement over the
selected global blend. All validation meshes passed the quality checks.

Reproduce with `research/experiment_realdenseface_spatial_normal_blend.py`;
results and exported validation meshes are under
`research-data/skullptor-normal-estimator/generic-dinov2-spatial-normal-blend*`.

### Fold-selected face-region strength ablation

I also tested separate blend weights inside and outside the scan-supported
face region. The 468-point template's support mask was mapped from the dense
scan region using training targets only, and recomputed from the fit identities
inside each fold. It covered 401 of 468 vertices. Across 20 two-region weight
pairs, five-fold selection chose 0.85 for both regions, matching the existing
global blend. The selected validation mesh and metrics are therefore identical
to the global blend. This gives no evidence that a coarse face/rest split can
reduce the whole-surface regression while keeping the face and ratio gains.
Reproduce with `research/experiment_realdenseface_region_conditioned_normal_blend.py`;
the sweep is in
`research-data/skullptor-normal-estimator/generic-dinov2-region-conditioned-blend.json`.

### Cross-view patch-attention normal predictor

I trained a five-view patch-attention decoder over cached generic DINOv2
ViT-B/14 features on the same RealDenseFace-Ava256 split as the independent-view
decoder (195 fit, 48 early-stop, 13 held-out validation identities). Features
at matching normalized crop-grid positions attend across all five views; camera
rotations and masks are auxiliary inputs. Training stopped at the 60-epoch cap,
with best early-stop score 13.50° at epoch 59.

Paired evaluation gave 13.7155° held-out normal error versus 13.5501° for
independent-view decoding (candidate-minus-baseline +0.1654°, subject-bootstrap
95% CI [−0.1469°, +0.4616°]; 5/13 improved). On the 48 early-stop identities,
the difference was +0.0682° (CI [−0.1532°, +0.2717°]; 25/48 improved). This
implementation did not improve normal prediction. It is a local ablation, not
an exact Skullptor reproduction: matching crop-grid locations do not provide
explicit 3D correspondence.

The existing mesh-refinement runner accepts this predictor. The configured
`research-data/dense-cuda-build-venv` already contains working CUDA PyTorch and
`nvdiffrast`, so no environment changes were needed. With the established
mesh-refinement settings, the held-out 11-subject run reduced face-region
surface error by 2.06 mm (subject-bootstrap 95% CI [−2.34, −1.76] mm), while
whole-scan error changed by −0.081 mm (CI [−0.366, +0.191] mm; 5/11 improved).
Ratio MAPE worsened by 5.81 percentage points, from 15.09% to 20.89%. This is
a localized surface improvement with no demonstrated whole-scan gain and a
substantial ratio regression; it does not establish improved overall
reconstruction accuracy. The held-out set has already informed research
choices, so treat these results as exploratory rather than confirmatory.
Reproduce training and paired evaluation with
`research/train_realdenseface_crossview_dinov2_normal_predictor.py` and
`research/evaluate_realdenseface_crossview_dinov2_normal_predictor.py`.
Per-subject results are in
`research-data/skullptor-normal-estimator/crossview-generic-dinov2-normal-paired-evaluation.json`;
the mesh result is in
`research-data/skullptor-normal-estimator/crossview-generic-dinov2-mesh-validation.json`.
I then swept displacement regularization on the same 11 identities, which
makes these settings exploratory and removes their status as an untouched
validation comparison:

| Displacement weight | Whole-scan delta (mm) | Face-region delta (mm) | Ratio MAPE | Subjects with lower whole-scan error |
| ---: | ---: | ---: | ---: | ---: |
| 0.03 | −0.081 (95% CI [−0.366, +0.191]) | −2.057 | 20.89% | 5/11 |
| 0.06 | −0.232 (95% CI [−0.455, −0.015]) | −1.947 | 20.13% | 8/11 |
| 0.12 | −0.302 (95% CI [−0.443, −0.159]) | −1.702 | 19.33% | 9/11 |
| 0.24 | −0.299 (95% CI [−0.387, −0.207]) | −1.358 | 18.51% | 11/11 |

All deltas compare with FaceStudio's four-anchor-aligned mesh on the same
subjects. Higher displacement regularization reduced both the face-surface
gain and the ratio penalty, while the whole-scan metric improved in this
exploratory sample. Even at 0.24, ratio MAPE is 3.43 percentage points worse
than the 15.09% FaceStudio baseline. This is a promising regularization trend
for whole-scan distance, not a balanced accuracy improvement or an
independent validation result. Reports for weights 0.06, 0.12 and 0.24 are
`crossview-generic-dinov2-mesh-validation-disp006.json`,
`crossview-generic-dinov2-mesh-validation-disp012.json` and
`crossview-generic-dinov2-mesh-validation-disp024.json` in the same ignored
research-data directory. The checkpoint and training report are there too.
Each run uses `research/experiment_realdenseface_normal_guided_mesh_refinement.py`
with `--normal-predictor crossview-generic-dinov2 --split validation
--silhouette-weight 0.15 --smoothness-weight 0.025 --view-weight-alpha 2
--orientation-final-projection`; set `--displacement-weight` to the listed
value.

### Label-free anatomical ratio preservation

To address the remaining ratio regression without adding scan labels to the
optimizer, I added an optional penalty on the squared change in log
alar-width/inner-canthal-distance ratio from the initial FaceStudio mesh. It
uses the same 468-topology vertex pairs as the evaluation (`129,358` for alar
width and `133,362` for inner canthal distance), so it preserves the input
mesh's ratio rather than learning a scan-specific correction. At displacement
weight 0.12, the ratio penalty weights 10 and 100 both held ratio MAPE at
15.10% (initial 15.09%) while retaining whole-scan gains of 0.302 and 0.305 mm,
respectively, and face-region gains of 1.71 mm. Whole-scan paired bootstrap
95% CIs were [−0.446, −0.157] mm and [−0.447, −0.162] mm; 9/11 subjects improved
for both. These results suggest the surface gain does not require changing the
input nose-width ratio. Weight 100 was marginally better on aggregate surface
error, though differences from weight 10 are tiny and not evidence of a
reliable advantage. Both runs reuse the same 11 identities that have already
guided tuning, so they are exploratory. This constraint preserves the
FaceStudio ratio and cannot correct its underlying 15.09% MAPE.

The implementation adds `--ratio-preservation-weight` (default 0, preserving
existing behavior). Reproduce with displacement weight 0.12 and ratio weights
10 or 100. Result files are
`research-data/skullptor-normal-estimator/crossview-generic-dinov2-mesh-validation-disp012-ratio10.json`
and `...-ratio100.json` with matching mesh folders.

### Independent two-view 3dMDLab transfer

I added displacement and ratio-preservation options to
`research/experiment_3dmdlab_generic_dinov2_normal_transfer.py` and applied the
frozen RealDenseFace-trained generic-DINO normal decoder to the existing iBUG
3dMDLab real-photo cohort. Its eight scans are two expressions from each of
four people. Camera poses remain the existing scan-independent FaceStudio
self-calibration; scan geometry is used only for fixed seven-anchor alignment
and final scoring. The ratio term references only the initial FaceStudio mesh.

At ratio weight 100 and displacement weights 0.12 and 0.24, nose-region
symmetric surface error worsened by **1.20** and **1.22 percentage points of
inner-canthal width**, respectively. Subject-bootstrap 95% intervals were
[+0.64, +1.56] and [+0.61, +1.64] (four people; both settings worse for all
four). Face-region changes were inconclusive: −0.06 (CI [−1.44, +1.47]) and
−0.29 (CI [−1.77, +1.25]) percentage points. The ratio term preserved the
input estimate, but mean scan-defined ratio MAPE rose from 6.82% for FaceStudio
to 6.98% and 7.04%. This is a negative external-transfer result: the ratio
preservation term does not make the normal refinement generalize from five
RealDenseFace views to this two-view capture. The cohort is too small to
characterize broader transfer, but it is sufficient to reject a claim that
this pilot already transfers successfully to these four people. Results are
in `3dmdlab-normal-transfer-ratio100.json` and
`3dmdlab-normal-transfer-disp024-ratio100.json` under the ignored
`research-data/skullptor-normal-estimator/` directory.
Reproduce the paired summaries with
`research/score_3dmdlab_normal_guided_transfer.py --transfer <transfer-json>`.
It averages expression scans within each person before bootstrapping, and its
reports `3dmdlab-normal-transfer-ratio100-score.json` and
`3dmdlab-normal-transfer-disp024-ratio100-score.json` are the authoritative
summaries above.

## Camera-projected per-vertex feature corrector (24 Dec 2026)

Following the negative normalized-grid cross-view attention result, I tested explicit feature sampling at the projected locations of each input Face Studio vertex. `research/build_realdenseface_projected_mesh_correspondences.py` solves PnP from the input mesh, MediaPipe 2D landmarks and calibrated intrinsics, then stores projected coordinates, mask visibility and camera centers. The audit covered 243 subjects (232 training, 11 validation), 1,215 views: 1,204 PnP views succeeded and 11 failed because no face landmarks were detected. Every subject retained at least three usable views. Successful-view reprojection RMS averaged 2.887 px (median 2.839, p90 3.723); mask support was 95.07%.

`research/train_realdenseface_projected_vertex_feature_corrector.py` samples frozen DINOv2 features at these projected coordinates, fuses visible views per vertex, and predicts a 3D mesh residual. It trained on 186 identities, early-stopped on 46 subject-disjoint training identities and evaluated on the 11 held-out scans. The held-out results versus Face Studio were: corresponding vertex error 8.128 -> 3.956 mm; nose length MAE (168-to-4) 4.049 -> 1.077 mm; nasal height MAE (168-to-2) 3.323 -> 2.398 mm; tip projection MAE 13.240 -> 4.378 mm; alar width/IOD ratio MAPE 15.087% -> 9.724%; and face-region mean surface distance 16.919 -> 13.649 mm. Paired bootstrap 95% intervals excluded zero in the improving direction for each listed metric.

The whole-scan surface score regressed from 42.676 to 43.943 mm (paired CI [+0.630,+1.925] mm), and alar-width MAE regressed from 2.336 to 2.862 mm (CI [-1.097,+2.021] mm). Mesh checks found 12 orientation flips and one triangle with area below 10% of baseline across 11 meshes. Therefore this candidate is not a joint geometry win and is not ready for production. The large nose-focused gains support continuing this direction only with a topology/triangle validity penalty and whole-surface preservation term. The 11 validation identities have now informed prior tuning as well, so they are not a pristine independent paper test. Calibrated controlled-capture intrinsics also leave ordinary phone-camera transfer untested.

#### Projected-corrector preservation ablations

I tested two direct changes against the existing projected-vertex feature
corrector, both on the already reused 11-subject validation set. First,
training with displacement, edge-smoothness and signed triangle-area hinge
penalties (weights 0.0005, 0.005 and 0.1) reduced orientation flips from 12
to 6, but raised whole-scan error slightly further (44.057 mm; delta
+1.381 mm, CI [+0.702, +2.110]) and narrowed the face-region gain from 3.270
to 3.115 mm. Ratio MAPE remained 9.700%. The added loss combination is
rejected as a balanced-accuracy improvement.

Second, a hard visibility gate that forces zero correction on vertices with
no projected image support barely changed the candidate: whole-scan delta
+1.280 mm, face-region delta −3.294 mm, ratio MAPE 9.799%, and 11 orientation
flips. Only 33 of 5,148 subject-vertex instances had zero-view support, so
this gate did not address the main regression.

I then applied a Gaussian spatial attenuation to the learned residual around
the four nasal/inner-canthal anchors. This is a validation-set localization
sweep and is exploratory. At 1.0 inner-canthal-distance sigma, whole-scan
error was −0.085 mm versus FaceStudio (95% CI [−0.202, +0.027]; 7/11
improved), face-region error was −0.472 mm (11/11 improved), and ratio MAPE
was 10.566%. At 1.5 sigma, whole-scan error was −0.081 mm (CI [−0.309,
+0.142]; 5/11 improved), face-region error was −1.317 mm (11/11 improved),
ratio MAPE was 10.071%, and no orientation flips were found. The full residual
(effectively infinite sigma) retained the stronger face gain (−3.270 mm) but
regressed whole-scan error by +1.267 mm and had 12 flips. Localization
therefore trades away some nasal gain while bringing whole-scan error close
to the FaceStudio baseline and removing the measured flips at 1.0–1.5 sigma.
These settings were inspected on the validation set; they need selection on
training identities and independent confirmation before a generalization
claim. Reproduce the sweep with
`research/score_projected_vertex_localization_sweep.py`; report:
`research-data/skullptor-normal-estimator/projected-vertex-localization-sweep.json`.

I then selected the localization radius using only the 44 early-stop training
subjects (the predictor was fit on 186 disjoint training subjects). The
training selection report is
`research-data/skullptor-normal-estimator/projected-vertex-training-localization-selection.json`.
At 1.5 IOD, training whole-scan error fell by 0.335 mm (95% CI
[−0.450, −0.217]; 34/44 improved), face-region error fell by 1.534 mm
(44/44 improved), and ratio MAPE was 7.041%. On the previously inspected 11
validation subjects, applying this train-selected radius gave whole-scan
delta −0.081 mm (95% CI [−0.309, +0.142]; 5/11 improved), face-region delta
−1.317 mm (CI [−1.508, −1.135]; 11/11 improved), ratio MAPE 10.071%, and no
orientation flips or area-ratio violations. This agrees with the direction of
the localization sweep, but those validation identities were already used in
earlier ablations; it is a post-hoc consistency check, not an independent
confirmatory result. Reproduce the train-only selection with
`research/select_projected_vertex_localization_on_train.py`, then apply the
selected 1.5-IOD setting with
`research/score_projected_vertex_localization_sweep.py --sigmas-iod 1.5`.

The PLYs and full JSON are in the user-facing output bundle `projected-vertex-feature-corrector/`. Do not call this a competitor win: this experiment directly compares only with Face Studio in the reported table, and it does not settle overall competitor ranking.

#### Frozen two-view transfer to iBUG 3dMDLab

I next applied the frozen projected-vertex corrector (fit on RealDenseFace)
to the four iBUG 3dMDLab people, using two images per person and the 1.5-IOD
spatial attenuation selected on RealDenseFace training identities. The
per-vertex image features were sampled at mesh projections from the existing
RGB/FaceStudio-mesh camera self-calibration; no 3dMDLab scans were loaded by
inference. The separate scorer used the registered scans for fixed-anchor
alignment and evaluation only.

This did not transfer as an accuracy improvement. Face-region surface error
rose by **2.09% of inner-canthal width** (subject-bootstrap 95% CI [+0.46,
+3.42], 3/4 people worse). Nose-region surface error rose by 0.59% IOD (CI
[−0.59, +1.82], two improved and two worsened). Ratio MAPE fell from 6.82% to
5.79% at the point estimate, but its subject-bootstrap interval was very wide
(−7.81 to +7.08 percentage points), with one subject's ratio error rising by
10.60 points. Projected mask support was highly unbalanced across the two
views (one view supported 1–120 vertices while the other supported 107–453),
consistent with the known camera/capture mismatch. Keep this as a negative
transfer result, not a test-set accuracy claim. The inference and scoring
commands are `research/experiment_projected_vertex_corrector_3dmdlab.py` and
`research/score_3dmdlab_normal_guided_transfer.py`; artifacts are
`3dmdlab-projected-vertex-corrector-sigma1p5.json` and
`3dmdlab-projected-vertex-corrector-sigma1p5-score.json` in the ignored
research-data directory.

As an input-framing control, I reran this exact projected-vertex transfer with
the median RealDenseFace training face-box scale and corresponding crop-adjusted
camera intrinsics. Nose-region error still rose by 0.38 %IWD (95% CI [−0.57,
+1.33], two people improved/two worsened); face-region error rose by 2.08 %IWD
(CI [+0.41, +2.97], three of four worsened). Ratio MAPE was 6.05% versus
6.82% for FaceStudio, but its interval remained wide (−8.56 to +6.97 points)
and two subjects worsened. Matching the training crop distribution therefore
did not rescue this transfer. The inference and score are
`3dmdlab-projected-vertex-corrector-sigma1p5-traincrop.json` and
`3dmdlab-projected-vertex-corrector-sigma1p5-traincrop-score.json`.

## Topology-regularized projected-feature corrector (24 Dec 2026)

I added residual smoothness across mesh edges plus a signed triangle-area barrier to the explicit projected-feature model. The training/early-stop/held-out split and feature inputs are unchanged. This follow-up removes the triangle-quality failures observed in the prior candidate: 0 orientation flips, 0 degenerate triangles and 0 extreme area ratios across 11 validation meshes. It retains improvements over Face Studio in corresponding-vertex error (4.121 vs 8.128 mm), nose-length MAE (1.187 vs 4.049 mm), tip-projection MAE (4.693 vs 13.240 mm), ratio MAPE (9.549% vs 15.087%), and face-region surface mean (14.015 vs 16.919 mm).

The trade-off remains unresolved: whole-scan mean surface distance is 44.147 vs 42.676 mm (9/11 worse; paired CI [+0.777,+2.186] mm), nasal-height MAE is 3.794 vs 3.323 mm (8/11 worse; CI [+0.045,+0.962] mm), and alar-width MAE is 3.318 vs 2.336 mm (7/11 worse; CI [-0.665,+2.526] mm). Compared with the unregularized candidate, the regularized candidate removes flips but gives up some nasal-height and face-region accuracy. This is a Pareto trade-off, not a decisive winner.

Next, test region-aware displacement constraints that preserve whole-face geometry while allowing anatomically localized bridge/tip/alar corrections. Select the spatial support and regularization using training folds. Keep whole-surface and nasal-region metrics separate. These 11 scans are no longer an untouched final test set after repeated experiments; obtain a new external cohort for a paper-grade generalization claim. The runnable experiment is `research/train_realdenseface_topology_regularized_corrector.py`; output bundle: `topology-regularized-corrector/`.

A corresponding-vertex error map for validation subject 009, comparing Face Studio and both projected-feature candidates in front and side views on a common 0-20 mm scale, is in the user-facing handoff as projected-corrector-error-map-subject-009.png. It visualizes target-mesh correspondence errors and should not be interpreted as the dense-scan surface metric.


## Matched competitor comparison for projected-feature candidates (24 Dec 2026)

I computed paired same-subject comparisons with the existing UVFaceFusion and VGGTFace RealDenseFace outputs. Both candidates beat these baselines on the established face-region surface metric in point estimates and paired 95% subject-bootstrap intervals. The unregularized candidate has 13.649 mm mean face-region surface error versus 15.732 mm UVFaceFusion (10/11 better; CI [-2.897,-1.249] mm) and 17.073 mm VGGTFace (11/11; CI [-3.978,-2.842] mm). The topology-regularized model gives 14.015 mm, also lower than both. However, its whole-scan score remains worse than Face Studio.

Ratio comparison is mixed. Using the exact same scan-derived `referenceRatio`, unregularized MAPE is 9.724% versus UVFaceFusion 7.823% (worse point estimate, paired CI [-1.852,+5.938] pp crosses zero) and VGGTFace 12.932% (better point estimate, CI [-9.661,+3.319] pp crosses zero). The regularized model's ratio MAPE is 9.549%; its paired CIs versus both competitors also cross zero. Thus the experiment supports a face-region surface improvement over these two baselines on this cohort, but not a significant ratio win or an overall SOTA claim. The local benchmark must not be conflated with reproducing each method's published results or with a new external cohort.

Paired results are in `projected-vertex-feature-corrector-competitor-comparison.json` in the user-facing output bundle; reproduce with `python research/compare_projected_corrector_to_competitors.py`.

## Training-fold-selected spatial gate (24 Dec 2026)

A post-hoc Gaussian gate scales the topology-regularized predicted residual by distance from nose bridge/tip/alar landmarks. I swept five outside-region scales and three spatial sigmas using only the 46 training-fold early-stop identities, rejecting any setting with triangle flips. Selection chose 0.75 outside scale and 20 mm sigma.

On the 11 validation scans, the gate keeps triangle checks clean, lowers the full-scan regression relative to the un-gated projected-feature models, and retains a face-region surface gain, but does not make whole-scan error better than Face Studio (43.618 vs 42.676 mm; CI [+0.421,+1.476]). Face-region surface distance is 14.530 vs 16.919 mm. Nose length MAE remains much better (1.262 vs 4.049 mm), but nasal-height and alar-width MAEs still regress slightly. Ratio MAPE is 10.072 vs 15.087% for Face Studio and 7.823% for UVFaceFusion, so the ratio trade-off remains.

This supports the hypothesis that spatially limiting corrections can reduce whole-scan damage, but the tested gate is too broad/weak to remove the regression and has already been assessed on a repeatedly used validation cohort. Next work should estimate a spatial uncertainty/confidence field from cross-fitted training residuals or view visibility, rather than pick a fixed Gaussian around the nose. A fresh external cohort is required for the final claim. Reproduce with `python research/evaluate_projected_feature_spatial_gate.py` and compare all three candidates with `python research/compare_projected_corrector_to_competitors.py`.

The spatial-gate candidate's paired competitor comparison further shows a face-region surface advantage versus UVFaceFusion (14.530 vs 15.732 mm; CI [-1.919,-0.442]) and VGGTFace (14.530 vs 17.073 mm; CI [-3.158,-1.937]). Ratio MAPE remains higher than UVFaceFusion (10.072% vs 7.823%; paired CI crosses zero) and lower than VGGTFace (10.072% vs 12.932%; paired CI crosses zero). See the updated competitor comparison JSON. This remains metric-specific and does not alter the whole-scan regression.

## Frozen projected-feature transfer to 3dMDLab (24 Dec 2026)

I tested the RealDenseFace-trained projected-vertex corrector on the locally staged 3dMDLab real scan cohort (four subjects, eight scan references) with no external adaptation. Each identity used the same two photos for all methods. The model trained on five views was given two views; cameras were self-calibrated from the Face Studio mesh and 2D MediaPipe landmarks, never from scans. Each output was aligned by the shared seven non-nasal landmarks. Results are exploratory custom surface diagnostics in %IWD, not the official ITWMM metric.

Raw projected-feature transfer worsens geometry: nose surface 9.244 vs 8.146 %IWD and full-face surface 27.126 vs 21.010 for Face Studio. Its ratio MAPE is 6.804 vs 6.824%. A frozen spatial gate improves the ratio point estimate to 5.421% but still worsens nose surface (8.431 vs 8.146) and face surface (24.843 vs 21.010; all four worse, paired CI [+1.397,+6.038]). Therefore no tested transfer candidate is a joint mesh-and-ratio improvement on this cohort.

I investigated the low projected-vertex support caused by FaRL parser masks. A scan-independent convex hull from the detected 2D face landmarks raised support to around 450 vertices/view, while a front-facing-normal intersection retained roughly 400. This did not fix shape transfer: the landmark-hull spatial gate still has 24.81 %IWD face error. Parser masking is therefore not sufficient to explain the failure. Two-view versus five-view mismatch, self-calibrated pose error and capture-domain shift remain unresolved hypotheses. The four-subject sample is too small for generalization claims. Next model changes should be trained/selected with matched two-view input and camera perturbation augmentation, then retested on a new cohort; this already used 3dMDLab pilot should remain a diagnostic set, not a final test.

Reproduce with `research/transfer_projected_vertex_corrector_to_3dmdlab.py` and `research/compare_projected_corrector_3dmdlab.py`. User-facing artifacts are in `3dmdlab-external-transfer/`.

## Two-view projected-feature fine-tuning and 3dMDLab transfer (24 Dec 2026)

I fine-tuned the topology-regularized projected-feature model by presenting a random pair of the five RealDenseFace views per training subject each epoch. Fit and early-stop identities remain disjoint (186/46); early-stop scoring averages the ten possible pairs, and the 11 RealDenseFace validation scans were not used for selection. The selected checkpoint is epoch 20. Across all pair evaluations on RealDenseFace, mean corresponding vertex error is 4.209 mm vs 8.128 for Face Studio, nose-length MAE 1.498 vs 4.049 mm, tip-projection MAE 5.821 vs 13.240 mm and ratio MAPE 9.552 vs 15.087%. Alar width and nasal height errors regress. For fixed pair (0,4), face-region surface error improves to 13.993 vs 16.919 mm, but whole-scan distance worsens to 43.782 vs 42.676 mm (paired CI [+0.509,+1.717]). The 11 exported meshes have no triangle flips or collapses.

Frozen transfer of this two-view-trained checkpoint to the four-subject 3dMDLab pilot still fails the joint objective. Spatial-gated ratio MAPE is 5.817% vs 6.824% Face Studio (2/4 identities improved; CI [-10.249,+7.636] pp), but nose surface error is 8.259 vs 8.146 %IWD and full-face surface error is 24.596 vs 21.010 %IWD (4/4 worse, CI [+1.175,+5.725]). Against UVFaceFusion, the candidate's ratio point estimate is lower (5.817 vs 9.202%), but both nose and face surface errors are worse; face-surface difference is +6.579 %IWD (CI [+2.883,+10.017]). The local landmark-hull visibility variant increases support but does not restore geometry. This means the known view-count mismatch is not the only transfer failure. Camera self-calibration/crop shift and appearance/shape domain shift remain hypotheses, not isolated causes.

The 3dMDLab cohort has four independent people and has already informed pilot experiments. These numbers are diagnostic only, not an external generalization claim. Reproduce with `research/train_realdenseface_two_view_projected_corrector.py`, `research/transfer_projected_vertex_corrector_to_3dmdlab.py --checkpoint research-data/skullptor-normal-estimator/two-view-projected-vertex-corrector-best.pt`, and `research/compare_projected_corrector_3dmdlab.py`.

## Dense scan-surface supervised projected corrector (24 Dec 2026)

I added a differentiable sampled surface-distance objective to projected-feature training. For each training identity, the model sees projected DINO features and Face Studio geometry; a fixed four-anchor transform maps its predicted mesh to the registered scan frame, where symmetric sampled Chamfer distance supervises the full surface. The transform is held fixed during this loss, so this is an approximation to the final candidate-specific alignment. Edge residual smoothness and signed triangle-area barriers constrain mesh quality. Selection used the 46 early-stop identities; the 11 validation identities remain repeatedly used and are not an untouched test set.

The initial weak area barrier improved whole-scan distance by 15.11 mm but failed mesh quality (10 flipped faces and 72 extreme triangle-area ratios). Raising the validity weight reduced but did not eliminate these failures (2 flips). At weight 5, all 11 meshes had zero flips, collapses, or extreme area ratios. Whole-scan mean surface error was 32.180 vs 42.676 mm for Face Studio (paired delta −10.496 mm, 95% CI [−12.288,−8.591]); face-region error was 12.466 vs 16.919 mm (delta −4.453 mm, CI [−5.194,−3.714]). It also beat UVFaceFusion (15.732 mm) and VGGTFace (17.073 mm) on face-region error for all 11 same-subject comparisons. Ratio MAPE was 9.478%, better than VGGTFace's 12.932% in point estimate, but worse than UVFaceFusion's 7.823%; paired intervals crossed zero. Alar-width MAE (3.542 vs 2.336 mm) and nasal-height MAE (3.483 vs 3.323 mm) remain regressions. This is a substantial in-domain whole-surface gain with anatomical trade-offs, not a broad accuracy or SOTA claim.

Frozen two-view inference on the four-person 3dMDLab pilot failed: nose surface error rose from 8.146 to 11.745 %IWD (all four worse; paired 95% CI [+3.098,+4.099]); face surface error rose from 21.010 to 22.957 %IWD (all four worse; CI [+1.642,+2.252]); ratio MAPE rose from 6.824% to 8.223% (one improved, three worsened; wide CI [−10.494,+11.019] pp). No scan data was used during inference. The pilot has already informed model development and is diagnostic only. Do not transfer the RealDenseFace improvement claim to new capture domains.

Reproduce training with `research/train_surface_aware_projected_corrector.py`, matched local comparisons with `research/compare_surface_aware_corrector.py`, and frozen transfer with `research/experiment_projected_vertex_corrector_3dmdlab.py --checkpoint research-data/skullptor-normal-estimator/surface-aware-projected-corrector-area-guard5-best.pt --sigma-iod 1000 --train-face-scale` followed by `research/score_3dmdlab_normal_guided_transfer.py`. Reports and checkpoints are in the ignored `research-data/skullptor-normal-estimator/` directory.

### Random two-view surface-loss follow-up

To match the two-view external input count, I extended the same trainer to sample one of ten view pairs per training identity and epoch. Early stopping and RealDenseFace validation used fixed views 0 and 4. Starting from the five-view surface-aware checkpoint, the selected weight-5 run (epoch 9) reduced whole-scan error to 31.488 mm and face-region error to 12.041 mm on the reused 11-person validation cohort; however, it still had 4 triangle orientation flips. Increasing the triangle-validity weight to 20 retained the surface gain (31.291 mm whole scan; 11.766 mm face region) but still had 4 flips, so neither two-view mesh is considered topology-clean.

Frozen transfer of the weight-5 two-view checkpoint to 3dMDLab also failed to beat Face Studio: nose surface error was 10.213 vs 8.146 %IWD and face surface error 22.593 vs 21.010 %IWD, with all four subjects worse on both metrics. Ratio MAPE was 7.727 vs 6.824%, with one subject improved and three worsened. Matching the view count therefore did not resolve transfer, and stronger topology weight did not clear mesh validity. Do not use these models as a replacement. Reproduce two-view training with `research/train_surface_aware_projected_corrector.py --two-view`; the explicit checkpoint, report, and mesh directories used are `surface-aware-projected-corrector-two-view*` in the ignored research-data directory. The external run is `3dmdlab-surface-aware-two-view.json` with score `3dmdlab-surface-aware-two-view-score.json`.

### Scan-independent topology projection

I tested a deterministic postprocess that starts from the original Face Studio mesh, finds triangles whose signed orientation or area ratio falls outside [0.1, 10], and halves only the residuals of vertices in those triangles until all constraints pass. It uses no scans or identity labels; if 100 passes fail, it falls back to the input mesh. On the two-view candidate it removed all four orientation flips and all area-ratio violations across the 11 validation meshes, with no fallback. The repaired outputs retained the surface improvement: whole-scan error 31.517 vs 42.676 mm for Face Studio (paired delta −11.159 mm, 95% CI [−12.920,−9.235]); face-region error 12.001 vs 16.919 mm. It beat UVFaceFusion and VGGTFace face-region errors for all 11 identities. Ratio MAPE was 9.555%, worse than UVFaceFusion's 7.823% and lower than VGGTFace's 12.932%; paired intervals crossed zero.

Applying the same postprocess to the frozen 3dMDLab predictions changed the custom scan scores by less than the displayed precision: nose error remained 10.213 vs 8.146 %IWD for Face Studio; face error remained 22.593 vs 21.010 %IWD; ratio MAPE remained 7.727 vs 6.824%. Thus it repairs topology without solving domain shift. Reproduce with `research/project_corrector_mesh_topology.py --external-transfer research-data/skullptor-normal-estimator/3dmdlab-surface-aware-two-view.json`; score the transformed external JSON with `research/score_3dmdlab_normal_guided_transfer.py`. Reports and meshes are `surface-aware-projected-corrector-two-view-topology-projected.*` and `3dmdlab-surface-aware-two-view-topology-projected*` in the ignored research-data directory.

### Rendered point-map and normal loss ablation

Following MOCHI's point-map/normal loss design, I added a differentiable nvdiffrast term that compares the predicted Face Studio surface with registered scan position and normal maps rendered from the five calibrated RealDenseFace cameras at 128 x 128. The candidate is mapped with the same fixed four-anchor transform as the scan-surface objective. Training still receives two randomly selected image views; the render loss uses the calibrated scan views as supervision only. A one-identity preflight confirmed five target maps, overlapping baseline/predicted pixels, and finite nonzero gradients.

With point-map weight 0.1, the two-view model's repaired validation meshes had zero flips, collapses, and extreme area ratios. On the 11 reused validation identities, whole-scan error was 32.618 vs 42.676 mm for Face Studio (paired delta −10.058 mm, 95% CI [−11.728,−8.288]); face-region error was 11.026 vs 16.919 mm. Face-region error beat UVFaceFusion and VGGTFace on all 11 subjects. Ratio MAPE was 9.441%, versus 7.823% for UVFaceFusion and 12.932% for VGGTFace; paired intervals crossed zero.

This loss did not improve transfer. On the four-person 3dMDLab pilot, after the same topology projection, nose error was 10.307 vs 8.146 %IWD, face error 25.294 vs 21.010 %IWD, and ratio MAPE 9.235% vs 6.824% for Face Studio; all four had worse nose and face error. It also regressed external face error versus the prior two-view surface-loss candidate (22.593 %IWD). Therefore the tested 128-pixel point-map/normal loss is rejected as a cross-domain fix, despite its stronger in-domain face-region score. This is one fixed weight, not a fully tuned loss sweep. Reproduce with `research/train_surface_aware_projected_corrector.py --two-view --pointmap-loss-weight 0.1`; the run used `pointmap-surface-aware-two-view-best.pt`. Its transformed validation meshes and scores are `pointmap-surface-aware-two-view-projected.*` and `3dmdlab-pointmap-surface-aware-two-view-projected-score.json` in the ignored research-data directory.

### Fixed-pair pose-support gate

I applied an abstention gate to the topology-projected surface-aware candidate. The cutoff is the 10th percentile of RealDenseFace training subjects' outer-pair (views 0 and 4) camera-axis spans: 68.87°. Below the cutoff, the gate returns the original Face Studio mesh. This pair definition matches the fixed pair used for local validation and the two-view external input. Ten of 11 complete RealDenseFace validation identities passed. The gated whole-scan delta was −10.680 mm (paired 95% CI [−12.894,−7.963]); face-region delta was −4.420 mm (CI [−5.261,−3.360]); ratio MAPE delta was −4.137 percentage points (CI [−7.995,−0.074]). On 3dMDLab, all four camera-axis spans (0.47–4.44°) were below threshold, so the gate abstained and returned Face Studio for each identity. This avoids the observed transfer regression but yields no external gain. It is a support heuristic, not a general appearance/calibration detector or production deployment. Reproduce with `research/evaluate_projected_corrector_pose_gate.py`; output is `surface-aware-projected-corrector-two-view-pose-gate.json` in the ignored research-data directory.

## Frontier-method check (24 Dec 2026)

The latest directly relevant method I found is MOCHI (CVPR 2026), which predicts a FLAME-topology face mesh from calibrated multi-view images and adds optional test-time optimization. Its authors replace point-to-surface training loss with rendered point-map and normal losses and use a pseudo-linear inverse-kinematics shape constraint for topology. This is a stronger next design reference than simply increasing sampled Chamfer weight, which in our surface-aware branch produced topology failures and did not transfer. The official implementation expects CUDA 12.4/Python 3.10, the licensed FLAME 2023 asset, and registered FaMoS access; the current environment lacks that licensed asset, so I did not download or claim a MOCHI reproduction. The local CUDA environment does contain nvdiffrast, which makes an independent point-map/normal-loss ablation feasible without importing MOCHI code or weights. Sources: [MOCHI paper](https://arxiv.org/abs/2605.01450), [official implementation and requirements](https://github.com/filby89/mochi), [project page](https://filby89.github.io/mochi/).

## Camera/crop-perturbed two-view projected-feature model (24 Dec 2026)

To test camera-estimation sensitivity, I trained a two-view model with per-view affine sampling noise (translation sigma 4 px, scale sigma 2.5%, rotation sigma 1.5°), local feature-coordinate noise (0.75 px) and view-direction noise (0.015). Model selection used the same RealDenseFace training fold only. It retained clean triangle checks but regressed clean RealDenseFace measurements and geometry versus the unperturbed two-view model: corresponding-vertex mean error 4.615 vs 4.209 mm, nose length 1.866 vs 1.498 mm, tip projection 9.320 vs 5.821 mm, and face surface 14.228 vs 13.993 mm. Ratio MAPE slightly improved to 9.173 from 9.552%, while whole-scan distance remained worse than Face Studio (43.773 vs 42.676 mm).

The frozen 3dMDLab transfer also got worse than the unperturbed two-view model. Its spatial gate scores 6.492% ratio MAPE, 8.793 %IWD nose surface and 24.916 %IWD face surface, versus 5.817%, 8.259 and 24.596 for the non-augmented two-view model. Neither matches Face Studio geometry (8.146 and 21.010 %IWD). This noise augmentation at the tested magnitudes is rejected as a transfer fix. The external pilot remains four subjects and is not population-level evidence. The next decisive research need is a larger, untouched real-photo/scan cohort and directly audited camera reprojection/crop inputs; increasing augmentation without that evidence is not warranted.

## Camera-independent pooled image corrector (22 Dec 2026)

To isolate whether PnP projection sampling caused the transfer regressions, I trained `research/train_global_image_shape_corrector.py`. It pools each frozen DINOv2 feature map into a view token, fuses two views with attention and symmetric mean/max pooling, and predicts a topology-regularized residual conditioned on each baseline mesh vertex. It does not use camera poses or project vertices into the image to sample features. Training uses random view pairs on 186 RealDenseFace identities; early stopping uses 46 subject-disjoint training identities, with fixed views 0 and 4. The 11 validation identities remain repeatedly used.

On those 11 RealDenseFace identities, face-region surface error fell from 16.919 to 16.366 mm (all 11 improved; paired subject bootstrap 95% CI for candidate minus baseline [−0.631,−0.471]). Whole-scan error rose from 42.676 to 43.405 mm (all 11 worse; CI [+0.602,+0.845]). All 11 output meshes passed the same scan-independent triangle checks. This is a regional gain with a clear whole-surface trade-off, not a general improvement.

Frozen transfer to the four-person iBUG 3dMDLab pilot is the first tested learned correction here to improve both mean surface metrics over Face Studio: nose error fell from 8.146 to 8.013 %IWD and face error from 21.010 to 20.858 %IWD; three people improved and one worsened on both. The face-surface subject-bootstrap 95% CI [−0.365,+0.034] crosses zero, so the pilot is suggestive, not conclusive. Ratio MAPE fell from 6.824% to 5.269%, with three people improved and one worsened (wide CI [−3.456,+1.509] percentage points). The same scorer and alignment were used for all candidates. For context, earlier projected-feature and point-map/two-view candidates scored 23.094 and 25.294 %IWD face error respectively, and the topology-projected surface-aware candidate scored 22.593; they all regressed from the 21.010 Face Studio baseline. The pooled-image candidate avoids that particular regression but does not establish robust cross-domain accuracy on four subjects.

The 68-to-468 landmark correspondence audit was not usable: the tested community index mapping produced about 65 px mean reprojection error, worse than the existing 468-point self-calibration (about 12 px). Iteratively trimming high-residual points from the existing calibration only changed mean reprojection error from about 12.11 to 11.89 px. Neither camera experiment explains the transfer gap. The pooled-image result instead supports continuing with image-level multi-view fusion while collecting a larger independent capture cohort; it does not justify replacing production reconstruction yet.

Reproduce training with `research/train_global_image_shape_corrector.py`; reproduce inference with `research/experiment_projected_vertex_corrector_3dmdlab.py --model global-image --sigma-iod 1000 --train-face-scale --output research-data/skullptor-normal-estimator/3dmdlab-global-image-corrector.json`; then score with `research/score_3dmdlab_normal_guided_transfer.py --transfer research-data/skullptor-normal-estimator/3dmdlab-global-image-corrector.json`. Checkpoints and numeric reports are in the ignored `research-data/skullptor-normal-estimator/` directory.

## Frozen global-image surface-corrector residual shrinkage sweep (diagnostic)

To quantify the trade-off between the global face-region gain and the nose regression, I scaled the saved RealDenseFace-trained global-image surface-corrector residual by alpha values `{0, .125, .25, .375, .5, .625, .75, .875, 1}`. The already-used iBUG 3dMDLab pilot (four people, eight scans) was used only for this full diagnostic sweep and was not used to select alpha. Every candidate and baseline used the same seven non-nasal scan anchors, scan-defined nose/face surface metrics, and alar-width/IOD ratio measurement. UVFaceFusion and VGGTFace values came from the exact-input matched benchmark.

At alpha 0.125, nose-surface error is 8.182 %IWD versus 8.146 for Face Studio and 7.476 for UVFaceFusion. The candidate-minus-FaceStudio delta is +0.036 %IWD (95% subject bootstrap CI [-0.048,+0.120]); versus UVFaceFusion it is +0.706 (CI [+0.338,+1.303], all four worse). Face-surface error is 20.721 %IWD versus 21.010 for Face Studio and 18.018 for UVFaceFusion: -0.289 versus Face Studio (CI [-0.325,-0.232], all four better) and +2.704 versus UVFaceFusion (CI [+1.604,+3.849], all four worse). Ratio MAPE is 6.341%, versus 6.824% for Face Studio and 9.202% for UVFaceFusion; the candidate-minus-UVFaceFusion difference is -2.861 pp (CI [-5.396,-0.595]). As alpha increases, broad face error and ratio point estimates improve, while nose-surface error worsens. No alpha beats UVFaceFusion on nose and face surface together. This supports a region-aware training loss hypothesis but is not a joint win; the four-person development cohort cannot support a general claim.

Reproduce with `python research/audit_global_image_surface_residual_shrinkage_3dmdlab.py`. Full per-scan/per-subject results are in `research-data/skullptor-normal-estimator/global-image-surface-residual-shrinkage-sweep-3dmdlab.json` and copied into the user-facing output bundle. Next, train/select separate nasal and broad-face correction terms using only training folds, retaining dense nasal surface, measurement, normal, and displacement constraints, then freeze and evaluate on a new independent real-photo scan cohort.

## Nose-surface loss experiment and external transfer

A fixed 0.75-IOD nasal ROI Chamfer term was added to the global-image corrector's registered-scan training objective. On the reused 11-subject RealDenseFace validation set, whole-scan surface error changed 42.676 to 42.491 mm and face-region error 16.919 to 15.670 mm (11/11 face-region improvements; paired bootstrap CI [-1.302,-1.194]). Frozen transfer to the repeatedly used four-person/eight-scan 3dMDLab pilot yielded 8.032 %IWD nose error, 21.358 %IWD face error and 5.148% ratio MAPE. Against Face Studio, nose delta was -0.114 %IWD with interval crossing zero, face delta was +0.347 (candidate worse), and ratio delta was -1.676 pp with interval crossing zero. Against UVFaceFusion, nose and face surface regressions were +0.556 and +3.340 %IWD; ratio MAPE improved by 4.053 pp (CI [-7.287,-0.703]). This term improved source-domain scores but did not produce a joint external mesh/ratio win. The pilot is not a fresh test. Full evidence and PLY/measurement deliverables are in the output bundle `nose-surface-corrector-3dmdlab-result.md` and `nose-surface-corrector-3dmdlab/`.

## Frozen general/nasal spatial-gate transfer diagnostic (24 Dec 2026)

I evaluated the 1.0-IOD Gaussian gate selected using only the 46 RealDenseFace early-stop identities. It blends the independently trained general-surface and nasal-surface DINO residuals around baseline nose-tip vertex 4. For 3dMDLab, the saved frozen predictions were combined without loading scans; scans were used only for the same seven non-nasal anchor alignment and surface/ratio scoring used by the earlier pilot comparisons. The cohort is the already-used four-person, eight-expression-scan diagnostic pilot, so this is not an independent generalization test.

Relative to Face Studio, mean full-face surface error fell from 21.010 to 19.306 %IWD (−1.704; all four subjects improved; subject-bootstrap 95% CI [−2.115, −1.232]). Nasal surface error rose from 8.146 to 8.908 %IWD (+0.762; three of four subjects worsened; CI [+0.148, +1.376]). Alar-width/IOD ratio MAPE fell from 6.824% to 5.122% (−1.702 percentage points; three improved, one worsened), but its 95% CI [−4.844, +2.953] crosses zero. The gate slightly improved face surface error compared with the general corrector alone (19.386 %IWD), but it was worse than the nasal corrector alone for nasal surface error (8.908 vs 8.032 %IWD). Thus this fixed gate does not solve the complaint that the reconstructed nose is inaccurate and is not a joint mesh/measurement win. The result suggests that a broad, tip-centered Gaussian blend can transfer face-level improvements while diluting or distorting nasal geometry; a tighter or anatomically segmented gate would need to be selected on untouched validation subjects and evaluated on a new real-photo/scan cohort.

Reproduce with `python research/evaluate_global_nasal_gate_3dmdlab.py`. The complete per-subject/per-scan report is `research-data/skullptor-normal-estimator/3dmdlab-global-nasal-region-gate-score.json` (ignored research data). The script is `research/evaluate_global_nasal_gate_3dmdlab.py`.

## Endpoint-constrained alar RBF warp (24 Dec 2026)

### Hypothesis

The prior smooth alar-width warp could slightly move the nose-length and
nasal-height endpoints while correcting the width/IOD ratio. A Gaussian
radial-basis displacement field was fitted to move the two alar anchors to a
train-selected target ratio while pinning both inner canthi, subnasale, nose
tip, and the nasal-height endpoint. This tests whether width calibration can
be isolated from the other measured dimensions without losing scan geometry.

### Selection and result

The deformation scale, correction fraction, and blend of the scan-trained
normal-ratio calibrator with the same-input UVFaceFusion ratio were chosen by
five-fold subject-held-out ratio MAPE over the 232 RealDenseFace training
identities, with mesh quality as a hard gate. The initial exact floating-point
minimum selected sigma 0.50 IOD, correction fraction 0.75, and a 0.10
normal-calibrator / 0.90 UVFaceFusion ratio blend. A later training-only
selection audit found the OOF ratio differences between scales were only
about 1e-11 percentage points, so it added a 1e-6-point tie tolerance and
selected the least-displacing scale, sigma 0.15 IOD. Correction fraction and
ratio blend remained 0.75 and 0.10. OOF ratio MAPE remains 4.998%. The
corrected selection was applied to the same reused 11-identity validation
scan cohort and the 96-subject AST-Face transfer.

The candidate's width/IOD ratio MAPE was 7.331%, compared with 12.160% for the
normal-guided mesh before correction and 7.823% for UVFaceFusion. The paired
candidate-minus-UV difference was -0.492 percentage points (subject-bootstrap
95% CI [-3.068, +1.961]; exact sign-flip p=0.729; 6/11 subjects favored the
candidate). The point estimate is better than UVFaceFusion, but the small,
reused validation cohort does not resolve the difference.

The constrained field preserved the selected mesh's direct nose length and
nasal height to numerical precision: maximum displacement of the five pinned
landmarks was 1.4e-10 mm. Nose-length MAE remained 5.020 mm and nasal-height
MAE remained 3.476 mm. Alar-width MAE changed from 3.675 to 2.513 mm (delta
-1.162 mm, 95% CI [-3.088, +0.589]). Tip-projection MAE was essentially
unchanged (9.082 vs 9.080 mm). There were zero degenerate triangles, flips,
or extreme local area-ratio failures.

After the tie-tolerant scale selection, whole-surface error changed by
-0.009 mm (45.201 to 45.192 mm; 95% CI [-0.019, +0.001]) and face-region
error by -0.003 mm (15.259 to 15.256 mm; 95% CI [-0.006, -0.001]) against the
unmodified normal-guided candidate. Neither establishes a meaningful broad
geometry gain.

On the 96-subject AST controlled-render transfer, the endpoint-constrained
warp used the same Face Studio meshes and same-input UVFaceFusion ratio targets
as the previous Gaussian warp. Width/IOD ratio MAPE was identical to the
target baseline at 7.385% by construction. Relative to the previous Gaussian
warp, the RBF reduced whole 468-point error by 0.00248 mm (95% subject-
bootstrap CI [-0.00368, -0.00128], 63/96 improved) and 12-point nose error by
0.02574 mm (CI [-0.03060, -0.02099], 81/96 improved). Nose length and nasal
height MAEs were unchanged to numerical precision. Against Face Studio, the
RBF still had 0.00489 mm higher whole error and 0.29098 mm higher nose-12
error; against UVFaceFusion it had 0.13114 mm higher whole error but 1.40310
mm lower nose-12 error. This is a small geometry improvement over the prior
warp, not a win over Face Studio or a broad win over UVFaceFusion. All 96
meshes passed the implemented triangle quality checks; the maximum pinned
vertex displacement was below 1e-14 in the stored coordinate units. The
median-subject error-map figure is
`outputs/ast-endpoint-constrained-alar-warp-comparison.png`.

### Conclusion and next step

The endpoint-pinning constraint worked as specified and prevented the width
warp from changing nose length or nasal height. It did not establish a
statistically supported ratio or surface improvement over UVFaceFusion. The
main next experiment should apply this frozen warp to a larger same-input
cohort and compare it with the previous unconstrained alar field; do not tune
on the current 11 validation identities. A fresh real-photo scan cohort is
still needed for external confirmation.

Reproduce with `python research/experiment_realdenseface_endpoint_constrained_alar_warp.py`
and `python research/experiment_ast_endpoint_constrained_alar_warp.py`.
Render the comparison with
`python research/visualize_ast_endpoint_constrained_alar_warp.py`. The
selected configuration, per-subject measurements, validation surface scores,
AST paired metrics, and mesh paths are in
`research-data/skullptor-normal-estimator/endpoint-constrained-alar-warp.json`
and `research-data/dense-benchmark/ast-endpoint-constrained-alar-warp.json`.

### Normal-guided gate scoring correction (2026-12-26)

The first run of `evaluate_projected_corrector_pose_gate.py` sampled registered scan points with the Face Studio prediction topology. The normal-guided mesh experiment samples scan points with the RealDenseFace scan topology and uses Face Studio topology only for predicted points. The evaluator now accepts separate scan faces and candidate coordinates already in world millimeters. After matching the experiment protocol, the nasal-gate075 candidate changed whole-scan error by +0.063 mm (paired 95% CI −0.181 to +0.305); the pose-gated result changed it by +0.027 mm (CI −0.206 to +0.265). Neither is a clear whole-scan improvement. Face-region error improved by 1.760 mm after gating (CI −2.114 to −1.328), with all ten supported identities improving; the unsupported identity falls back to Face Studio. Ratio MAPE remained 15.087% by construction. This corrects the earlier apparent +2.903 mm regression, but does not establish external transfer, where the existing four-person result remains unfavorable. The corrected report is `research-data/skullptor-normal-estimator/generic-dinov2-nasal-gate075-pose-support-evaluation.json`.

### Joint geometry-and-measurement scale selection: AST transfer (2026-12-23)

I added a training-only scale-selection objective that gives equal weight to six training-relative errors: registered 468-point scan correspondence, 12-point nose correspondence, width/IOD ratio MAPE, nose-length MAE, nasal-height MAE, and tip-projection MAE. Five-fold subject-held-out ratio calibration is used for the ratio term. The selected configuration was sigma 0.50 IOD, correction fraction 0.75, and 0.10 normal-calibrator / 0.90 same-input UVFaceFusion ratio blend. The selected training score was 0.9341 (mean of the six normalized terms). Selection did not use RealDenseFace validation or AST labels; however, the base normal-guided model was trained on the RealDenseFace training scans, so this selection is a development procedure, not an unbiased evaluation of the base model.

On the 96 AST controlled-render subjects, sigma 0.50 achieved 4.6200 mm whole-468 error and 3.0513 mm nose-12 error, with 7.3849% width/IOD ratio MAPE. Against the previous Gaussian warp (4.5766 mm whole, 2.9627 mm nose-12), differences were +0.04336 mm whole (95% subject-bootstrap CI [+0.03153,+0.05526]; 72/96 worse) and +0.08860 mm nose-12 ([+0.06449,+0.11189]; 75/96 worse). Compared with the separately selected ratio-only sigma 0.15 RBF, sigma 0.50 is also worse by 0.04584 mm whole and 0.11434 mm nose-12. Length and height were pinned and unchanged; triangle quality checks found zero degeneracies, orientation flips, or area outliers.

This is a negative transfer result: the equal-weight training objective did not select a scale that generalized best to AST geometry. The sigma 0.15 ratio-only result remains the better AST RBF ablation, but it still trails Face Studio by 0.00489 mm whole and 0.29098 mm on the nose-12 metric. Do not describe either warp as an overall model win. The 96-person AST set has prior project use and consists of controlled renders of registered scans, not ordinary phone captures.

Reproduce the train-only selection with `python research/experiment_realdenseface_endpoint_constrained_alar_warp.py`, then score and render the frozen sigma with `python research/experiment_ast_endpoint_constrained_alar_warp.py` and `python research/visualize_ast_endpoint_constrained_alar_warp.py`. Training selection is in `research-data/skullptor-normal-estimator/endpoint-constrained-alar-warp.json`; AST scores and meshes are in `research-data/dense-benchmark/ast-endpoint-constrained-alar-warp-sigma-050.json` and its sigma-050 mesh folder. The prior sigma-015 AST result is preserved separately. The figure is `outputs/ast-endpoint-constrained-alar-warp-sigma-050-comparison.png`.


