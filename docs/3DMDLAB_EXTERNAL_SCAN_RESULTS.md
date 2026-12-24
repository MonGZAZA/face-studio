# iBUG 3dMDLab external scan check

## Data and protocol

Downloaded the public iBUG 3dMDLab_real package from the [official ITWMM page](https://ibug.doc.ic.ac.uk/resources/itwmm/). It contains eight 2048 × 2448 images from four people (two expressions each), 68-point annotations, and registered LSFM reference meshes. The official evaluation code is in [menpo/itwmm](https://github.com/menpo/itwmm). This page is a public research benchmark; its download page does not state a blanket redistribution license.

Prepared the eight images as four two-view subject sets and ran the existing UVFaceFusion and VGGTFace pipelines. The primary ratio is nasal-alar width divided by inner-canthal width, measured at corresponding LSFM/FLAME anchors. The scan is used only for evaluation. A second shape diagnostic aligns each reconstructed mesh to its scan by four anchors and compares nearest vertices in a nose-centered region. That shape metric is custom and is not the official evaluator. The upstream evaluator supports LSFM, Basel and Surrey mesh representations; these runs output FLAME meshes, so feeding them to the official evaluator would assign incorrect landmark correspondences. The official metric was therefore not claimed. The evaluator's implementation requires Menpo/Menpo3D packages, which are also absent from the reconstruction environment.

## Results

### Frozen input-mesh-only 3DWF residual transfer

I trained the input-mesh-only canonical shape residual model on the 90 3DWF
identities, then froze its ridge setting (0.1) and full strength before
applying it to the four existing Face Studio 3dMDLab meshes. No 3dMDLab scan
or scan landmark enters the correction features, model fit, or setting
selection. Both raw and corrected outputs use the same seven scan-defined
stable anchors for evaluation alignment. This is a transfer diagnostic, not
the official ITWMM metric.

The correction did not transfer reliably. Nose-region sampled-surface error
changed by +0.113 %IWD on average (95% subject-bootstrap interval -0.395 to
+0.622), with two subjects improving and two worsening. Central-face error
increased by +0.273 %IWD (interval +0.072 to +0.474); three of four subjects
worsened. This is evidence against applying the Kinect-trained residual field
to this 3dMDLab capture domain. It does not show that mesh-only correction is
generally ineffective; the cohort is only four people and has different
capture geometry. Keep it research-only and do not claim broad accuracy gains.

I then added an input-only support gate. It measures RMS distance between
IOD-normalized canonical Face Studio meshes and the nearest 3DWF training
mesh. The cutoff is the 95th percentile of leave-one-identity-out 3DWF
distances, fixed without using 3dMDLab scans or scores. In nested 3DWF folds,
the gate accepted 83/90 held-out identities; applying it preserved a mean
surface change of -0.215 %IOD (the ungated result was -0.238). All four 3dMDLab
inputs exceeded the cutoff (nearest distances 0.0313--0.0460 versus 0.0267),
so the gate abstains on every one. This prevents the measured negative
cross-domain transfer in this cohort while retaining most in-domain cases.
However, among the seven rejected held-out 3DWF identities, the learned
correction still improved symmetric surface error for all seven (mean change
-0.292 %IOD). So this distance gate identifies a capture-domain mismatch in
this pilot; it does not predict which individual correction will help. It
must not be described as a learned accuracy/confidence score. The gate is an
unvalidated support heuristic and needs additional external cohorts before
production use.

Reproduce with `python research/transfer_3dwf_mesh_correction_3dmdlab.py`.
The frozen per-scan outputs and subject bootstrap summaries are in
`research-data/3dwf-input-mesh-only-correction-3dmdlab-transfer.json`.

| Method | Ratio MAPE | Legacy nearest-vertex diagnostic (% IWD) |
|---|---:|---:|
| UVFaceFusion, two views | 9.20% | 11.87% |
| UVFaceFusion canonical template prior | 4.09% | 8.73% |
| UVFaceFusion prior-shrunk, alpha 0.74 | 7.51% | 10.63% |
| VGGTFace, two views | 71.74% | 23.75% |

### Exact-frame Face Studio reconstruction added

Face Studio's MediaPipe detector and two-view `fuseShape` reconstruction were
run on the exact eight image files used by the two dense baselines. The
registered scans were kept out of reconstruction and used only for evaluation.
Face Studio produced a 468-vertex mesh plus alar width, inner-canthal distance,
ratio, nose length, and nasal height for each person.

| Method | Scan-defined ratio MAPE (4 people) | Uniform-sampled nose-surface diagnostic (% IWD) |
|---|---:|---:|
| Face Studio, two views | **6.82%** | 8.15 |
| Face Studio + AST-Face full-shape correction | 3.66% | 12.99 |
| Face Studio + AST-Face correction + nasal blend | **3.20%** | 12.91 |
| Face Studio + RealDenseFace component ratio transfer and smooth alar warp | 5.63% | 8.15 |
| UVFaceFusion, two views | 9.20% | **7.48** |
| VGGTFace, two views | 71.74% | 26.07 |

The paired subject-bootstrap ratio difference for Face Studio minus UVFaceFusion
is −2.38 percentage points with 95% interval [−4.93, +0.18], which includes
zero. A component correction trained only on the 232 usable RealDenseFace
training subjects and selected there (nose length, nasal height, and nose
depth, each normalized by predicted inner-eye distance) lowers the Face Studio
ratio point estimate to 5.63% on 3dMDLab. Its difference from raw Face Studio
is −1.20 points (95% interval [−7.67, +4.12]); versus UVFaceFusion it is
−3.58 points (95% interval [−7.50, +0.22]). Both intervals cross zero. We
applied the ratio prediction to the mesh with a smooth Gaussian alar endpoint
warp (sigma 0.12 of predicted inner-eye distance). The local surface score
remains 8.15 %IWD, with paired change +0.008 %IWD (95% interval
[−0.022, +0.027]); this is no measurable surface change on four people. For
the raw surface comparison, Face Studio minus UVFaceFusion is +0.67 %IWD (95%
subject-bootstrap interval [+0.33, +1.18]); raw Face Studio is worse on this
nasal surface diagnostic. The metric uniformly
samples 30,000 points from each prediction and scan triangle mesh and computes
symmetric nearest-sample distance inside a 2-IWD nose-centered mask.

### AST-Face full-shape correction transfer (no 3dMD tuning)

I trained the existing PCA/ridge full-shape correction on the 96 complete
AST-Face five-view cases only. Rank 30 and lambda 1 were frozen because this
was the modal setting in the subject-held-out AST geometry folds. The optional
nasal blend alpha 0.75 was also frozen from the AST inner folds. I applied
both corrections to the four exact-frame Face Studio 3dMDLab meshes without
using their scans for training, model selection, or adaptation. The scan score
was then rerun with the same alignment and masks as the raw model comparison.

| Method | Ratio MAPE | Nose surface (% IWD) | Central-face surface (% IWD) |
|---|---:|---:|---:|
| Raw Face Studio | 6.82% | 8.15 | 21.01 |
| AST-Face full-shape correction | 3.66% | 12.99 | 28.06 |
| AST correction + AST-selected nasal blend | 3.20% | 12.91 | 28.02 |
| UVFaceFusion | 9.20% | **7.48** | **18.02** |

The corrected ratio point estimates are lower, but the raw shape correction's
paired ratio difference from UVFaceFusion is −5.54 points (95% interval
[−11.25, +0.17], crossing zero). The preselected nasal blend minus UVFaceFusion
is −6.01 points (interval [−10.34, −1.22]); with four independent subjects
and multiple exploratory contrasts, this is only a pilot signal and requires
replication. In the geometry measures, AST correction minus raw Face Studio is
+4.84 %IWD on the nose surface (interval [+3.41, +5.89]) and +7.05 %IWD on
central face (interval [+4.39, +10.56]), both worse. It is also worse than
UVFaceFusion by +5.51 and +10.04 %IWD respectively. The ratio correction
therefore fails the joint objective: it changes the metric ratio in the
desired direction while moving the mesh farther from the scan. This is
evidence of domain-transfer distortion from the AST-Face shape prior, not a
successful whole-face improvement.

The optional nasal blend slightly reduces the correction's surface error
relative to the unblended transfer (−0.077 %IWD at the nose and −0.041 %IWD
centrally), but the paired changes are tiny and do not recover the raw mesh.
The corrected scan-derived ratio MAPE point estimate is lower than both raw
Face Studio and UVFaceFusion, while nose length, nasal height, and tip
projection remain worse than raw Face Studio for the unblended shape
correction. Keep this as a negative geometry-transfer result and do not enable
the correction in the application.

### Mixed AST / RealDenseFace correction transfer

The frozen rank-50, lambda-1 model trained on 96 AST-Face and 232
RealDenseFace identities was applied directly to the exact two-view Face
Studio meshes above. No 3dMDLab mesh or scan was used for training, selection,
or adaptation. The four-subject result is a clear negative transfer:

| Metric | Face Studio | Mixed correction | Corrected minus raw (95% subject-bootstrap CI) |
|---|---:|---:|---:|
| Scan-defined ratio MAPE | 6.82% | 16.25% | +9.43 pp [+3.80, +15.06] |
| Nose surface error (% IWD) | 8.15 | 12.53 | +4.38 [+3.19, +5.64] |
| Central-face surface error (% IWD) | 21.01 | 29.17 | +8.16 [+6.22, +10.32] |

Every subject's ratio, nose-surface, and central-face error increased. The
model also raises ratio MAPE above UVFaceFusion (9.20%) and worsens both
surface metrics. Its success on the six Multiface five-view cases therefore
does not generalize to these four two-view 3dMDLab subjects. This supports
requiring a supported-capture gate and abstaining on 3dMDLab-like inputs; it
does not establish that the gate will recognize all unseen capture systems.
Exact per-subject comparisons are in
`research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json`;
the frozen correction is in `research-data/3dmdlab-mixed-shape-correction.json`.
The runner and scorer are
`research/run_mixed_shape_correction_3dmdlab.mjs` and
`research/score_3dmdlab_face_studio_surface.py`.

#### Topology-guarded mixed correction follow-up

I applied a scan-free per-mesh topology guard to the same frozen correction.
It chooses the largest blend on a fixed 201-point grid that preserves all
triangle orientations and keeps area ratios in [0.1, 10]. The four selected
alphas were 0.450, 0.335, 0.305 and 0.315; every guarded mesh passed the
orientation and area checks.

The guard reduced the unguarded model's external errors on all four subjects:
ratio MAPE fell from 16.25% to 9.55% (paired change -6.72 percentage points,
95% subject-bootstrap CI [-10.65, -2.79]); nose-centered surface error fell
from 12.53 to 8.44 %IWD (change -4.10, CI [-5.20, -3.03]); central-face
surface error fell from 29.17 to 22.42 %IWD (change -6.86, CI [-7.31,
-6.44]). However, the guarded model still did not beat raw Face Studio:
ratio MAPE was 9.55% versus 6.82% (change +2.72 pp, CI [+0.97, +4.47]),
nose surface error was 8.44 versus 8.15 %IWD (change +0.29, CI [-0.19,
+0.89]), and central-face error was 22.42 versus 21.01 %IWD (change +1.41,
CI [-0.26, +3.80]). The guard improves the severe negative transfer but does
not close it. Four people are too few for a broad transfer claim.

Reproduction:

```powershell
python research/guard_mixed_correction_3dmdlab.py
python research/score_3dmdlab_face_studio_surface.py research-data/3dmdlab-mixed-shape-correction-topology-guard.json research-data/dense-benchmark/3dmdlab-face-studio-topology-guard-comparison.json
```

I also applied the same-input UVFaceFusion ratio to the topology-guarded
mixed mesh with the local Gaussian alar warp, then reapplied the triangle
guard. The full warp passed on all four subjects. Ratio MAPE matched
UVFaceFusion at 9.20% by construction, but remained above raw Face Studio's
6.82% (difference +2.38 pp, 95% subject-bootstrap CI [-0.18,+4.93]). Nose
surface error was 8.42 versus 8.15 %IWD for raw (difference +0.27, CI
[-0.19,+0.85]); central-face error was 22.41 versus 21.01 %IWD (difference
+1.40, CI [-0.27,+3.78]). The hybrid did not establish external geometry or
measurement improvement. Its matching ratio is inherited from UVFaceFusion,
and this four-person result remains exploratory.

Reproduction:

```powershell
python research/guard_mixed_correction_3dmdlab.py
python research/score_3dmdlab_face_studio_surface.py research-data/3dmdlab-mixed-shape-correction-topology-ratio-hybrid.json research-data/dense-benchmark/3dmdlab-face-studio-topology-ratio-hybrid-comparison.json
```

### Same-side oblique-view correction experiment

Because both 3dMDLab input photos are oblique views (landmark-based pose
estimates span about +33° to +41° yaw), I trained another model from the 232
RealDenseFace training identities using only each subject's two detected views
closest to +37° yaw. No 3dMDLab references were used for training or model
selection. Five-fold subject-held-out selection on the RealDenseFace training
set chose rank 50 and lambda 1; mean per-vertex error fell from 9.41 mm to
5.14 mm within that training distribution.

This view-matched training did not transfer to the 3dMDLab scans. It raised
ratio MAPE from 6.82% to 13.23%, nose surface error from 8.15 to 12.41 %IWD,
and central-face error from 21.01 to 26.53 %IWD. All four subjects worsened on
all three measures. Paired increases were +6.40 pp for ratio MAPE (95% CI
[+3.70, +10.57]), +4.27 %IWD on nose surface ([+2.96, +5.57]), and +5.52
%IWD centrally ([+3.21, +8.29]). Matching the nominal yaw range alone does not
close this domain gap. The experiment remains a research-only negative result.
Training and transfer artifacts are
`research/train_realdenseface_oblique_shape_correction.mjs`,
`research-data/realdenseface-shape-correction-oblique.json`,
`research/run_realdenseface_oblique_correction_3dmdlab.mjs`, and
`research-data/3dmdlab-oblique-shape-correction.json`.

### Exploratory nose length, height, and projection diagnostics

The scorer also records three sparse-landmark diagnostics. It maps Face
Studio's bridge root (MediaPipe 168), anterior/pronasale point (4), and
subnasale (2) to LSFM 68-point scan marks 27, 30, and 33. Vertex 4 is used
because Face Studio's own nose-length definition measures from 168 to 4;
vertex 1 is a lower tip/columella point. For each prediction, it reports
absolute nose-length error, nasal-height error, and tip-projection error from
the scan eye plane, each normalized by scan inter-canthal distance.

| Method | Nose length error (% IWD) | Nasal height error (% IWD) | Tip projection error (% IWD) |
|---|---:|---:|---:|
| Face Studio | 46.13 | 12.03 | 22.00 |
| Face Studio + ratio warp | 46.13 | 12.03 | 22.00 |
| UVFaceFusion | 56.22 | 28.02 | 30.82 |
| VGGTFace | 34.30 | 29.30 | 18.06 |

These values are diagnostic only. The sparse scan-to-mesh correspondence has
not been validated against dense ground-truth correspondence or a standard
nose landmark protocol; the sample has only four independent people, and the
large errors require protocol inspection before ranking methods. Do not use
this table as evidence of nose superiority. The component ratio warp is
constructed to alter alar width and leaves these three measurements unchanged.
The scorer stores both mesh geometry and ratio/measurement outputs in the
machine-readable comparison record.

The new surface alignment uses seven non-nasal scan landmarks (inner and outer
eye corners, mouth corners, and chin). Baseline mesh landmarks are transferred
from the Face Studio neutral template to each baseline's neutral template
before alignment; the scan's alar points are excluded from the transform. This
removes the earlier nasal-alignment bias. The distance remains a custom local
diagnostic, not the official ITWMM score, and it covers only four independent
people. It gives no evidence that Face Studio beats UVFaceFusion on mesh
geometry; the current surface result favors UVFaceFusion.

### Scan-masked central-face surface diagnostic

I extended the scorer to measure a broader central-face region in addition to
the nose-only mask. A single scan-defined 2D convex hull through the 68-point
jaw and brow marks, with a fixed 1.25-IWD forehead extension, clips both the
aligned prediction and the scan. This excludes the scan's outer head area and
uses the same mask for all methods. Surface distances are symmetric, based on
30,000 deterministic uniform samples per full mesh, and normalized by IWD.
The seven-point similarity alignment still removes global scale, so this is a
shape comparison, not metric-mm accuracy or the official ITWMM metric.

| Method | Central-face surface error (% IWD) |
|---|---:|
| Face Studio | 21.01 |
| Face Studio + ratio warp | 21.01 |
| UVFaceFusion | **18.02** |
| VGGTFace | 44.99 |

Face Studio minus UVFaceFusion is +2.99 % IWD (four-subject paired bootstrap
95% interval [+1.83, +4.17]); this pilot favors UVFaceFusion on the broader
surface measure too. The ratio warp changes this score by effectively zero
(−0.0004 % IWD). This region mask is a project-defined evaluation choice; its
face boundary and forehead extension need external review before a paper
protocol is frozen. It strengthens the current negative mesh-transfer result,
but four people remain too few for a population claim.
Machine-readable outputs and exact image hashes are in
`research-data/3dmdlab-face-studio-landmarks.json`,
`research-data/3dmdlab-face-studio-meshes.json`, and
`research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json`.
Transfer fitting and scoring are reproducible with
`research/score_realdenseface_face_studio_same_domain_ratio.py` and
`research/score_3dmdlab_component_ratio_transfer.py`.

The ratio-shrinkage alpha was selected using only the 243-subject RealDenseFace-Ava256 training split, then transferred unchanged. Its improvement over raw UVFaceFusion on the ratio metric is 1.69 percentage points; the four-subject bootstrap interval for the change is [-3.59, 0.52] pp and includes zero. The shape diagnostic did not improve over the raw output (10.63% vs 11.87%) and remained worse than the canonical template prior. The frozen endpoint-offset ridge also transferred slightly worse than raw UVFaceFusion (9.40% vs 9.20%).

### AST-calibrated UV ratio-to-mesh transfer (negative)

I tested whether the ratio-guided mesh correction that was selected on AST-Face could transfer to these independent scan references. For each 3dMDLab image pair, I took the already frozen UVFaceFusion ratio, multiplied it by the median UV calibration factor from the seven AST-Face outer folds (1.07108), and realized that target on the raw Face Studio 468-point mesh with the same smooth local alar warp used in the AST benchmark. No 3dMDLab scan labels selected the multiplier or warp. The score uses the existing four-subject protocol: eight expression-specific scans, same inputs as the dense baselines, and fixed non-nasal alignment for mesh surface distance.

The candidate increased ratio MAPE from 6.82% to 11.11% (paired change +4.29 percentage points; four-subject bootstrap interval [-1.94, +10.51]). Nose surface error rose from 8.146 to 8.173 %IWD; the paired increase was +0.027 %IWD (interval [+0.014, +0.041]). Central-face error changed from 21.010 to 21.029 %IWD. This is a negative transfer result: an AST-Face-calibrated UV ratio should not be converted into a local mesh warp for this external capture domain. It does not establish an overall ranking from four people. The candidate and comparisons are in `research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json`; reproduce with `python research/score_3dmdlab_face_studio_surface.py`.

I also selected shrinkage from the full 243-subject training split using symmetric nearest-vertex Chamfer against its registered FLAME meshes (same trimmed similarity-ICP alignment for every candidate alpha). The best training alpha on a 0.05 grid was **1.0**, which means no shrinkage. On the 13-person held-out RealDenseFace validation split, raw alpha 1.0 was slightly better than the template alpha 0.0 (38.715 vs 38.719 coordinate units). On the 3dMDLab references, raw alpha 1.0 was also slightly better (0.2782 vs 0.2801 coordinate units). These differences are very small and do not establish an improvement; the direction argues against shipping the shrinkage as a full-shape correction. Details are in ignored `research-data/dense-benchmark/template-shrinkage-surface-results.json`, generated by `research/score_template_shrinkage_surface.py`.

## What this supports

This is a useful external check that catches unstable two-view behavior in VGGTFace and shows a possible, unconfirmed improvement to one scan-defined ratio after shrinkage. Shape evidence does not support that change: train-selected shrinkage chose the raw prediction, and the custom local surface diagnostic still places the generated UVFaceFusion surface farther from the scan than its canonical prior. The next method work should focus on view-quality/reliability weighting and region-specific correction rather than global shape shrinkage; this evidence does not establish improved general face reconstruction.

There are only four independent people, two expressions per person, and controlled scanner-camera images rather than casual phone photos. The confidence interval crosses zero. Do not use these numbers as phone-photo accuracy or as an official ITWMM leaderboard comparison. Broader scans and phone photographs with independent scans remain necessary for a strong accuracy claim.

## Reproduction

- Prepare input: `research/prepare_3dmdlab_benchmark.py`
- Run official model wrappers: `research/run_dense_benchmark.py`
- Score ratios and prior transfer: `research/score_3dmdlab_benchmark.py`, `research/score_3dmdlab_transfer.py`
- Score the custom shape diagnostic: `research/score_3dmdlab_surface.py`
- Reconstruct Face Studio outputs: `research/prepare_3dmdlab_face_studio_inputs.py` and `src/research/threeDmDLabFaceStudio.run.test.ts`
- Train the AST-Face correction and transfer it without scan adaptation: `src/research/astShapeTransfer3dmdlab.run.test.ts` (set `FACE_STUDIO_3DMD_AST_SHAPE_TRANSFER=1`)
- Score exact-frame Face Studio vs dense model meshes: `research/score_3dmdlab_face_studio_surface.py`
- Apply the RealDenseFace component correction and smooth mesh warp: `research/score_3dmdlab_component_ratio_transfer.py` and `research/score_3dmdlab_face_studio_surface.py`
- Machine-readable outputs are under ignored `research-data/dense-benchmark/`.

### AST-trained learned nasal patch transfer

I froze a patch predictor trained on 96 AST-Face identities and transferred it
to the four 3dMDLab subjects without using their scans for fitting or tuning.
Its global correction and local patch settings (`rank=30`, global ridge
`lambda=1`, patch ridge `lambda=100`, radius `0.15 cm`, blend strength `0.25`)
were frozen from AST-only nested-fold selection. Input hashes and mesh arrays
were checked against the existing exact-frame 3dMDLab reconstruction before
scoring. All methods used the same seven non-nasal scan-landmark similarity
alignment and the same scan-defined nose and central-face masks.

| Metric | AST global correction | Learned nasal patch | Patch minus global (95% subject bootstrap CI) |
|---|---:|---:|---:|
| Nose surface error (% IWD) | 12.991 | 12.987 | −0.004 [−0.032, +0.026] |
| Central-face surface error (% IWD) | 28.060 | 28.083 | +0.024 [−0.013, +0.063] |
| Nose length error (% IWD) | 52.442 | 50.393 | **−2.049 [−2.763, −1.256]** |
| Nasal height error (% IWD) | 20.020 | 18.660 | **−1.360 [−2.248, −0.472]** |
| Tip projection error (% IWD) | 35.632 | 35.019 | **−0.613 [−0.964, −0.185]** |
| Ratio MAPE | 3.657% | 4.586% | +0.929 pp [−0.029, +2.531] |

The transferred patch improved the three sparse nose-dimension diagnostics
relative to the AST global correction, while nose surface distance was
effectively unchanged and ratio MAPE moved in the wrong direction. Against
raw Face Studio, the patch still has much worse nose-surface error (12.987%
vs 8.146% IWD) because the global AST correction itself transfers poorly.
It also has larger scan-landmark nose-length error (50.39 vs 46.13% IWD),
nasal-height error (18.66 vs 12.03% IWD), and tip-projection error (35.02 vs
22.00% IWD) than raw Face Studio. Its lower ratio-MAPE point estimate
(4.59% vs 6.82% raw Face Studio and 9.20% UVFaceFusion) is not significant
against either in the four-subject paired bootstrap. Thus the apparent
measurement gains apply only against the AST global correction and do not
carry over to the production baseline or to all nasal components.
This four-subject pilot suggests that explicit nasal landmarks and scanned
surface quality are separate outcomes. It does not establish a general mesh
win, and the patch should not be treated as a replacement model. The transfer
runner is `research/run_3dmdlab_nasal_patch_transfer.mjs`; the updated scorer
is `research/score_3dmdlab_face_studio_surface.py`.

### Correction-displacement abstention audit

I measured the RMS vertex displacement from the AST global correction and set
an abstention threshold at its AST outer-fold 95th percentile (**6.513 mm**).
This threshold uses only the correction/input displacement and does not inspect
the scan reference or the candidate's error. On AST-Face it retained correction
for 91/96 subjects and reverted five to raw Face Studio. Gated whole-mesh error
was 1.947 mm versus 1.767 mm for always correcting and 4.569 mm raw; nose
region error was 1.807 versus 1.776 and 2.646 mm; ratio MAPE was 4.689% versus
4.202% and 14.214%. The abstention gate therefore preserves most of the
in-domain gain but is worse than always correcting on AST.

All four 3dMDLab corrections had RMS displacement above the threshold
(9.96–19.18 mm), so the gate reverted all four to raw Face Studio. This avoids
the AST correction's scan-surface degradation (nose 8.146% vs 12.991% IWD;
central face 21.010% vs 28.060% IWD), but also gives up its better ratio point
estimate (6.824% vs 3.657% MAPE). This is a geometry-first abstention policy,
not a universally more accurate model or a phone-domain validation. Reproduce
with `research/audit_ast_correction_displacement_gate.py`; output is
`research-data/ast-correction-displacement-gate-audit.json`.

## Matched two-view rank sweep and frozen 3dMDLab transfer

To test whether the rank-100 finding depends on the five-view condition, I ran the same 60-setting mode/rank/ridge sweep using the exact two-view RealDenseFace train and validation inputs. Training-only five-fold selection again chose `coordinates_plus_dense_shape`, rank 100, ridge 100. On the 11 held-out RealDenseFace scans, it reduced corresponding whole-vertex error from 2.385 to 2.304 mm (paired −0.081 mm, 95% CI −0.118 to −0.043) and 12-point nose error from 0.991 to 0.916 mm (−0.075 mm, CI −0.127 to −0.023) versus the earlier two-view dense corrector. Its ratio MAPE was slightly worse, 5.689% vs. 5.516% (paired +0.173 pp, CI −0.781 to +1.208). Against two-view UVFaceFusion mapped to the same Face Studio topology, rank 100 was lower on whole and nose vertex error; its ratio advantage was uncertain (CI crossed zero).

The frozen rank-100 model was then applied to the four-person 3dMDLab pilot using the same two photos supplied to the existing Face Studio/UVFaceFusion two-view comparison. No 3dMDLab scans were used for training or selection. Transfer failed geometrically: nose-region surface error was 10.604% IWD vs. 8.146% for raw Face Studio (+2.458, 95% CI +1.673 to +3.081), and central-face error was 27.223% vs. 21.010% (+6.213, CI +3.776 to +8.650). Ratio MAPE was 8.602% vs. 6.824% raw (+1.777 pp, CI −1.972 to +6.531). It also regressed against the prior frozen two-view correction on nose error by +0.372 %IWD (CI +0.177 to +0.569) and ratio MAPE by +1.394 pp (CI +0.194 to +3.223).

This is an independent scan-domain warning, not a reason to discard the held-out RealDenseFace result. It shows that increasing correction rank can improve in-domain mesh and nose geometry while worsening transfer to a different capture system. Do not deploy this model or describe it as broadly better. Full training-CV grid, validation PLYs, four external PLYs, and per-subject results are in `research-data/realdenseface-two-view-dense-cue-rank-sweep.json`; reproduce the rank sweep with `python research/experiment_realdenseface_two_view_dense_cue_rank_sweep.py` and the transfer score with `python research/score_3dmdlab_face_studio_surface.py`.


## UVFaceFusion surface with frozen ratio-only warp

I separated the prior global blend from the local measurement correction. The candidate starts with UVFaceFusion projected to the 468-point Face Studio topology and applies only the previously train-selected RealDenseFace ratio prediction through the 0.04-eye-width local alar warp. This uses the same frozen two-photo inputs as the 3dMDLab baselines; no 3dMDLab scan was used for training or selection.

On the four-person 3dMDLab cohort, ratio MAPE was 4.713% versus 9.410% for the matched projected-UV control and 9.202% for native UVFaceFusion. Against the projected control, paired ratio change was -4.697 percentage points (subject-bootstrap 95% interval [-9.146,-0.254]), with exact sign-flip p=0.125 at n=4. Nose surface changed +0.0095 %IWD (CI [-0.0040,+0.0298]) and central-face surface +0.0047 (CI [-0.0029,+0.0153]), effectively preserving the projected mesh. Against native UVFaceFusion, the candidate is still worse on nose surface (+0.204 %IWD, CI [+0.126,+0.311]) and central-face surface (+1.034, CI [+0.846,+1.249]); the ratio difference of -4.489 pp has a CI crossing zero. The candidate preserves nose length, nasal height and tip projection to numerical precision relative to UVFaceFusion. It is a small-cohort Pareto result, not a joint win over the native competitor.

Reproduce with `python research/experiment_uv_only_surface_ratio_warp_3dmdlab.py` and `python research/score_3dmdlab_face_studio_surface.py`. Candidate meshes and measurements are under `research-data/3dmdlab-uv-only-surface-ratio-warp-meshes/`; scores are included in `research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json`.

## Native UVFaceFusion with train-shrunk local ratio warp

To avoid the surface loss from projecting UVFaceFusion onto Face Studio's 468-point topology, I ran the frozen local ratio correction directly on native UVFaceFusion meshes (6,986 vertices). Its alpha was selected using only five-fold subject-held-out RealDenseFace training predictions: alpha 0.20, with 5.274% OOF ratio MAPE, versus 5.471% for raw UVFaceFusion and 7.796% for the unshrunk correction. The 3dMDLab scans were not used for training, selection, or inference.

On the four-person 3dMDLab cohort, ratio MAPE fell from 9.202% to 7.920% (paired change -1.282 percentage points, bootstrap 95% CI [-2.202,-0.043]); exact sign-flip p=0.25 at n=4. Nose surface changed +0.0020 %IWD (CI [-0.0010,+0.0051]) and central-face surface +0.0011 (CI [-0.0006,+0.0029]), effectively unchanged. Nose length, height, and tip protrusion stay unchanged because the warp alters alar width only. All four native meshes have zero degenerate triangles, orientation flips, and extreme area changes. This is the closest current candidate to a joint improvement over native UVFaceFusion in this pilot, but the sample is too small for a superiority claim and is no longer a fresh test cohort. Artifacts are in `native-uv-ratio-warp-3dmdlab/`.

## Nose endpoint correspondence sensitivity

A four-fold, subject-held-out 2D annotation audit consistently selected Face Studio vertex 420 as the image correspondence for iBUG/LSFM point 30, instead of the current vertex 4. Applying that image-selected mapping to the same four raw meshes under the existing non-nasal alignment changed nose-length error from 46.13 to 10.88 %IWD and tip-protrusion error from 22.00 to 6.51 %IWD. All four subject means improved for both metrics, but the exact sign-flip p-value is 0.125 at n=4. This changes the measurement correspondence, not the mesh. Treat prior sparse nose-length and tip-projection rankings as uncertain pending a larger or documented topology-mapping validation. Surface Chamfer and scan-defined width/IWD are unchanged. Reproduce with `research/audit_3dmdlab_face_studio_2d_correspondence.py` and `research/audit_3dmdlab_nasal_correspondence_3d.py`; outputs are in `research-data/3dmdlab-face-studio-2d-correspondence-audit.json` and `research-data/3dmdlab-nasal-correspondence-3d-validation.json`.
