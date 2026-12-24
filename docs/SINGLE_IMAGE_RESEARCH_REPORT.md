# Single-image 3D face reconstruction: research definition and first experiment

## Research question

Can Face Studio recover more accurate facial geometry from one RGB photograph by
combining its 468-landmark lift with a subject-held-out statistical shape prior,
and then with image-space geometric evidence (surface normals, depth/UV cues and
silhouette) rather than trusting landmark depth alone?

The target is geometric accuracy, not only a plausible render or a ratio that
looks stable. The primary metrics are aligned landmark-mesh error, regional
nose/eye/lower-face error and, once dense scan files are available, point-to-
surface/Chamfer and normal error.

## What Face Studio currently does

The current single-image path is the `fuseShape([view])` special case of the
multi-view pipeline. It takes MediaPipe landmarks, estimates a similarity pose,
uses the detector's weak depth plus perspective and a canonical population
prior, and applies robust smoothing. It does **not** infer a dense depth map or
surface normals from pixels. Therefore nose depth, cheek curvature, and the
occluded side are under-constrained by one photograph.

The existing five-photo endpoint calibration is a different experiment. It
corrects ratios after multi-view fusion; it is not a single-image full-geometry
method.

## Executed AST-Face experiment

Dataset: 98 registered AST-Face subjects represented as 468-point meshes, with
490 detector outputs (five images per subject). The experiment uses exactly one
detector image for each held-out subject. All five images from the other
subjects are available to the training fold. Subjects, not images, define the
seven folds.

Methods:

1. **Landmark lift** — align the detector output to the canonical face. This is
   the current single-image baseline.
2. **Population mean** — replace the lifted shape with the training-fold mean
   registered face.
3. **Learned shape correction** — project the lifted shape into a PCA shape
   space built from the training subjects, then predict held-out PCA scores with
   a ridge regressor. No test subject contributes to the model.

Measured result from `research-data/single-image/benchmark.json`:

The Chamfer and normal columns below are computed on the registered 468-point
topology. They are useful controlled diagnostics, but they are not equivalent
to dense scan-to-mesh evaluation.

| Method | Vertex mean (mm) | Chamfer L1 (mm) | Chamfer L2 (mm) | Nose (mm) | Eyes (mm) | Lower face (mm) | Normal similarity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Landmark lift | 5.214 | 4.395 | 5.177 | 6.324 | 3.259 | 9.463 | 0.9564 |
| Population mean | 1.917 | 1.861 | 2.249 | 2.141 | 1.907 | 4.149 | 0.9809 |
| PCA projection only | 3.716 | 3.505 | 4.253 | 5.494 | 3.052 | 7.349 | 0.9397 |
| Calibrated dense-cue fit | 2.093 | 2.031 | 2.438 | 2.465 | 2.041 | 4.704 | 0.9791 |
| Bootstrap ensemble correction | 1.620 | 1.572 | 1.890 | 1.818 | 1.820 | 3.626 | 0.9834 |
| Learned shape correction | **1.616** | **1.569** | **1.887** | **1.827** | **1.812** | **3.624** | **0.9835** |

Relative to the landmark lift, the learned correction reduced mean error by
3.598 mm (69.0%), Chamfer L1 by 64.3%, Chamfer L2 by 63.5%, nose error by
71.1%, eye error by 44.4%, and lower-face error by 61.7%. These are actual
executed results on AST-Face's registered landmark
mesh; they are not dense-scan or real-phone claims. The large gain also shows
that the detector output contains substantial pose/domain noise and that this
benchmark should be extended with a dense scan before making a deployment claim.

The paired 2,000-sample subject bootstrap estimated a 3.598 mm mean vertex
gain, with a 95% interval of [3.492, 3.704] mm. This interval is for the
controlled AST-Face landmark benchmark only; it does not transfer to NoW,
NeRSemble, or real phone captures.

The subject-level distribution also improved: median error fell from 5.218 mm
to 1.534 mm, and p90 error fell from 6.017 mm to 2.059 mm. The ten worst
learned-correction subjects remain between 2.09 and 2.68 mm, rather than
showing catastrophic failures in this controlled cohort. Their indices are
stored in the benchmark JSON for later inspection; they are not treated as a
general failure analysis until real RGB images are available.

As a frame-selection robustness check, the same fold models were evaluated on
all five detector samples for every held-out subject (490 images total). The
mean error was 5.196 mm for the lift and 1.608 mm for the learned correction
(69.1% improvement); median error was 5.157 → 1.549 mm and p90 was 6.018 →
1.997 mm. This confirms that the result is not caused by selecting one
particularly favorable frame per identity. The full output is
`research-data/single-image/all-samples.json`.

The learned head also transferred without retraining to two shifted detector
styles. On 294 images per style, mean error changed from 4.903 → 1.875 mm
(61.8%) for `shift` and 5.299 → 1.842 mm (65.2%) for `shift2`; p90 error was
2.294 mm and 2.351 mm after correction. These are still rendered-detector
styles, not independent real photographs, but they are stronger evidence than
an in-domain-only result. The raw outputs are in
`research-data/single-image/shifted-transfer.json`.

### Anatomical-ratio evaluation

Because the application reports facial proportions, the same subject-held-out
protocol was also scored on seven ratios using all 490 detector samples. Each
prediction was similarity-aligned to its registered target before computing the
ratio. The metric is mean absolute percentage error (MAPE); this is a ratio
accuracy diagnostic, not a clinical validity claim.

| Ratio | Landmark lift MAPE | Learned correction MAPE | Relative error reduction |
|---|---:|---:|---:|
| Nose width / inner-eye distance | 17.55% | 3.59% | 79.5% |
| Mouth width / nose width | 5.31% | 4.02% | 24.2% |
| Eye width / inner-eye distance | 3.98% | 3.24% | 18.8% |
| Middle third / lower third | 7.58% | 3.24% | 57.3% |
| Lower-face split | 18.19% | 5.22% | 71.3% |
| Goode projection ratio | 49.27% | 7.33% | 85.1% |
| Nose projection / inner-eye distance | 53.10% | 8.47% | 84.1% |
| **All ratios pooled** | **22.14%** | **5.02%** | **77.3%** |

The output is `research-data/single-image/ratio-benchmark.json`. The large
profile-ratio gains are expected because the raw detector lift uses a weak,
population-like depth estimate. They should not be interpreted as proof that a
single image has recovered hidden depth; they show that the learned prior
corrects the systematic bias in this AST-Face detector/mesh protocol. A real
photo-to-scan benchmark is still required before making a clinical or
cross-device claim.

Visual summary: [`single_image_error_comparison.svg`](single_image_error_comparison.svg).
Ratio summary: [`single_image_ratio_error.svg`](single_image_ratio_error.svg).

The reusable research implementation is
`src/research/singleImageCorrection.ts`; the production app does not import it
yet because the current evidence is still limited to registered AST-Face
geometry.

The dense-cue fitting layer is now separated in
`src/research/denseCueFit.ts`. It accepts per-vertex canonical targets and
confidence values, weights x/y correspondence separately from depth, and fits
the result in the held-out shape space. This is the solver that a future
Pixel3DMM- or RealDenseFace-style predictor will feed; it does not pretend to
be a learned cue predictor by itself.

Its first synthetic sanity ablation is saved in
`research-data/single-image/dense-cue-sanity.json`: with injected 0.5 mm x/y
noise and 1.4 mm depth noise, uniform cue weighting reached 1.333 mm mean
vertex error, random confidence weighting reached 1.397 mm, and the first
inverse-error confidence heuristic reached 1.411 mm. This is a negative result:
the current shape-space solver does not benefit automatically from confidence
weights. The future paper experiment must calibrate confidence and tune how it
enters the shape fit; adding a confidence channel alone is not an improvement.

The PCA ablation is important: simply projecting the detector shape into a
training-subject PCA space made the result worse (3.716 mm). The gain comes
from learning a mapping from detector-space observations to true identity
shape, not from PCA regularization alone. This is the first implementation
decision the next image-cue model must preserve and test against.

The first training-fold-calibrated dense-cue fit reached 2.093 mm, worse than
the 1.917 mm population mean and the 1.616 mm learned correction. This is a
second negative result: estimating static landmark reliability from detector
residuals is not enough. The dense predictor must provide image-dependent
confidence and usable geometric targets, not just fixed per-vertex weights.

A five-head bootstrap ensemble reached 1.620 mm, essentially matching but not
beating the single ridge head at 1.616 mm. The extra uncertainty machinery
does not earn accuracy on this cohort, so it should be retained only if it
improves failure detection or calibrated intervals on a larger external
dataset.

## Literature position

The following ideas are established and therefore are not, by themselves, the
novel contribution:

| Method | Main idea | Relevance |
|---|---|---|
| MICA (ECCV 2022) | Identity-recognition features for metric face shape | Strong metric baseline; reports lower NoW error than earlier methods. [Project](https://wojciechzielonka.com/mica/) |
| MoSAR (CVPR 2024) | Monocular avatar reconstruction with differentiable shading and intrinsic attributes | Supports shading-aware fitting. [Paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Dib_MoSAR_Monocular_Semi-Supervised_Model_for_Avatar_Reconstruction_using_Differentiable_Shading_CVPR_2024_paper.pdf) |
| Pixel3DMM (2025) | DINO features predict per-pixel normals and UV coordinates, followed by FLAME fitting | Closest methodological precedent for adding dense image cues. [Paper](https://simongiebenhain.github.io/pixel3dmm/static/Pixel3DMM.pdf) |
| FaceLift (ICCV 2025) | Diffusion-generated side/back views followed by Gaussian-splat reconstruction | Strong full-head/view-synthesis baseline, but not designed around anatomical ratio accuracy. [Paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Lyu_FaceLift_Learning_Generalizable_Single_Image_3D_Face_Reconstruction_from_Synthetic_ICCV_2025_paper.pdf) |
| RealDenseFace (arXiv 2026) | Dense UV-to-image correspondence and relative-depth maps followed by a fast Gauss-Newton 3DMM fit | Current closest route for a practical dense geometric fitting stage. [Paper](https://arxiv.org/abs/2608.09238) |
| OptiFaces (ICLR 2024 Tiny Paper) | Selects a small set of identity shapes from a Headspace database as a dataset-specific shape prior | Useful population-prior control; it is not an image-conditioned reconstruction method. [Paper](https://openreview.net/pdf?id=KzNM3S3IDT) |
| NoW | Standard monocular face benchmark with scan-to-mesh evaluation | Required external evaluation protocol. [Benchmark](https://now.is.tue.mpg.de/) |

## Official-baseline reproduction audit

The official MICA and Pixel3DMM repositories were cloned under
`research/external/` and their inference entry points were inspected. A fair
execution on AST-Face is not yet possible in this environment:

- MICA source revision: `af22e7a5810d474bc28a1433db533723d6bd2b07`.
- Pixel3DMM source revision: `fcd1fa973c7715b02a8948dfc679dff53cf85924`.

- MICA requires its downloadable checkpoint, InsightFace model files and the
  licensed FLAME2020 model. Those assets are now present in the research data
  area, and the released model was executed on the frozen AST-Face five-photo
  inputs as a separate ratio benchmark.
- Pixel3DMM's released `uv.ckpt` is now loadable and produces a 512x512 UV
  prior on an AST image. The `normals.ckpt`, full tracker preprocessing and a
  fair FLAME reconstruction benchmark remain unavailable.
- The AST-Face artifacts currently available to this branch are registered
  468-point meshes and detector tensors, not the original RGB images required
  by those official image models.

The official Pixel3DMM UV-prior smoke output is recorded in
`research-data/pixel3dmm-prior-smoke.json`; it is a prior-inference result, not
a reconstruction score. MICA's executed AST-Face ratio result is **12.94% MAPE** across all 97 frozen
five-photo sets (median 13.09%, p90 17.02%, prediction/reference correlation
0.638). This is an official-checkpoint reproduction with antelopev2 SCRFD
cropping and five neutral MICA meshes averaged vertex-wise; it is not a native
multi-view MICA model. Pixel3DMM's full reconstruction still cannot be
reproduced here because its normal checkpoint and tracker/FLAME workflow are
unavailable. Published NeRSemble
leaderboard values remain literature context, not a direct comparison to the
AST-Face result.

As an additional asset audit, the released RealDenseFace ViT-S predictor was
run on the near-frontal AST-Face image for each of 96 subjects with successful
inputs. Sampling its four UV coordinate/depth maps gives a raw endpoint-readout
MAPE of **30.182%** (median 29.688%, p90 39.902%, correlation 0.012). A
subject-held-out scalar multiplier reduces this to **4.412%** (median 3.765%,
p90 8.598%; paired bootstrap change **−25.770 percentage points**, 95% CI
[-27.088, -24.313]), demonstrating that the raw readout has a strong
population bias. A feature ridge head over the four dense endpoint coordinates,
depths and raw ratio reaches **3.707% MAPE** (median 2.715%, p90 7.554%), but
inner-fold selection chooses the maximum ridge penalty (100) in every outer
fold; this is evidence of a heavily regularized correction, not proof that the
dense prior recovers identity geometry.
This is **not** a RealDenseFace reconstruction benchmark: the licensed FLAME
shape model and Gauss--Newton fit were not run, and the scalar result is not
evidence of identity-specific geometry. The output is
`research-data/realdenseface-endpoint-benchmark.json`, produced by
`research/score_realdenseface_endpoint.py`.

As a small real-photo transfer diagnostic, the same four-endpoint readout was
run on the available neutral Multiface cohorts. Raw MAPE was 36.229% on the
three-subject holdout, 24.883% on the two-subject expansion, 4.715% on the
three-subject fresh-v1 cohort, and 25.681% on the two-subject fresh-v2 cohort.
Applying the scalar learned on AST-Face changed these to 5.045%, 3.704%,
22.241%, and 3.089%, respectively. This is an exploratory transfer result,
not evidence of generalization: the cohorts are tiny, the readout uses only
the frontal image and a center crop, and no FLAME fit or cross-domain
calibration was performed. The mixed result exposes domain shift rather than
hiding it.

### Ratio-aware endpoint ablation

I tested a direct endpoint-specific ridge head as an ablation against the
full-shape correction. It predicts the four nasal/inner-eye endpoint
coordinates from the aligned detector endpoint shape, with PCA and
standardization fitted inside each subject fold. Nested inner-fold selection
of the ridge penalty gave **3.706% held-out MAPE** for the nose-width / inner-
eye-width ratio, versus **17.550%** for the uncorrected endpoint readout (a
78.9% reduction; the paired subject-bootstrap 95% CI for the change is
[-14.853, -12.740] percentage points, with paired sign-flip p < 0.0001. The
existing full-shape correction is still slightly better
on this ratio at **3.590%**, so the endpoint-only head is a useful diagnostic,
not the final method. This result supports predicting geometry rather than
calibrating the final ratio scalar.

For the external dataset path, `research/prepare_nersemble_svfr_manifest.py`
now consumes the official NeRSemble image-key definitions and writes a stable
subject-level RGB manifest once the approved SVFR archive is present. The
current worktree has no `svfr/` archive, so the loader has been syntax-checked
against the expected missing-data failure rather than run on fabricated files.

## Separate five-photo ratio benchmark

The branch also contains a distinct five-photo experiment. It must not be
merged conceptually with the single-image AST-Face result above: the input is a
frozen five-photo manifest and the target is the nasal-width / inner-eye ratio,
not full single-image surface reconstruction. The official UVFaceFusion and
VGGTFace programs were executed on the same 97-subject, 485-image AST-Face
manifest with zero inference failures. On the 96-subject intersection with the
Face Studio replay, the measured mean absolute percentage errors were:

| Method | MAPE | Difference versus original Face Studio |
|---|---:|---:|
| Face Studio replay | 14.214% | reference |
| UVFaceFusion | 6.565% | −7.649 percentage points |
| VGGTFace | 27.343% | +13.129 percentage points |
| MICA + five-mesh mean | 12.937% | contextual only; 97 subjects versus 96 matched Face Studio subjects |
| UVFaceFusion + training-fold calibration | 3.211% | −11.003 percentage points |
| VGGTFace + training-fold calibration | 10.487% | −3.727 percentage points |

The raw UVFaceFusion gain was supported by a paired bootstrap interval of
[-9.13, -6.14] percentage points. The calibrated UVFaceFusion gain was
[-12.03, -9.95] points. The calibrated VGGTFace interval crossed zero
([-7.67, +1.34] points), so it is not a confirmed improvement. UVFaceFusion
runtime was 24.37 seconds per subject and VGGTFace runtime was 12.87 seconds
per subject in this audit. These numbers are stored in
`research-data/final-comparison-table.csv` and
`research-data/dense-benchmark/statistical-report.json`.

### Real-photo transfer and negative results

On the nine-subject Pan Shot real-photo transfer cohort, the original Face
Studio pipeline reached 16.338% MAPE. The set-invariant scan-supervised
endpoint correction reached 15.693%, but its reference-interval change was not
statistically confirmed. The pairwise yaw-ordered variant reached 15.233%
nominally, also without a confirmed interval-level improvement. Calibrated
UVFaceFusion transferred poorly at 22.789% MAPE. This is a useful negative
result: a correction that helps AST-Face does not automatically generalize to
real photographs.

The leave-one-cohort-out Multiface audit is more encouraging for the endpoint
head: pooled correction reduced raw UVFaceFusion error from 13.12% to 9.48%
on the current small scan cohort. Transfer remained mixed on independent
cohorts (14.78% on one 4DMaja case, 20.08% on two Stirling cases, and 55.23%
on four valid CaFCA pseudo-reference cases). These rows are scan-supervised
ratio transfer experiments, not evidence that a single photograph uniquely
determines hidden 3-D geometry.

The paper-ready five-photo method and its split protocol are documented in
[`PAPER_METHOD.md`](PAPER_METHOD.md), while the full corrected comparison is in
[`FINAL_COMPARISON.md`](FINAL_COMPARISON.md). The single-image shape correction
and the five-photo endpoint correction should be reported as two related but
separate studies.

As an additional topology-independent sanity check, the official UVFaceFusion
and VGGTFace meshes were compared with the original dense AST-Face OBJ
surfaces. After 12,000-point sampling, isotropic scale normalization and
trimmed rigid ICP, UVFaceFusion reached mean symmetric Chamfer L1 **0.613 mm**
(median 0.612, p90 0.696) and VGGTFace reached **1.818 mm** (median 1.853,
p90 1.986) across 97 subjects. These numbers are explicitly diagnostic: ICP
removes pose/scale ambiguity and can absorb some shape error, so they are not
claimed as formal dense-scan accuracy. The reproducible output is
`research-data/dense-benchmark/ast-surface-diagnostic.json`.

I also extracted synchronized tracked neutral surfaces for three real-photo
Multiface holdout subjects. Using the same ICP diagnostic in metric millimetres,
UVFaceFusion reached **27.807 mm** mean Chamfer L1 and VGGTFace **14.331 mm**.
This small pilot reverses the AST-Face ordering and is why the paper must report
domain transfer separately rather than treating rendered AST-Face results as
universal. It is not a powered significance test and remains an
ICP-normalized diagnostic; the output is
`research-data/dense-benchmark/multiface-surface-diagnostic.json`.

The same procedure now covers seven common real-photo Multiface rows across
the holdout, expansion and fresh-v1 cohorts. Pooled mean Chamfer L1 was
**27.972 mm** for UVFaceFusion and **14.645 mm** for VGGTFace; the paired
bootstrap interval for VGGTFace minus UVFaceFusion was [-13.907, -12.819] mm.
This is still an exploratory ICP-normalized pilot (and one fresh-v1 subject was
excluded for missing VGGTFace preprocessing), but it is stronger evidence of
domain shift than the original three-subject result. It does not replace a
formal scan benchmark with fixed metric registration.

## Hypotheses and ablations

| Hypothesis | Test | Outcome |
|---|---|---|
| Detector depth errors can be corrected by an identity prior | Landmark lift vs population mean vs learned shape head | Supported on AST-Face; learned head is best. |
| PCA projection alone is sufficient | PCA projection-only ablation | Rejected; 3.716 mm, worse than the mean prior. |
| Fixed per-vertex confidence improves dense fitting | Calibrated dense-cue fit from training-fold residuals | Rejected; 2.093 mm, worse than the mean prior. |
| Bootstrap uncertainty improves accuracy | Five-head bootstrap ensemble | Rejected for accuracy; 1.620 mm vs 1.616 mm. |
| Dense UV/depth cues can improve the final system | RealDenseFace predictor smoke test + dense-scan evaluation | Predictor inference is verified on GPU; official FLAME fitting and scan-backed evaluation remain unavailable because the licensed `flame2023.pkl` is absent. |

## Reproducibility settings

- Random seeds: deterministic fold/bootstrap seeds are encoded in the TypeScript
  benchmark; the paired confidence interval uses 2,000 resamples.
- Split: seven subject folds; all five detector images from one subject remain
  in the same fold.
- Test input: one fixed detector sample per held-out subject for the primary
  single-image benchmark.
- Shape model: up to 30 PCA components, learned only from training subjects.
- Ridge head: lambda 1, trained on all five detector samples from training
  subjects.
- Alignment: rigid similarity alignment using the named rigid MediaPipe
  landmarks before scoring.
- Metrics: mean aligned vertex error, symmetric 468-point Chamfer diagnostics,
  regional errors, and vertex-normal cosine similarity.
- Verification: `npm run typecheck` and `npm test -- --run` both pass; the full
  suite currently reports 127 files, 640 tests passed, and one skipped. The
  ratio benchmark is the additional executed research test and writes
  `research-data/single-image/ratio-benchmark.json`.

## Failure analysis and limitations

The raw landmark lift has its largest regional error in the lower face
(9.463 mm) and nose (6.324 mm). This is consistent with weak depth inference,
but the AST-Face detector tensors do not contain the original RGB evidence, so
we cannot yet determine whether the error comes from shading, crop, expression,
or the detector itself. The learned correction is trained on the same subject
population and therefore must be evaluated on a different real-photo/scan
cohort before it can be called generalizable. The 468-point Chamfer diagnostic
also cannot replace dense scan-to-mesh evaluation. No deployment claim is made.

## Proposed contribution

The paper should not claim novelty for “using a 3DMM”, “using normals”, or
“using a shape prior”; those are already published. The defensible contribution
is a **ratio-aware, uncertainty-weighted geometric correction layer for
landmark-based reconstruction**:

1. predict per-pixel normal/depth/UV evidence;
2. estimate confidence for each cue and each facial region;
3. fit the Face Studio mesh with landmark, silhouette, normal, depth and shape
   losses;
4. add an anatomical measurement loss for the target ratios, without allowing
   that loss to destroy the 3-D surface;
5. evaluate visible regions and hidden regions separately, with subject-held-out
   dense-scan metrics.

The learned shape correction above is the first executed component and an
ablation, not the final novelty. The next implementation is the image-cue
fitting stage. Its success criterion is improvement over the executed landmark
baseline **and** the PCA correction on a scan-backed test set, not merely a
better ratio on AST-Face.

## Required next experiment

Run the same frozen protocol on NoW and a real multi-view scan dataset (the
NeRSemble single-view benchmark is a suitable candidate if access is granted):

- baseline Face Studio landmark lift;
- PCA correction;
- silhouette-only fitting;
- normal/depth/UV fitting;
- full uncertainty-weighted method;
- MICA and Pixel3DMM where their official checkpoints can be executed.

Report aligned and metric errors separately, include nose/eye/jaw regional
errors, bootstrap confidence intervals, runtime, and failure cases. AST-Face
should remain the controlled ablation dataset, not the only evidence.

