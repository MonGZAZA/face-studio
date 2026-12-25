# Scan-supervised cross-view endpoint correction for accurate facial ratios

## Abstract

Monocular facial reconstruction can look plausible while producing inaccurate
anatomical measurements. This work studies that problem in Face Studio, with
the specific goal of improving metric ratios from a fixed set of ordinary face
images rather than optimizing visual appearance. We first quantify the bias of
the existing sparse landmark lift on AST-Face, then introduce a scan-supervised
cross-view endpoint correction layer. The layer uses residuals observed across
five views and predicts three-dimensional offsets for four measurement
endpoints (the two nasal wings and the two inner canthi) before ratios are
computed. All splits are subject-disjoint.

On the controlled AST-Face registered-mesh benchmark, a learned identity-shape
correction reduces mean vertex error from 5.214 mm to 1.616 mm (69.0%) and
pooled anatomical-ratio MAPE from 22.14% to 5.02% (77.3%). On the frozen
five-photo AST-Face ratio benchmark, raw UVFaceFusion obtains 6.565% MAPE and
training-fold calibration obtains 3.211%; the same calibration is not reliable
on the real-photo Pan Shot cohort. This domain-shift failure is retained as a
result, not hidden. The defensible contribution is therefore a reproducible
endpoint-level correction protocol and its transfer analysis, not a claim that
single-image geometry is uniquely recoverable or solved for arbitrary phones.

A later, independently selected local-shape plus tip-length composition was
also evaluated against scan references. On 96 controlled-render AST-Face
subjects it improved UVFaceFusion in whole 468-point error, 12-point nose
error, width/IOD MAPE, nose-length MAE and nasal-height MAE; paired
subject-bootstrap intervals excluded zero for all five outcomes. On 11
RealDenseFace validation scans, four geometry/length/height outcomes improved
against UVFaceFusion while ratio change remained uncertain. This validation
split has been reused extensively, so neither result supports a population-wide
or pristine-test state-of-the-art claim.

## 1. Problem and scope

Let five input images of one subject be (I_1,ldots,I_5). The system first
produces a 3-D estimate (X) and then reports an anatomical ratio

\[
 r(X)=\frac{\|A_R-A_L\|_2}{\|E_R-E_L\|_2},
\]

where (A_R,A_L) are the right and left nasal endpoints and (E_R,E_L) are
the right and left inner-eye endpoints. The research target is the error of
(r(X)) relative to scan-defined endpoints, not image similarity or visual
plausibility. A single image does not uniquely determine hidden geometry, so
visible-region accuracy, metric alignment, and transfer across capture domains
must be reported separately.

## 2. Baseline audit

Face Studio lifts sparse detector landmarks into a canonical 3-D face and
aligns the result with rigid facial landmarks. The dominant measured errors are
depth and identity-shape errors: on AST-Face the lower-face error is 9.463 mm
and the nose error is 6.324 mm, compared with 5.214 mm overall. These errors
are large enough to change ratios even when the rendered face appears stable.

The primary controlled protocol uses 98 registered subjects, five detector
samples per subject, and seven subject folds. Every image from one subject
remains in one fold. The primary single-image test uses one fixed detector
sample per held-out subject; the all-sample result is reported separately.

## 3. Proposed method

### 3.1 Identity-shape correction

Training subjects define a PCA identity space. For an observed landmark vector
(z), a ridge head predicts the subject-specific shape correction:

\[
 \hat{s}=\bar{s}+U\,\hat{c}(z), \qquad
 \hat{c}(z)=\arg\min_c\|Uc-(s-\bar{s})\|_2^2+\lambda\|c\|_2^2.
\]

The head is fit only on training subjects. PCA projection alone is retained as
an ablation; it is not assumed to help.

### 3.2 Cross-view endpoint correction

For each target endpoint (p\), project the current 3-D estimate into each
view and compute normalized detector-to-mesh residuals. The residuals are
pooled over the five images with a permutation-invariant summary (mean,
standard deviation, robust extrema, and view-dependent terms). A scan-supervised
ridge head predicts a 3-D endpoint offset:

\[
 \Delta p = f_\theta(\phi_p(I_{1:5},X)), \qquad
 p^*=p+\Delta p.
\]

The final ratio is calculated from the four corrected endpoints. A yaw-ordered
pairwise head is an ablation; it tests whether the result depends on an
arbitrary view order. This is endpoint correction, not a scalar multiplier on
the final ratio.

The reusable production-side implementation is provided in
`src/research/fivePhotoEndpointCorrection.ts`. Its feature extractor is
permutation-invariant by construction and its unit test checks both view-order
invariance and recovery of synthetic scan-supervised offsets. The reported
benchmark values still come from the independently audited Python scorer so
that the implementation addition does not silently change the frozen results.

## 4. Related work and positioning

MICA (ECCV 2022) uses identity-recognition features for metric face shape;
MoSAR (CVPR 2024) uses differentiable shading and intrinsic attributes;
Pixel3DMM (2025) predicts dense screen-space normals and UV coordinates before
FLAME fitting; FaceLift (ICCV 2025) hallucinates consistent side/back views and
reconstructs Gaussian splats; and RealDenseFace (2026) combines dense UV/depth
cues with fast 3DMM fitting. These methods establish strong reconstruction
priors, but they do not directly formulate scan-supervised correction of the
four anatomical ratio endpoints across a fixed five-view set.

The recent M3DFB benchmark (FG 2025) further argues that geometric error must
be decomposed into cropping, correspondence, alignment and scan-distance
stages. We follow that principle by separating fixed-frame Multiface results
from ICP-normalized diagnostics and by reporting endpoint and ratio errors in
addition to surface distances.

DF-MVR uses mask-guided deep fusion of three views and a BFM09 decoder. Its
official checkpoints were obtained for screening, but exact inference is not
reported here because the original loader requires POSIX `SharedArray`, a
separately licensed BFM09 asset and the private Pixel-Face layout. This is an
explicitly unexecuted baseline, not an estimated score; see
`docs/DF_MVR_REPRODUCTION_STATUS.md`.

OptiFaces (ICLR 2024 Tiny Paper) is a useful control because it shows that a
small dataset-specific identity-shape prior can be surprisingly strong on NoW.
It also reinforces why a population prior alone is not evidence of
subject-specific hidden geometry: it does not use the target image to observe
the person's actual endpoints.

The proposed contribution is consequently narrower and testable: endpoint
residual modeling, scan supervision, subject-held-out evaluation, and explicit
cross-domain failure analysis. It does not claim novelty for PCA, 3DMMs,
normals, or calibration in isolation.

## 5. Experiments

### 5.1 AST-Face registered geometry

| Method | Mean vertex error | Nose | Lower face |
|---|---:|---:|---:|
| Landmark lift | 5.214 mm | 6.324 mm | 9.463 mm |
| Population mean | 1.917 mm | 2.141 mm | 4.149 mm |
| Learned shape correction | **1.616 mm** | **1.827 mm** | **3.624 mm** |

The learned correction improves mean vertex error by 69.0%. Pooled ratio MAPE
changes from 22.14% to 5.02%.

On the same held-out samples, bidirectional Chamfer L1 decreases from
**4.395 mm** to **1.569 mm**, Chamfer L2 from **5.177 mm** to **1.887 mm**, and
mean vertex-normal similarity increases from **0.9564** to **0.9835**. Because
AST-Face supplies a registered 468-point mesh rather than a dense scan, these
surface values are landmark-mesh diagnostics rather than dense-surface claims.

In a ratio-specific ablation, an endpoint-only ridge head trained with nested
subject folds reduced the nose-width / inner-eye-width MAPE from 17.550% to
3.706% (78.9%). The full-shape correction achieved 3.590% on the same ratio,
so the endpoint head validates the mechanism but is not the final selected
model. The paired subject-bootstrap 95% interval for the endpoint change was
[-14.853, -12.740] percentage points; the paired sign-flip p-value was below
0.0001.

### 5.1.1 Exact-frame five-view shape correction

We additionally replayed the exact five-view detector predictions used by the
official dense-model ratio comparison, fused them through the current Face
Studio `fuseShape` path, and compared those outputs with the corresponding
registered 468-point reference meshes. One subject was excluded because one
of its five exact-frame detector calls failed, leaving 96 paired subjects.
Outer evaluation used seven subject folds. Shape rank and ridge strength were
selected only inside a five-fold inner subject split. The primary geometry
score used corresponding-vertex Euclidean error after one rigid alignment on
the NoW seven-point semantic set, preserving scale. No ICP or regional
alignment was used. This remains a registered-landmark-mesh evaluation, not a
dense physical scan benchmark.

| Metric | Raw five-view fusion | Nested shape correction |
|---|---:|---:|
| Mean corresponding-vertex error | 4.569 mm | **1.767 mm** |
| Nose-group vertex error | 2.646 mm | **1.776 mm** |
| Eye-group vertex error | 3.470 mm | **1.190 mm** |
| Lower-face-group vertex error | 7.670 mm | **2.575 mm** |
| Alar-width MAE | **1.646 mm** | 1.735 mm |
| Inner-eye-distance MAE | 4.405 mm | **0.713 mm** |
| Nose-length MAE | 4.458 mm | **1.052 mm** |
| Nasal-height MAE | 5.340 mm | **1.076 mm** |
| Ratio MAPE | 14.214% | **4.202%** |

The correction reduces whole-mesh error by 61.3% and nose-group error by
32.9%; paired subject-bootstrap intervals for candidate minus fusion are
[-2.927, -2.678] mm and [-0.969, -0.766] mm, respectively. The ratio result
beats raw UVFaceFusion (6.565%; paired delta -2.364 pp, 95% CI
[-3.176, -1.517]) but is worse than fold-calibrated UVFaceFusion (3.211%;
correction minus calibration +0.990 pp, 95% CI [+0.446, +1.541]). Crucially,
alar-width MAE increases by 0.089 mm. Most of the ratio gain comes from
correcting inner-eye distance, not nose width. This result motivates a
measurement-aware shape-loss ablation and prevents us from describing the
ratio gain alone as a fix for nose reconstruction.

The runner and per-subject predictions are in
`src/research/fiveViewMeshBenchmark.run.test.ts` and
`research-data/five-view-mesh-benchmark.json`.

#### Measurement-aware alar-width ablation

The full-shape correction lowered alar-width MAE by no amount; it instead
increased it slightly. We tested an explicit measurement head that predicts
3-D alar width from the full observed shape, with ridge strength chosen by
inner subject-disjoint folds. At inference, this head changed the two alar
vertices while preserving their center and axis. This is deliberately a
minimal measurement-aware intervention, not a smooth nasal surface model.

| Metric | Shape correction | Width head | Paired delta, 95% CI |
|---|---:|---:|---:|
| Mean vertex error | 1.7669 mm | 1.7669 mm | +0.00004 mm [−0.00005, +0.00015] |
| Nose-region error | 1.7765 mm | 1.7782 mm | +0.00175 mm [−0.00210, +0.00581] |
| Alar-width MAE | 1.7353 mm | 1.7907 mm | +0.0555 mm [−0.0313, +0.1419] |
| Nose-width / inner-eye ratio MAPE | 4.2019% | 4.3329% | +0.1310 pp [−0.0793, +0.3360] |

The point estimates are worse and all intervals cross zero, so this version of
explicit measurement supervision is rejected. The result suggests that an
isolated endpoint predictor does not reliably improve nasal geometry beyond
the global shape correction. A next test should constrain a smooth local nasal
surface patch and evaluate width, length, height, regional surface error, and
whole-face error together.

#### Smooth nasal blend

We next retained a smooth fraction of the raw fusion near the nose while
keeping the learned global correction outside that area. The fixed Gaussian
mask uses sigma 0.45 cm around the canonical nasal landmarks. At vertex i, the
prediction is `corrected_i + (1-alpha) * w_i * (raw_i - corrected_i)`. Inner
subject-held-out folds selected alpha from `{0, 0.25, 0.5, 0.75, 1}` by
minimizing nasal-region vertex error plus alar-width MAE; the outer test chose
alpha=0.75 for all 96 subjects.

| Metric | Global correction | Smooth blend | Paired delta, 95% CI |
|---|---:|---:|---:|
| Mean vertex error | 1.7669 mm | 1.7701 mm | +0.00317 mm [−0.00327, +0.00961] |
| Nose-region error | 1.7765 mm | 1.7997 mm | +0.02329 mm [−0.00037, +0.04566] |
| Alar-width MAE | 1.7353 mm | 1.6916 mm | −0.04371 mm [−0.10071, +0.01082] |
| Nose-length MAE | 1.0520 mm | 1.3346 mm | +0.2826 mm |
| Nasal-height MAE | 1.0764 mm | 1.6421 mm | +0.5657 mm |
| Ratio MAPE | 4.2019% | 4.0617% | −0.14020 pp [−0.28057, −0.00520] |

This is a small ratio gain against the global correction, but its width
interval crosses zero and length and height worsen. On the same 96 subjects it
beats raw UVFaceFusion ratio MAPE (6.565%; paired change −2.504 pp, 95% CI
[−3.307, −1.657]) and remains worse than fold-calibrated UVFaceFusion
(3.211%; +0.850 pp, 95% CI [+0.343, +1.365]). It is therefore an exploratory
trade-off rather than a complete nasal improvement or a state-of-the-art
result.

#### Matched dense-surface diagnostic against UVFaceFusion

We also compared the 96 exact-frame Face Studio meshes with the official
UVFaceFusion meshes against AST-Face's standardized dense OBJ surfaces. To
reduce sensitivity to mesh tessellation, all prediction and reference meshes
were sampled uniformly by triangle area (12,000 points per surface); three
independent samples were averaged per identity. Both methods received the
same isotropic scale normalization, trimmed rigid ICP and symmetric Chamfer
scoring.

| Method | Mean Chamfer L1 | Median | P90 | Mean Chamfer L2 |
|---|---:|---:|---:|---:|
| Raw Face Studio fusion | 0.2785 mm | 0.2789 mm | 0.3194 mm | 0.3917 mm |
| Face Studio + nested shape correction | **0.2212 mm** | **0.2183 mm** | **0.2684 mm** | **0.3220 mm** |
| UVFaceFusion | 0.2374 mm | 0.2284 mm | 0.2883 mm | 0.3263 mm |

The paired subject-bootstrap difference for correction minus UVFaceFusion was
−0.0162 mm (95% CI [−0.0290, −0.0036]). The result is small and remains an
ICP-based diagnostic, so it cannot establish superiority under a fixed metric
scan frame. It does show a repeat-sampling-stable advantage on this controlled
AST-Face comparison, while the same correction's 4.202% ratio MAPE remains
worse than UVFaceFusion's 3.211% fold-calibrated ratio. Thus joint geometry
and measurement superiority is still unproven. Reproduce with
`research/score_face_studio_dense_surface_ast.py --repeats 3 --samples 12000`;
the machine-readable results are in
`research-data/dense-benchmark/face-studio-matched-surface-diagnostic.json`.
The comparison plot is
`research-data/dense-benchmark/face-studio-matched-surface-diagnostic.png`.

#### Nested ratio-to-mesh fusion

To improve the nasal measurement while preserving the global mesh correction,
we cross-fitted a blend between the corrected-mesh ratio and a UVFaceFusion
ratio calibrated only on training identities. The blend was selected inside
each outer training fold; shape-model rank and ridge strength were reselected
inside the blend-validation folds. The selected ratio target was realized as
a Gaussian alar deformation with 0.15 cm spatial sigma, so the ratio remained
measured from the output mesh rather than being returned as a separate scalar.

| Metric | Global shape correction | Ratio-guided mesh | Paired change (95% CI) |
|---|---:|---:|---:|
| Mean vertex error | 1.7669 mm | **1.7665 mm** | −0.00035 mm [−0.00061, −0.00010] |
| Nose-region error | 1.7765 mm | **1.7629 mm** | −0.01356 mm [−0.02348, −0.00368] |
| Alar-width MAE | 1.7353 mm | **1.4110 mm** | −0.3243 mm [−0.5319, −0.1152] |
| Nose-length MAE | 1.0520 mm | 1.0520 mm | unchanged |
| Nasal-height MAE | 1.0764 mm | 1.0764 mm | unchanged |
| Ratio MAPE | 4.2019% | **3.2953%** | −0.9065 pp [−1.4156, −0.3923] |

The seven-fold UVFaceFusion-calibrated ratio baseline scored 3.2361%; the
hybrid-minus-baseline change was +0.0592 pp (95% CI [−0.0661, +0.1809]), so
ratio superiority is not established. Alpha was 0 for 41 identities and 0.25
for 55, meaning the hybrid relies mostly on UVFaceFusion's calibrated ratio
as guidance for a local deformation. Its three-repeat dense-surface Chamfer
L1 was 0.2211 mm versus 0.2369 mm for UVFaceFusion (paired difference
−0.01585 mm; 95% CI [−0.02873, −0.00327]) under the same ICP diagnostic.
This controlled hybrid has a useful geometry/measurement tradeoff, but it is
not a standalone ratio-model win and remains unvalidated on a larger external
scan cohort.

The 3dMDLab external pilot offers a separate but very small scan check: four
independent subjects and eight expression-specific references. UVFaceFusion
ratio MAPE is 9.20%; VGGTFace is 71.74%; UVFaceFusion's template prior alone is
4.09%. Because the template prior outperforms the predicted mesh ratio here,
and the sample has only four people, this is evidence of a difficult
generalization problem rather than proof that either model is generally more
accurate. Separately, M3DFB shows that crop, correspondence, alignment, and
distance estimator choices can alter face-mesh error and rankings; this is why
our registered AST vertex score and external scan-distance scores must remain
separate outcomes. [M3DFB](https://arxiv.org/abs/2505.18025).

### 5.2 Five-photo AST-Face ratio benchmark

| Method | MAPE | Difference vs Face Studio |
|---|---:|---:|
| Face Studio replay | 14.214% | reference |
| UVFaceFusion | 6.565% | −7.649 pp |
| VGGTFace | 27.343% | +13.129 pp |
| MICA, five-mesh mean | 12.937% | contextual |
| UVFaceFusion + fold calibration | **3.211%** | −11.003 pp |
| VGGTFace + fold calibration | 10.487% | −3.727 pp |

The UVFaceFusion raw and calibrated gains have paired bootstrap intervals that
exclude zero. The VGGTFace calibration interval crosses zero and is not treated
as a confirmed improvement.

### 5.3 External transfer

#### Independent registered-scan pilot: iBUG 3dMDLab

We ran Face Studio's pinned MediaPipe detector and two-view fusion on the same
eight photos used by the UVFaceFusion and VGGTFace runs. The reconstruction
path did not load scan geometry. Across four independent people (two
expression-specific scan references per person), the Face Studio scan-defined
alar-width / inner-canthal-distance ratio MAPE is 6.82%, compared with 9.20%
for UVFaceFusion and 71.74% for VGGTFace. The paired subject-bootstrap change
for Face Studio minus UVFaceFusion is −2.38 percentage points with 95% interval
[−4.93, +0.18], so the estimate is uncertain and does not establish a
generalization win.

A custom uniform-sampled local surface diagnostic reports 8.15% IWD for Face
Studio, 7.48% for UVFaceFusion, and 26.07% for VGGTFace. It samples 30,000
points on each prediction and scan surface and computes symmetric nearest
sample distance in a 2-IWD nasal mask. Alignment uses seven non-nasal eye,
mouth, and chin landmarks. Face Studio is worse than UVFaceFusion by +0.67
%IWD, with a four-subject paired bootstrap interval [+0.33, +1.18]. Baseline
landmarks are transferred through neutral templates, so the diagnostic is
custom and not the official ITWMM metric; it provides no evidence that Face
Studio has better mesh geometry. The independent cohort has only four people;
input photos are controlled 3dMD camera images, not ordinary phone captures.
The official ITWMM evaluator was not used because the predicted mesh
topologies are outside its supported representations. Full protocol details and artifacts are in
`docs/3DMDLAB_EXTERNAL_SCAN_RESULTS.md` and the referenced machine-readable
files.

On the held-out 11-subject RealDenseFace-Ava256 validation intersection, current
Face Studio obtains 15.09% ratio MAPE. An AST-Face-only geometry-selected shape
correction reduces this to 8.44%; selecting its rank and ridge strength for
ratio MAPE reduces it to 8.21%. UVFaceFusion is 7.82% and VGGTFace is 12.93%.
The ratio-selected result is statistically indistinguishable from UVFaceFusion
(paired +0.39 percentage points, 95% subject-bootstrap CI [−3.51, +5.16]) and
has slightly higher alar-width MAE (2.49 vs 2.37 mm). The ratio-oriented
selection changes the AST nested score only from 4.202% to 4.173%, so its
external 0.23-point gain over geometry selection is not strong evidence of
meaningful improvement. This transfer improves on uncorrected Face Studio,
but does not establish an advantage over the strongest baseline. Two of 13 subjects
are excluded from every method because Face Studio missed a profile view.
Reference endpoints come from registered FLAME meshes through a UV atlas, not
clinical annotations. Full details and artifacts are in
`docs/REALDENSEFACE_FACE_STUDIO_EXTERNAL.md`.

We additionally ran the same five-view Face Studio pipeline on the 243-subject
RealDenseFace training split and retained 232 identities with complete detector
coverage. A deterministic five-fold subject-held-out sweep selected ridge
calibration using five per-view ratios and normalized nasal length, height, and
depth (6.62% training MAPE), but this model reached 8.70% MAPE on the untouched
validation intersection. A scalar calibration scored 8.69%; the AST-Face
ratio-selected shape correction scored 8.21%, and an additional RealDenseFace
calibration of that correction scored 8.29%. UVFaceFusion scored 7.82%. This
negative transfer result shows that lower training-fold error from view and
component features did not improve the external comparison. The calibrators
only change the reported ratio; they do not improve mesh geometry. Details and
artifacts are in
`docs/REALDENSEFACE_FACE_STUDIO_EXTERNAL.md`.

As a secondary transfer pilot, we applied a frozen RealDenseFace component
ridge model to four 3dMDLab subjects. The model estimates the alar ratio from
Face Studio nose length, nasal height, and nose depth normalized by inner-eye
distance. A Gaussian endpoint warp then makes the mesh realize the predicted
ratio. The scan-defined ratio MAPE was 5.63%, compared with 6.82% for raw Face
Studio and 9.20% for UVFaceFusion. The paired difference from UVFaceFusion was
−3.58 percentage points (95% subject-bootstrap CI [−7.50, +0.22]), which
crosses zero. The custom local nasal surface metric was effectively unchanged
(8.154 vs 8.146 %IWD; paired CI [−0.022, +0.027]). The small cohort and
uncertain interval support further testing of component-conditioned ratio
correction, but do not establish better reconstruction or superiority over
UVFaceFusion. See `docs/3DMDLAB_EXTERNAL_SCAN_RESULTS.md`.

On nine Pan Shot subjects, Face Studio obtains 16.338% MAPE and the
set-invariant endpoint head obtains 15.693%; the interval crosses zero. AST-Face
calibration of UVFaceFusion transfers poorly (22.789%). On the seven-row
Multiface surface pilot, ICP-normalized mean Chamfer L1 is 27.972 mm for
UVFaceFusion and 14.645 mm for VGGTFace. This pilot is exploratory and is not a
fixed-frame scan benchmark.

The implemented cross-view endpoint head selected ridge penalty 10 by
subject-held-out AST validation, reaching **3.263% held-out MAPE**. Its refit
training error was 2.190% and is reported only as an in-sample diagnostic. On
external transfer, it reduced Pan Shot error from 27.913% to 22.872% and
fresh-v2 Multiface error from 8.643% to 3.375%, but increased Multiface
expansion error from 8.665% to 9.506%. The mixed transfer is a central result:
the endpoint formulation can correct systematic drift, but the current
features do not yet generalize across capture domains.

We also transferred the AST-Face whole-shape PCA/ridge correction directly to
two held-out Pan Shot phone cohorts. Rank, regularization and blend strength
were selected with AST subject folds only. The midpoint ratio MAPE worsened
from 15.36% to 26.39% on Pan Shot final (n=9), and from 13.23% to 23.43% on
the fresh cohort (n=6). The Pan Shot scan-reference intervals are wide: the
reference-interval-sampled correction-minus-raw intervals crossed zero on
both cohorts. This pilot rejects direct transfer of the AST shape correction
under the tested photo prior; it does not establish a population phone result.
The raw replay was reconstructed from stored landmarks because camera
transforms and sharpness values were not retained, with 1.30%/1.45% mean
absolute ratio parity differences from the stored app outputs. The protocol
and fidelity limit are in `docs/EXTERNAL_DATASET_AUDIT.md`.

Under a separate leave-one-cohort-out Multiface protocol, the set-invariant
head reduced pooled UVFaceFusion ratio MAPE from **13.115% to 9.479%**; the
paired bootstrap 95% interval for the change was **[-6.203, -1.032] percentage
points**. Because this estimate uses only nine subjects, it is reported as
supporting transfer evidence rather than a population-level claim.

The RealDenseFace-Ava256 endpoint reference initially used UV coordinates with
the wrong vertical origin. The corrected conversion `v' = 1 - v` restores
projected eye-above-nose ordering in all 65 selected views and reduces mean
2D distance to RTMPose endpoint proxies from 74.78 px to 23.83 px. Recomputed
UVFaceFusion MAPE is 7.545% on 13 subjects. A local image-patch endpoint
refiner reaches 7.374% under 13-subject leave-one-subject-out evaluation versus
12.810% for RTMPose, but the paired interval [-11.100,+1.145] percentage
points crosses zero. Versus raw UVFaceFusion, the patch is only 0.171 pp better
(95% interval [-3.381,+3.831]). It reaches 25.889% on Pan Shot, worse than Face
Studio's 16.338% baseline. A target-trained ridge reaches 6.107% (change
-1.438 pp versus raw; interval [-3.614,+1.055]), while few-shot adaptation
means remain near or above raw UVFaceFusion. No method improvement is established
on phone photos. Earlier moment alignment reaches 6.975% with a paired interval crossing zero; shrinkage and selective correction reach 7.794% and 9.202%; Huber and its nested blend do not beat ridge. See
`docs/REALDENSEFACE_ENDPOINT_MAPPING_AUDIT.md`.

We additionally evaluated a domain-distance gate that falls back to calibrated
UVFaceFusion when a real-photo feature vector is far from the training cohort.
Its threshold was selected by leave-one-subject-out validation on nine real
subjects, but it reached **21.359%** on Pan Shot, worse than the uncalibrated
Face Studio baseline (**16.338%**). This negative result rules out the gate as a
present solution and shows that feature-distance rejection alone does not
resolve domain shift.

### 5.3.1 Local nasal geometry plus calibrated nose-length composition

The earlier global scan-trained correction reduced nasal-height and ratio
error on AST-Face but worsened whole-mesh error. A nested train-only Gaussian
gate was therefore selected around the 12 nasal vertices, with a 0.02 mm
whole-error guard and a joint OOF objective over nose-12 geometry, width/IOD
ratio, alar width, nose length, nasal height and nose depth. Separately, a
five-fold OOF affine calibration predicted scan-derived 168-to-4 nose length
from the mapped UVFaceFusion mesh; a smooth tip-local displacement then made
the output mesh realize that length. Both components were selected on
RealDenseFace training identities and composed without tuning on AST.

| Metric (lower is better) | Composed method | UVFaceFusion | Face Studio |
|---|---:|---:|---:|
| Whole 468-point error | **4.376 mm** | 4.443 mm | 4.569 mm |
| 12-point nose error | 3.659 mm | 4.340 mm | **2.646 mm** |
| Width / IOD ratio MAPE | **3.971%** | 7.385% | 14.214% |
| Nose-length MAE | **2.740 mm** | 4.276 mm | 4.458 mm |
| Nasal-height MAE | **1.655 mm** | 5.406 mm | 5.340 mm |

On the 96 AST subjects, candidate-minus-UVFaceFusion paired bootstrap intervals
were [-0.095,-0.040] mm whole, [-0.839,-0.527] mm on nose-12, [-4.213,-2.580]
percentage points for ratio MAPE, [-2.050,-1.022] mm for nose-length MAE, and
[-4.221,-3.272] mm for nasal-height MAE. This is a five-metric controlled
render transfer gain against UVFaceFusion. Nose-12 error remains higher than
Face Studio's; AST views are rendered from the registered meshes.

On the 11 disjoint RealDenseFace validation scans, the composition scored
8.222 mm whole, 3.863 mm nose-12, 7.960% ratio MAPE, 1.146 mm nose-length MAE
and 0.923 mm nasal-height MAE. Against UVFaceFusion, paired intervals favored
the candidate for whole error ([-0.643,-0.468] mm), nose-12 ([-2.493,-1.517]
mm), nose length ([-9.109,-5.682] mm), and height ([-5.164,-1.891] mm); ratio
change was unresolved ([-3.133,+3.047] pp). Face Studio retained lower whole
error (7.598 mm). The validation split has extensive prior project use, so
these results are exploratory rather than final confirmation.

The composition exported 96 meshes and mesh-derived measurement records. It
introduced no degenerate triangles or extreme local area ratios compared with
the local-only mesh, but 15 orientation reversals remain. This is a promising
joint geometry-and-measurement result, not a universal or state-of-the-art
claim. Protocol, per-subject results and visualization are in
`docs/RESEARCH_SCORECARD.md` and
`research-data/dense-benchmark/composed-nasal-measurement-correction-ast-transfer.json`.

### 5.3.2 Two-view joint nasal correction transfer to 3dMDLab

As a separate transfer check, a rank-75, ridge-10 correction and broad local
alar gate (`sigma=0.60 IOD`) were selected using only two-view RealDenseFace
training folds. On four registered 3dMDLab subjects, ratio MAPE was 8.357%,
compared with 9.410% for mapped UVFaceFusion and 6.824% for Face Studio. The
candidate-minus-UV difference was -1.053 percentage points, but its paired
subject-bootstrap 95% interval [-4.713,+2.607] crossed zero and only two
subjects improved. Nasal surface error increased from 7.658 to 7.773% IWD
(delta +0.115, interval [+0.009,+0.221]); central-face surface changed from
18.921 to 18.974% IWD. Nose-length, nasal-height and tip-protrusion APE were
55.95%, 27.72% and 30.86%, respectively. The previous localized patch had
lower nose-surface error (7.937% IWD) and length error (34.32%) but a higher
ratio MAPE (9.178%). These points do not establish a universally best
candidate. They show that geometry and individual measurements can trade off,
and that the small four-person cohort is not enough to confirm the apparent
ratio gain. Full results are in `docs/RESEARCH_SCORECARD.md` and
`research-data/two-view-uvfacefusion-joint-nasal-measurement-3dmdlab-results.json`.

A follow-up cross-fitted width calibration on the localized patch reduced
width/IOD MAPE from 9.178% to 8.941% (difference -0.237 pp, 95% subject
bootstrap CI [-2.674,+2.199], two of four subjects improved). Nose surface
changed by only +0.0014% IWD (CI [-0.0036,+0.0063]) and nose length remained
34.32% IWD error. This retained the earlier length gain without a measurable
surface change, but did not show a reliable ratio gain or beat Face Studio's
6.824% ratio MAPE. It is a Pareto-preserving diagnostic, not a validated
improvement. Results and protocol are in `docs/RESEARCH_SCORECARD.md` and
`research-data/two-view-local-patch-width-calibration-3dmdlab-results.json`.

## 6. Ablations and negative results

* PCA projection alone is worse than the population mean (3.716 mm vs 1.917
  mm).
* Fixed per-vertex dense-cue confidence weighting is worse than the mean prior
  (2.093 mm).
* A bootstrap ensemble does not improve accuracy (1.620 mm vs 1.616 mm).
* The VGGTFace calibration is not statistically confirmed.
* AST-Face calibration does not automatically transfer to real photographs.
* A nested subject-held-out fusion using RealDenseFace dense-prior features and
  AST-Face scan ratios reached 3.444% MAPE, close to sparse fold calibration
  at 3.433%. This is an AST-Face result; it does not use the invalidated
  RealDenseFace-Ava256 scan-ratio references.
* Replacing RTMPose with the official SPIGA WFLW detector and triangulating its
  four endpoints directly gave **26.24%** MAPE on fresh-v2 and **25.54%** on
  expansion (two subjects per cohort). This detector-only alternative is not
  retained; its four-subject leave-one-cohort-out calibration is reported only
  as a small diagnostic.
* An RBF kernel-ridge identity head reached 1.6054 mm mean vertex error versus
  1.6077 mm for the linear head on all 490 detector samples. The 0.0023 mm
  difference was regionally inconsistent (nose and eyes worsened), so the
  nonlinear head is not retained as the proposed model. The paired
  subject-bootstrap 95% interval for RBF minus linear error was
  [-0.0062, +0.0017] mm and crossed zero.
* Centering the four endpoint residuals per view to remove common 2-D
  translation drift worsened Pan Shot transfer to **18.027%** MAPE, compared
  with **15.693%** for the selected set-invariant head. Translation removal is
  therefore not retained as part of the proposed method.
* A leakage-safe log-space blend of the endpoint and calibrated UV ratios
  selected weight 0.35 but reached **19.708%** Pan Shot MAPE, so the
  multiplicative blend is not retained.
* Quality-conditioned calibration reached **3.034%** AST MAPE but worsened
  Pan Shot to **25.999%** versus **22.789%** for the fixed scalar. Component-wise
  adaptation reached **20.328%** Pan Shot, still worse than the original
  Face Studio replay at **16.338%**. These transfer candidates are rejected.
* Corrected RealDenseFace target-trained ridge is 6.107% versus 7.545% raw, but
  its paired interval crosses zero; local patch is only 0.171 pp below raw.
  Neither transfers well enough to improve Pan Shot. Corrected moment alignment
  has a paired interval crossing zero; shrinkage/selective and Huber/blend do
  not beat raw UVFaceFusion or ridge.

These results rule out presenting uncertainty weighting, ensembling, or a
training-fold multiplier as the contribution by themselves.

## 7. Limitations and required validation

AST-Face uses registered 468-point meshes and detector samples, not dense
metric scans of real phone photographs. The Multiface result is a small
ICP-normalized diagnostic; ICP removes pose and scale and can absorb shape
error. NoW is the appropriate external single-image benchmark, but its images
and validation scans require registration, and its protocol is single-view
rather than five-view. A publication-grade claim still requires a larger
real-phone cohort with independently marked scan endpoints and fixed-frame
point-to-surface evaluation.

## 8. Reproducibility

The main entry points are:

* `src/research/singleImageBenchmark.run.test.ts`
* `src/research/singleImageRatio.run.test.ts`
* `research/run_dense_benchmark.py`
* `research/statistical_benchmark_report.py`
* `research/run_mica_multiface.py`
* `research/score_mica_ast.py`
* `research/score_multiface_dense_surface.py`
* `research/run_realdenseface_prior_smoke.py` (inference-only asset audit)
* `research/run_research_audit.ps1` (end-to-end experiment and test runner)
* `research/verify_research_deliverables.py` (artifact/content integrity check)

All reported values are generated artifacts under `research-data/`; no
unexecuted estimate is presented as a measured result. The integrity check
currently validates 12 required research artifacts, 25 comparison rows, the
required baseline and proposed-method rows, and explicit records for gated or
otherwise incomplete benchmarks. The latest audit run passed the research
tests, preparation tests, compilation checks, and artifact verifier.

## References

* [NoW benchmark](https://now.is.tue.mpg.de/)
* [MICA project](https://wojciechzielonka.com/mica/)
* [MoSAR, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Dib_MoSAR_Monocular_Semi-Supervised_Model_for_Avatar_Reconstruction_using_Differentiable_Shading_CVPR_2024_paper.pdf)
* [Pixel3DMM](https://simongiebenhain.github.io/pixel3dmm/static/Pixel3DMM.pdf)
* [M3DFB modular geometric evaluation](https://arxiv.org/abs/2505.18025)
* [MOCHI: registration-free multi-view dense face capture, CVPR 2026](https://arxiv.org/abs/2605.01450)
* [FaceLift, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Lyu_FaceLift_Learning_Generalizable_Single_Image_3D_Face_Reconstruction_from_Synthetic_ICCV_2025_paper.pdf)
* [RealDenseFace](https://arxiv.org/abs/2608.09238)
* [OptiFaces, ICLR 2024 Tiny Paper](https://openreview.net/pdf?id=KzNM3S3IDT)

#### Cross-fitted log-ratio stacker

As a follow-up, a log-ratio stacker was fitted only on inner cross-fitted shape and calibrated UV predictions inside each outer identity fold. Its ratio target was realized as a local alar deformation, and the reported ratio was recomputed from the output mesh. On the 96-subject AST-Face evaluation it achieved 3.2676% MAPE, compared with 3.2361% for seven-fold calibrated UVFaceFusion (paired difference +0.0315 percentage points; 95% CI [-0.1779, +0.2421]). The interval includes zero, so no ratio improvement is established. Mean corresponding-vertex error was 1.7665 mm and nose-region error 1.7622 mm. Its dense-surface Chamfer L1 was 0.2214 mm versus 0.2370 mm for UVFaceFusion (paired difference -0.01560 mm; 95% CI [-0.02861, -0.00286]) under scale-normalized rigid ICP. The non-stacked ratio-guided deformation remains slightly better on this diagnostic and alar-width MAE, so stacking has not improved the current Pareto point. All findings are controlled benchmark results, not evidence of general SOTA performance.

#### Spatial per-vertex shrinkage ablation on RealDenseFace

We also tested whether a single global blend was too coarse for scan-supervised mesh correction. From five-fold subject-held-out predictions on 232 RealDenseFace training identities, we estimated one correction blend coefficient per canonical vertex and selected shrinkage and adjacency smoothing using a second training-only split. The selected field used no smoothing. Its training cross-fitted mean vertex error was 3.472 mm versus 3.505 mm for the global-alpha control. On 11 held-out validation identities, the fixed-anchor symmetric surface error was 42.959 mm versus 43.027 mm for the global correction (paired difference -0.068 mm; 95% CI [-0.154, +0.014]). Ratio MAPE was 11.992% versus 11.752% (difference +0.240 percentage points; 95% CI [-1.003, +1.464]). UVFaceFusion reached 7.823% ratio MAPE on this cohort. We therefore find no reliable gain from spatial shrinkage and reject it as an improvement. The next hypothesis is to supply image-conditioned per-view and dense-prior confidence cues to the shape corrector, with strict subject-held-out selection.

#### View-omission uncertainty ablation

For each training and validation identity, we also formed five four-view meshes by omitting one input at a time. Each was rigidly aligned to the five-view output using seven semantic anchors; per-vertex standard deviation was supplied as an additional feature to a rank-50 shape corrector. Five-fold subject-held-out selection compared XYZ uncertainty and scalar magnitude with four ridge penalties. The selected magnitude model scored 3.776 mm cross-fitted training error, worse than the 3.512 mm coordinate-only control. On 11 untouched validation scans it reached 43.017 mm fixed-anchor symmetric surface error and 11.600% ratio MAPE, versus 43.027 mm and 11.752% for the control. Paired intervals crossed zero for both changes. UVFaceFusion remained at 7.823% ratio MAPE. We therefore reject view-omission instability as a useful correction cue under this protocol; the detailed ablation and limits are in `docs/REALDENSEFACE_VIEW_UNCERTAINTY_ABLATION.md`.

## Recent projected-vertex correction experiments and current research plan

The latest RealDenseFace experiments use the five-view or two-view Face Studio mesh and its projected-vertex image features to predict a scan-supervised mesh correction. Each released prediction is a PLY mesh; geometric measurements and ratios are recomputed from that exported mesh so the reported numbers describe the delivered geometry. The tested measurements include alar width / interocular distance (IWD), nose length, nasal height, tip projection, and nose-region and whole-face surface error. These remain distinct outcomes: one ratio cannot stand in for overall reconstruction quality.

With five views, the unregularized candidate had lower face-region surface error than UVFaceFusion on the 11-subject RealDenseFace validation cohort (13.649 vs 15.732 mm; paired 95% CI for candidate-minus-UV [-2.897,-1.249]) and lower than VGGTFace (17.073 mm; CI [-3.978,-2.842]). Its alar-width/IOD ratio MAPE was 9.724%, versus 7.823% for UVFaceFusion; this is a worse point estimate and does not establish a reliable ratio difference. Whole-scan error remained worse than Face Studio. Topology regularization prevented mesh flips but did not remove this whole-scan regression. A spatial gate retained a face-region improvement over both competitors but did not fix whole-scan error or ratio performance.

Two-view fine-tuning retained controlled-cohort gains for vertex mean error (4.209 vs 8.128 mm Face Studio), nose-length MAE (1.498 vs 4.049 mm), tip-projection MAE (5.821 vs 13.240 mm), and ratio MAPE (9.552 vs 15.087%). It regressed on alar-width MAE (3.600 vs 2.336 mm) and nasal-height MAE (3.693 vs 3.323 mm). For fixed pair 0/4, face-region surface error improved (13.993 vs 16.919 mm), while whole-scan error worsened (43.782 vs 42.676 mm; 8 of 11 subjects worse). The mesh had no degenerate faces, flips, or extreme-area triangles in this check.

The decisive limitation is external transfer. On the independent but very small four-person 3dMDLab pilot, the two-view candidate had lower alar ratio MAPE than Face Studio (5.817% vs 6.824%, uncertain paired interval) but worse nose surface error (8.259 vs 8.146 %IWD) and worse face surface error (24.596 vs 21.010 %IWD; all four subjects worse). It also had worse face-region surface error than UVFaceFusion (18.018 %IWD) and worse nose surface error (7.476 %IWD). A 2D-landmark-hull visibility support variant did not fix the geometry transfer. Camera/crop jitter augmentation degraded RealDenseFace validation and 3dMDLab transfer relative to the non-augmented two-view model and is rejected.

Accordingly, the current evidence supports a controlled-domain nose/ratio correction hypothesis, not a general model improvement or state-of-the-art claim. Next work should diagnose the scan registration, camera, crop, and view-count mismatch between RealDenseFace and 3dMDLab; obtain a larger legally accessible paired photo-and-dense-scan cohort; lock its identities before tuning; then compare the frozen pipeline against Face Studio, UVFaceFusion, and VGGTFace on the same inputs. Report whole-face and nose-region surface distances, explicit nose length/width/height/tip measurements, their dimensionless ratios, mesh validity, and paired subject-level uncertainty. Select any Pareto trade-off on development data only. Keep scan ground truth out of inference and output the PLY and mesh-derived measurements together.

## Surface-loss correction and ratio-fused hybrid

A surface-aware projected-vertex corrector was trained with registered scan-surface loss, edge regularization, and a triangle-area barrier. We rescored its exported meshes and Face Studio, UVFaceFusion, and VGGTFace predictions on the same 11 RealDenseFace validation scans with fixed four-anchor alignment and 20,000 area-weighted surface samples per mesh. The surface corrector scored 26.663 mm whole-surface mean error and 12.478 mm face-region error, versus 43.543 and 15.712 mm for UVFaceFusion. Paired subject-bootstrap differences (candidate minus UVFaceFusion) were -16.880 mm for whole surface (95% CI [-18.445,-15.016], 11/11 subjects better) and -3.235 mm for face region (CI [-3.864,-2.600], 11/11 better). It scored 9.478% alar-width/IOD MAPE versus 7.823% for UVFaceFusion (difference +1.656 percentage points, CI [-2.162,+6.450]); ratio superiority is not established. The candidate had no degenerate triangles, flips, or extreme triangle-area ratios.

A baseline-assisted hybrid retains that mesh and applies a local alar warp so its mesh-derived ratio equals UVFaceFusion's same-input ratio. The hybrid scored 26.296 mm whole-surface and 12.319 mm face-region error, compared with UVFaceFusion's 43.543 and 15.712 mm. Paired differences were -17.247 mm (95% CI [-18.865,-15.365]) and -3.394 mm (CI [-4.092,-2.735]). Its ratio MAPE is 7.823% by construction, equal to its ratio source; this is not an independent ratio improvement. No degenerate faces, orientation flips, or extreme area changes were detected. This is a promising controlled-data Pareto point, not a general or final-test win: these 11 validation subjects have been reused during model development.

A separately trained two-view variant from this projected-corrector family was evaluated on four 3dMDLab identities. It worsened nose-region error from 8.146 to 10.213 %IWD (all four subjects worse; 95% CI [+1.373,+2.603]) and face-region error from 21.010 to 22.593 %IWD (all four worse; CI [+0.800,+2.419]). Its ratio MAPE was 7.727% versus 6.824% for Face Studio. A transfer rerun of the five-view area-guard5 checkpoint using two 3dMDLab views per identity also worsened nose surface error (8.146 to 11.756 %IWD; all four worse), face surface error (21.010 to 22.971 %IWD; all four worse), and ratio MAPE (6.824% to 8.223%; three of four worse). The five-view model's two-view input mismatch and sparse parser-mask coverage limit interpretation, but the result agrees with the dedicated transfer. Neither this nor the ratio-fused hybrid supports general external improvement; see `docs/SURFACE_AWARE_AREA_GUARD5_3DMDLAB_RERUN.md`.

The official NeRSemble v2 single-view benchmark is the best newly verified external geometry route: 391 images from 20 identities are scored against held-out multiview-stereo point clouds, with posed and neutral tracks. Access is request-based and no archive is staged. It is suitable for a separate single-view frozen evaluation after access approval; it does not replace a five-view external test. PercHead (CVPR 2026) is a relevant perceptual reconstruction method, but its reported PSNR, SSIM, LPIPS, DreamSim and ArcFace results do not establish scan-surface or anatomical measurement accuracy. Avoid claims of general superiority until the mesh-plus-ratio hybrid is tested on a locked external scan cohort.

Reproduce the matched candidate comparison with `python research/compare_surface_aware_corrector_competitors.py` and the hybrid with `python research/experiment_surface_mesh_uv_ratio_hybrid.py`. PLYs and mesh-derived measurements are in `outputs/face-studio-native-scan-corrector/surface-aware-scan-loss-corrector/`; per-subject scores are in `research-data/surface-aware-corrector-competitor-surface-score.json` and `research-data/surface-mesh-uv-ratio-hybrid/results.json`.

### Nasal point-map supervision (development ablation)

We tested an additional smooth nasal-region weight over registered scan point maps and normals, centered using projected nasal vertices and scaled by projected interocular distance. The two-view corrector was initialized from the area-guard5 checkpoint. On the reused 11-subject RealDenseFace validation cohort, nose-length MAE decreased from 4.049 to 1.014 mm and tip-projection MAE from 13.240 to 7.650 mm. Nasal-height MAE increased from 3.323 to 3.716 mm and alar-width MAE from 2.336 to 3.776 mm. Face-region surface error decreased from 16.919 to 10.619 mm. Its alar-width/IOD ratio MAPE was 9.435%, compared with 7.823% for UVFaceFusion. Thus the result is mixed across nasal measurements and does not establish ratio superiority.

The initial checkpoint was transferred without tuning to four 3dMDLab identities. Relative to Face Studio, mean nose surface error increased by 2.072 percentage points of IWD (95% paired bootstrap CI [+1.340, +2.578], worse on 4/4 subjects) and face surface error increased by 5.185 pp (CI [+3.356, +7.856], worse 4/4). We then trained a dense-pointmap-only control from the same initialization, seed and settings. On RealDenseFace, the nasal-minus-control difference was +0.073 mm for nose-length MAE (CI [-0.042, +0.185]) and -0.180 mm for tip-projection MAE (CI [-0.415, +0.038]); both intervals cross zero. On the four-person 3dMDLab pilot, nose-length error improved but nasal-height, tip-protrusion and face-surface errors worsened. The ROI has not demonstrated a reliable nose-fidelity gain. Details and per-metric results: `docs/NASAL_POINTMAP_ABLATION.md`.

### PRDL-style image-plane nose supervision

We implemented a PRDL-style loss using FaRL CelebM nose masks and visible projected Face Studio nose triangles, with descriptors of minimum, mean and maximum distance to an 8×8 anchor grid normalized by IOD. Relative to the matched dense-pointmap-only control, weight 1.0 regressed whole-surface error (+10.370 mm, 95% paired CI [+8.403, +11.784]) and nose-length MAE (+2.026 mm, CI [+1.364, +2.690]). Weight 0.1 improved alar width and nasal-height MAE but regressed whole-surface error (+1.256 mm), face-region error (+0.671 mm) and nose-length MAE (+0.857 mm); its ratio-MAPE difference was inconclusive. At weight 0.01, whole-surface error still increased by +0.874 mm (CI [+0.751, +0.999]), nose-length MAE by +0.126 mm (CI [+0.048, +0.190]), and tip-projection MAE by +0.170 mm (CI [+0.112, +0.224]), despite smaller alar-width and height errors. Frozen four-person 3dMDLab transfer at weight 0.1 worsened nose-length and tip-protrusion errors relative to dense-only. None of the three weights demonstrates an overall accuracy improvement. See `docs/PRDL_NOSE_CONTOUR_ABLATION.md`.

### Released Pixel3DMM normal-prior diagnostic

We ran the official Pixel3DMM normal checkpoint on the exact RealDenseFace crops for the 232-subject training and 11-subject development-validation cohorts. The predictor received only RGB and an all-ones mask. Under a primary four-eye-anchor scan alignment, macro validation normal angular error was 39.27° (95% subject-bootstrap CI [34.59°, 44.59°], 55 valid views); the channel map was fitted on 16 training identities. A PnP-based frame conversion produced 35.29°, but the PnP rotations differed from scan-anchor/camera rotations by 18.76° on average, so this difference exposes unresolved pose mapping rather than a verified gain. A matched-resolution local DINOv2 normal decoder trained directly on RealDenseFace training scans scored 11.75° (CI [10.28°, 13.82°]); Pixel3DMM was worse on all 11 subjects, paired difference +27.52° (CI [+22.72°, +33.04°]). This is an in-domain diagnostic rather than a fair external ranking because the local decoder has direct scan-normal supervision. These are not reconstruction scores; the Pixel3DMM channel map uses training scan labels, and the validation cohort has already been reused during development. The cache, exact command, comparison, and limitations are documented in `docs/PIXEL3DMM_NORMALS_PILOT.md`.

In a separate scan-backed mesh refinement using the local generic-DINO normal predictor, final orientation projection kept all meshes valid and reduced face-region surface error by 1.966 mm (95% subject-bootstrap CI [-2.214, -1.720]) on the reused 11-subject validation cohort. Whole-scan error was unchanged (+0.010 mm, CI [-0.248, +0.263]). The mesh-derived nose-width/inner-eye ratio MAPE worsened from 15.087% for Face Studio to 22.151%, versus 7.823% for UVFaceFusion and 12.932% for VGGTFace. Alar-width, bridge-to-tip length and nasal-height MAEs also increased. Thus the lower normal-map angular error and better face-region surface score did not translate into accurate nasal measurements. This exploratory variant is rejected as a joint mesh-and-ratio improvement; results and exact configuration are in `docs/RESEARCH_COMPLETION_AUDIT.md`.
### Counterfactual regional visibility utility and frozen ratio readout

The final research candidate uses controlled five-photo replacements to learn
which candidate is geometrically useful for each anatomical region. A detector-
only visibility/occlusion representation ranks candidate meshes independently
for the nose, mouth and jaw; the eye region remains the baseline because all
locked eye-utility predictors regressed validation. The selected regional
displacements are blended with soft anatomical masks (0.5 inner-eye-distance
radius, strength 1.0), with all choices and mask parameters selected on grouped
training identities only. A separate log-ratio offset is fit on the same
training identities and reported as calibration, not as the novelty claim.

On the locked RealDenseFace counterfactual validation split, the uncorrected
counterfactual baseline scored 7.176% ratio MAPE, the regional utility blend
6.960% (−0.216 pp), and the blend plus frozen calibration 6.735% (−0.441 pp
versus baseline; −0.225 pp versus the blend). The first external ratio-transfer
check contains eight Multiface identities with input-exclusive triangulated
references, not registered dense scans: 12.516% baseline, 11.317% regional
blend, and 10.458% calibrated blend. The fresh-v1 pair remains a failure case
(20.396% baseline, 21.978% blend, 23.071% calibrated), so these results do not
support a universal accuracy claim. The uncertainty penalty, OOD fallback and
direct ratio-error selector were all executed as negative controls and are not
retained. Machine-readable results are in
`research-data/realdenseface-calibrated-visibility-blend.json` and the external
comparison is kept separate in `research-data/final-comparison-table.json`.
