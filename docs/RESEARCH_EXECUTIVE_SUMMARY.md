# Face Studio research: executed evidence and defensible claim

Paper-style draft: [`RESEARCH_PAPER_DRAFT.md`](RESEARCH_PAPER_DRAFT.md).
Requirement audit: [`RESEARCH_COMPLETION_AUDIT.md`](RESEARCH_COMPLETION_AUDIT.md).

## Research question

Can a facial reconstruction system recover more accurate geometry and
anatomical ratios from one or five ordinary images by learning the systematic
error of sparse landmark lifting and by using scan-supervised, cross-view
endpoint correction?

The project optimizes geometric fidelity, not visual plausibility. A ratio that
looks stable is not accepted as evidence unless it is compared with a held-out
registered mesh or scan-defined reference.

## Latest multi-metric result: frozen composed nasal correction

The current strongest research candidate composes a nested train-selected
local dense-shape correction with an independently scan-calibrated,
tip-local nose-length correction. On 96 AST-Face controlled renders and
registered meshes, it improves UVFaceFusion in whole 468-point error (4.376 vs
4.443 mm), 12-point nose error (3.659 vs 4.340 mm), width/IOD ratio MAPE
(3.971 vs 7.385%), nose-length MAE (2.740 vs 4.276 mm), and nasal-height MAE
(1.655 vs 5.406 mm); all five paired subject-bootstrap intervals exclude zero.
The fixed meshes also export all mesh-derived measurements.

On the 11 disjoint RealDenseFace registered-scan validation identities, four
outcomes improve against UVFaceFusion: whole error by 0.556 mm, nose-12 error
by 1.988 mm, nose length by 7.502 mm, and nasal height by 3.464 mm. Width/IOD
ratio change is unresolved. This internal validation cohort has been reused
throughout earlier project research, and AST uses controlled renders rather
than ordinary photos. Face Studio also retains better whole-mesh error than
the composition on the RealDenseFace validation split. This is a promising
candidate over UVFaceFusion under the tested protocols, not a general
state-of-the-art claim. The later VGGTFace ratio-calibration rerun completed
all 232 scan-target-matched training identities. On the reused 11-person
validation split, VGGTFace had the lowest calibrated width/IOD ratio MAPE
(6.675%, versus UVFaceFusion 7.051% and Face Studio 8.654%), while its
whole-mesh and nose errors remained higher than Face Studio. This is a
ratio-only result, not a geometry win; see the completed-run evidence near the
end of [`RESEARCH_COMPLETION_AUDIT.md`](RESEARCH_COMPLETION_AUDIT.md).

### Follow-up: endpoint-constrained alar ratio warp

A train-selected Gaussian RBF warp changes the alar-width/IOD ratio while
pinning the inner canthi, subnasale, nose tip, and nasal-height endpoint.
Numerical ratio ties across spatial scales are now treated within a fixed
1e-6-percentage-point tolerance; the least-displacing scale, 0.15 IOD, is
selected. On the reused 11-person RealDenseFace scan validation, ratio MAPE
was 7.331% vs 7.823% for UVFaceFusion (paired delta -0.492 percentage points,
95% CI [-3.068,+1.961], exact sign-flip p=0.729). Nose length and nasal height
MAE were preserved relative to the starting mesh. On 96 AST-Face
controlled-render subjects, the constrained warp reduced whole and 12-point
nose error slightly relative to the previous Gaussian warp (-0.0025 and
-0.0257 mm), but still had higher whole and nose error than Face Studio
(+0.0049 and +0.2910 mm). It improves the previous ratio warp's geometry
slightly, not the model's overall standing. Details, commands, and PLYs are
in `docs/SKULLPTOR_REALDENSEFACE_RESEARCH.md`,
`research-data/skullptor-normal-estimator/endpoint-constrained-alar-warp.json`,
and `research-data/dense-benchmark/ast-endpoint-constrained-alar-warp.json`.

## Methods actually evaluated

### Single-image shape correction

Face Studio's landmark lift is aligned to a canonical face. A subject-held-out
PCA identity space is built from the training subjects, and a ridge head maps
the observed landmark shape to the true identity shape. All five detector
samples from a subject remain in the same fold.

### Five-photo endpoint correction

The multi-view pipeline computes cross-view residual features for the four
ratio endpoints (two nasal wings and two inner canthi). A scan-supervised ridge
head predicts endpoint offsets. The primary head is permutation-invariant over
the five views; a yaw-ordered pairwise head is an ablation.

### Published-model baselines

The official UVFaceFusion, VGGTFace and MICA checkpoints were run where the
required assets were available. MICA was adapted by averaging five neutral
single-image meshes; it is not a native multi-view model.

The released RealDenseFace ViT-S dense prior was also audited at the four
measurement endpoints. Its raw readout was 30.182% MAPE; a subject-held-out
scalar calibration reached 4.412%, and a heavily regularized endpoint-feature
head reached 3.707%. Because the official FLAME fit was not run and all folds
selected the maximum ridge penalty, these are cue-level diagnostics rather
than RealDenseFace reconstruction results.

The official Pixel3DMM UV checkpoint was also loaded successfully and produced
a 512x512 dense UV-coordinate map on an AST-Face input. This establishes a
reproducible prior-inference path, but not a Pixel3DMM reconstruction result:
the full tracker requires its own preprocessing, camera fitting and FLAME
workflow, which were not run here.

The freshly generated UV field was then compared with the field staged by the
frozen UVFaceFusion benchmark for the identical AST image. After converting
Pixel3DMM from [-1, 1] to [0, 1], the mean absolute difference was **0.00927**
and the flattened correlation was **0.9972**. This verifies that the dense
benchmark is using the official Pixel3DMM UV prior, rather than an undocumented
replacement.

The official Pixel3DMM normal checkpoint was subsequently downloaded and its
SHA-256 verified against the published hash. On the same 512 x 512 benchmark
crop, it produced a 3-channel normal map. This is a predictor smoke test only:
it does not establish that normals improve a mesh or any nose measurement, and
it does not reproduce FLAME fitting/tracking. The experiment and artifacts are
documented in `docs/PIXEL3DMM_NORMALS_PILOT.md`.

The live NeRSemble single-view benchmark currently lists RealDenseFace at
1.610 mm Chamfer L1 and Pixel3DMM at 1.659 mm. These are credible external
reference points but cannot be compared directly with our AST-Face and
four-subject 3dMDLab results. NeRSemble's global score also does not isolate
the nose, so the nose-specific protocol should add a fixed nasal ROI score
under the same global alignment. The source comparison and metric proposal are
in `docs/NERSEMBLE_AND_NOSE_EVALUATION_RESEARCH.md`.

An attempted direct UV-to-endpoint inversion against AST landmarks produced a
39.60 px mean 2-D error. This is not interpreted as Pixel3DMM failure: the
FLAME UV anchors and AST's registered 468-point topology are not directly
registered, so the diagnostic is excluded from the accuracy tables.

As a direct information-fusion ablation, the sparse frontal landmark ratio was
combined with RealDenseFace endpoint coordinates in a nested subject-held-out
ridge model. On 96 common AST-Face subjects, sparse fold calibration reached
**3.433%** MAPE, dense-feature correction reached **3.707%**, and the combined
model reached **3.444%**. The combined prior therefore did **not** improve over
the sparse correction; dense coordinates are not automatically complementary
when sampled without the official FLAME fit.

The official SPIGA WFLW 98-point detector was also run on the same two
annotated Multiface cohorts. Direct five-view triangulation produced **26.24%**
MAPE on fresh-v2 and **25.54%** on expansion (two subjects per cohort). A
leave-one-cohort-out scalar correction reduced these to **3.410%** and
**1.877%**, respectively, but this is only four real subjects and is not used
as the main result. Detector substitution alone therefore does not solve the
geometric problem.

Finally, an RBF kernel-ridge map was tested as a nonlinear replacement for the
linear PCA/ridge identity head. Under the identical 490-sample, seven-subject
protocol, linear correction reached **1.6077 mm** mean vertex error and the RBF
model reached **1.6054 mm**. The RBF model improved lower-face error by only
0.0080 mm while worsening nose and eye error, so the gain is too small and
regionally inconsistent to justify replacing the linear head. The paired
subject-bootstrap 95% interval for RBF minus linear mean error was
**[-0.0062, +0.0017] mm**, crossing zero.

As an additional domain-shift ablation, the endpoint residuals were centered
by the mean of the four measured endpoints in each view before pooling, and
the predicted 3-D offsets were centered by their endpoint centroid. This
translation-invariant nuisance normalization performed worse than the
selected set-invariant head on Pan Shot: **18.027%** versus **15.693%** MAPE.
It is retained as a negative result rather than folded into the proposed
method.

A multiplicative/log-space blend of the endpoint ratio and calibrated UV ratio
was also tested with the same leave-one-real-subject-out weight selection. It
selected endpoint weight 0.35 but reached **19.708%** Pan Shot MAPE, slightly
worse than the arithmetic blend (**19.585%**) and worse than the endpoint head
alone (**15.693%**). It is rejected.

Two additional transfer candidates were also closed out. A quality-conditioned
calibration model reached **3.034%** MAPE on the AST development split versus
**3.162%** for the fixed scalar, but transferred worse on Multiface expansion
(**1.743%** versus **2.173%**) and Pan Shot (**25.999%** versus **22.789%**).
Component-wise adaptation selected a real-domain weight of 0.0625 and reached
**20.328%** on Pan Shot, better than calibrated UVFaceFusion but worse than the
original Face Studio replay (**16.338%**). Neither is promoted to the proposed
method; both show that a small in-domain development gain does not establish
cross-domain anatomical accuracy.

On the available real-photo Multiface transfer cohorts, the same readout gave
raw MAPE values of 36.229% (holdout, n=3), 24.883% (expansion, n=2), 4.715%
(fresh-v1, n=3), and 25.681% (fresh-v2, n=2). Reusing the AST scalar calibration
gave 5.045%, 3.704%, 22.241%, and 3.089%. Because this transfer is small and
mixed, it is evidence of domain shift and a motivation for cross-view,
scan-supervised calibration—not a claim that the scalar correction is robust.

The RealDenseFace-Ava256 pilot required a UV-origin correction. The initial
transfer placed eye endpoints below the alar endpoints in all 65 views. Using
`v' = 1 - v` restores their order and lowers mean distance to RTMPose endpoint
proxies from 74.78 px to 23.83 px. Recomputed UVFaceFusion MAPE is 7.545%; a
target-trained ridge reaches 6.107% with a paired interval crossing zero. The
local-patch refiner is 7.374%, only 0.171 pp below UVFaceFusion with a wide
interval crossing zero. A fixed 50/50 log-space fusion reaches 6.592% (0.953 pp
below UVFaceFusion, paired interval [-3.068, +1.368]), but reaches 26.465% on
Pan Shot, worse than Face Studio at 16.338%.
Few-shot adaptation does not beat raw UVFaceFusion consistently. Corrected
moment alignment reaches 6.975% with a paired interval crossing zero;
shrinkage/selective reach 7.794%/9.202%, and Huber/blend do not beat ridge. See
`docs/REALDENSEFACE_ENDPOINT_MAPPING_AUDIT.md`.

On the 243-subject training split, the transferred eye-above-alar order passes
all 1,215 views. Across all five photos, RTMPose-proxy endpoint distance
averages 23.78 px; proxy-width MAPE is 11.68% for the alar pair and 26.69% for
the inner-eye pair. Inner-eye proxy error reaches 54.58% at +50 degrees, where
the far eye is often occluded. This supports gross alignment but leaves exact
anatomical correspondence unconfirmed.

A further frozen test downweighted the two nose-wing landmarks based only on
AST-Face folds. It reduced error on Pan Shot final (n=9) by 0.346 pp, but
increased error on the disjoint fresh Pan Shot set (n=6) by 0.677 pp. Across
all 15 phone-photo subjects, the change was +0.063 pp (95% paired interval
[-0.430, +0.585]). It therefore does not establish a transferable improvement.
See `docs/REGIONAL_LANDMARK_WEIGHT_AUDIT.md`.

## Measured results

### AST-Face single-image geometry

AST-Face provides 98 registered 468-point meshes and five detector renders per
subject. Seven subject folds were used.

| Method | Mean vertex error | Nose error | Lower-face error |
|---|---:|---:|---:|
| Landmark lift | 5.214 mm | 6.324 mm | 9.463 mm |
| Population mean | 1.917 mm | 2.141 mm | 4.149 mm |
| Learned shape correction | **1.616 mm** | **1.827 mm** | **3.624 mm** |

The learned correction reduced mean vertex error by **69.0%**. Across all 490
detector samples, pooled anatomical-ratio MAPE changed from **22.14% to 5.02%**
(77.3% reduction). These are controlled registered-mesh results, not dense
scan claims.

The same held-out run also reduced bidirectional Chamfer L1 from **4.395 mm**
to **1.569 mm** (64.3% reduction), Chamfer L2 from **5.177 mm** to
**1.887 mm** (63.6%), and increased mean vertex-normal similarity from
**0.9564** to **0.9835**. These surface diagnostics use the registered
468-point landmark mesh and should not be interpreted as dense-scan accuracy.

As a ratio-specific ablation, a direct endpoint ridge head reached **3.706%**
subject-held-out MAPE for the nose-width / inner-eye-width ratio, down from
**17.550%** for the uncorrected endpoint readout. The full-shape correction
remains slightly better at **3.590%**, so direct endpoint prediction supports
the geometric mechanism but is not the final selected model. The endpoint
change had a subject-bootstrap 95% interval of **[-14.853, -12.740]** points
and paired sign-flip p < 0.0001.

### Frozen five-photo AST-Face benchmark

The same 97-subject, 485-image manifest was supplied to every official model.
The Face Studio replay completed 96 matched subjects because one image was not
detected in the replay.

| Method | MAPE | Difference vs Face Studio |
|---|---:|---:|
| Face Studio replay | 14.214% | reference |
| UVFaceFusion | 6.565% | −7.649 pp |
| VGGTFace | 27.343% | +13.129 pp |
| MICA + five-mesh mean | 12.937% | contextual; 97 subjects |
| UVFaceFusion + fold calibration | **3.211%** | −11.003 pp |
| VGGTFace + fold calibration | 10.487% | −3.727 pp, interval crosses zero |

UVFaceFusion's raw and calibrated improvements were supported by paired
bootstrap intervals. The calibrated VGGTFace improvement was not statistically
confirmed.

An app-computable alternative now extracts 8x8 nose and eye patches directly
from the five captured photos and predicts a log-ratio correction. On 94
complete AST-Face subjects it reached **3.80% nested subject-held-out MAPE**
(3.74% under an alternate fold seed), versus **6.56% UVFaceFusion** on the
same 94 subjects. The paired improvement was 2.76 percentage points
(95% subject-bootstrap interval 1.93 to 3.57). The AST-trained correction
degraded Pan Shot fresh and Multiface holdout, so a feature-support gate
abstains on those observed cohorts. Browser support checks also rejected all
38 Pan Shot, Multiface, RealDenseFace, Stirling, CaFCA and 4DMaja captures
replayed so far. Accuracy was scored on 23 of those out-of-domain captures;
the remaining 15 have support-distance checks only. They remain small
transfer pilots, and the candidate is still research-only. Full results are in
[`FINAL_COMPARISON.md`](FINAL_COMPARISON.md).

A combined AST-Face and 235-subject RealDenseFace studio expert reached
**8.75%** on the separate 11-subject RealDenseFace validation set, versus
11.14% raw Face Studio and 8.04% UVFaceFusion. Its difference from UVFaceFusion
was not statistically confirmed. A browser expert bank now selects between
the AST expert, studio expert, and phone intercept using capture probability
and feature support. It improved three small Multiface groups and abstained
on the fourth; the phone branch still needs an independent cohort check.

Same-image hash-verified comparisons with official UVFaceFusion meshes show
the held-out AST expert at 3.80% versus 6.56% UVFaceFusion (paired 95% CI
for the difference: -3.58 to -1.93 percentage points). The cross-capture
phone strategy reached 11.36% pooled Pan Shot error versus 26.53% UVFaceFusion
on the same subjects. The RealDenseFace expert was close to UVFaceFusion but
not significantly better (8.75% vs 8.04%, 11 subjects). Full comparisons are
in [`FINAL_COMPARISON.md`](FINAL_COMPARISON.md).

### Real-photo transfer

On the nine-subject Pan Shot cohort, original Face Studio reached **16.338%**
MAPE. The set-invariant endpoint head reached **15.693%**, but its confidence
interval crossed zero. Calibrated UVFaceFusion transferred poorly at **22.789%**.
This rejects the claim that AST-Face calibration automatically generalizes to
real photographs.

The executable cross-view endpoint head selected ridge penalty 10 by
subject-held-out AST validation, giving **3.263% held-out MAPE**. Its 2.190%
refit error is only an in-sample diagnostic. On transfer, it changed Pan Shot
from 27.913% to 22.872%, improved the two-subject Multiface fresh-v2 subset
from 8.643% to 3.375%, but worsened the two-subject expansion subset from
8.665% to 9.506%. This supports the endpoint-correction hypothesis while
showing that the current feature head is not domain-robust.

In a separate leave-one-cohort-out Multiface test, the set-invariant endpoint
head reduced pooled UVFaceFusion MAPE from **13.115% to 9.479%** (paired
bootstrap 95% interval for the change: **[-6.203, -1.032] percentage points**).
This is encouraging cross-cohort evidence, but the cohort contains only nine
subjects and is not population-level validation.

A domain-distance gate was also tested: use the endpoint head only when a new
feature vector is close to the real-photo training cohort, otherwise fall back
to calibrated UVFaceFusion. The threshold was selected by leave-one-subject-out
validation on the nine real training subjects. It produced **21.359%** MAPE on
Pan Shot, which is worse than the uncalibrated Face Studio baseline (**16.338%**)
and therefore is retained as a negative result. Domain gating is not yet a
solution to real-photo generalization.

### Real-photo surface pilot

Tracked neutral meshes were extracted for seven common Multiface rows. Each
official mesh was scale-normalized and scored after trimmed rigid ICP. This is
an exploratory diagnostic, not a formal fixed-frame scan metric.

| Method | Mean Chamfer L1 | Subjects |
|---|---:|---:|
| UVFaceFusion | 27.972 mm | 7 |
| VGGTFace | 14.645 mm | 7 |

The ordering reverses the AST-Face result, demonstrating domain shift. The
bootstrap interval for VGGTFace minus UVFaceFusion was [-13.907, -12.819] mm,
but the sample is too small and ICP-normalized for a population claim.

I also ran a stricter fixed-frame UVFaceFusion diagnostic using only the
official Multiface camera matrices and dense correspondences, with no post-hoc
ICP or scale normalization. Seven rows were valid across holdout, expansion
and fresh-v1; pooled mean Chamfer L1 was **13.537 mm** (median 13.089 mm, p90
15.850 mm). Fresh-v2 lacked enough non-target correspondences for registration.
This reduces alignment-induced optimism but remains a small diagnostic rather
than a publication-level scan benchmark.

A new matched AST-Face comparison puts Face Studio's raw and corrected meshes
beside UVFaceFusion on the same 96 dense standardized OBJ surfaces. All meshes
use uniform triangle-area sampling and the same scale-normalized trimmed ICP
Chamfer protocol, averaged across three sampling seeds. Corrected Face Studio
scores **0.2212 mm** mean Chamfer L1 versus **0.2374 mm** for UVFaceFusion; the
paired 95% subject-bootstrap interval for the difference is
**[-0.0290, -0.0036] mm**. This is a modest repeat-sampling-stable geometry
signal, but it is still ICP-normalized and cannot establish a universal
ranking. The matching ratio result remains **4.202%** versus **3.211%** for
fold-calibrated UVFaceFusion, so a joint geometry-and-measurement win is not
established. See `docs/DENSE_FACE_BENCHMARK.md` and the plot at
`research-data/dense-benchmark/face-studio-matched-surface-diagnostic.png`.

A nested ratio-to-mesh fusion ablation now uses the calibrated UVFaceFusion
ratio to guide a local 0.15 cm Gaussian alar deformation of Face Studio's
shape-corrected mesh. This makes the ratio remain a measurement of the output
mesh. On the same 96 subjects it reached **3.295%** ratio MAPE, **1.411 mm**
alar-width MAE, **1.767 mm** corresponding-vertex error and **0.2211 mm**
dense-surface Chamfer L1. It improved alar-width MAE by **0.324 mm** and ratio
MAPE by **0.907 points** against the unadjusted shape correction. Against the
seven-fold calibrated UVFaceFusion ratio (3.236%), its difference was +0.059
points with an interval crossing zero. This hybrid nearly matches the strong
ratio baseline while retaining the surface advantage, but does not beat that
ratio baseline; external scan validation remains outstanding. Full details
are in the paper draft and machine-readable benchmark artifacts.

## What is supported

1. Face Studio's sparse landmark lift has a large, learnable identity/depth
   bias on AST-Face.
2. A subject-held-out shape correction improves both registered geometry and
   the ratios reported by the application on that controlled cohort.
3. UVFaceFusion is the strongest raw ratio baseline on the frozen AST-Face
   render benchmark.
4. Training-fold calibration materially improves UVFaceFusion on AST-Face but
   fails to transfer reliably to Pan Shot.
5. Full-surface and ratio rankings can disagree across domains.
6. The nested AST shape correction has a small geometry advantage over raw
   UVFaceFusion in one same-input, ICP-normalized dense-surface diagnostic,
   while still trailing its fold-calibrated ratio result.
7. A nested local alar adjustment can bring the shape-corrected mesh to
   statistically comparable ratio accuracy while maintaining its AST-Face
   dense-surface advantage; it has not yet shown external scan generalization.

## What is not supported

- A claim that the learned AST correction is accurate on arbitrary phone
  photographs.
- A claim that confidence weighting automatically improves dense fitting; the
  executed synthetic ablation was negative.
- A claim that axis-specific RTMPose uncertainty improves five-view ratio
  reconstruction: its AST-Face held-out gain was only 0.017 percentage points,
  and Pan Shot was 0.046 points worse than isotropic weighting. Details are in
  `docs/ANISOTROPIC_UNCERTAINTY_ABLATION.md`.
- A claim that learning per-view endpoint error improves ratio accuracy:
  learned uncertainty reached 8.346% AST-Face held-out MAPE and 25.126% after
  AST calibration on Pan Shot, worse than the constant-axis estimate there
  (18.102%). See `docs/LEARNED_ENDPOINT_UNCERTAINTY.md`.
- A claim that bootstrap ensembles improve accuracy; the ensemble was slightly
  worse than the single ridge head.
- A claim that the endpoint head is production-ready; the external cohort is
  still small and domain-dependent.
- Direct numerical comparison with NoW/NeRSemble leaderboard values, because
  their scan density, alignment and metric protocols differ.

## Defensible paper contribution

The strongest contribution is a **scan-supervised, ratio-aware cross-view
endpoint correction protocol**:

1. preserve the five-view set and split by subject;
2. represent each endpoint's cross-view residual distribution;
3. predict endpoint offsets rather than a single scalar ratio multiplier;
4. evaluate width errors and ratio error separately;
5. report subject-held-out and cohort-held-out transfer, including failures.

The contribution is the evaluated geometric correction and failure analysis,
not the use of PCA, a 3DMM, normals, or calibration in isolation.

## Remaining requirement for a final publication claim

Acquire or obtain permission for a larger real-phone/metric-scan cohort with
independent anatomical marks. Freeze the five views, fit the model only on
training subjects, and report fixed-frame point-to-surface, endpoint, regional,
ratio, uncertainty and failure metrics. The current branch contains the
reproducible runners and manifests, but the seven-subject ICP pilot cannot
substitute for that final validation.

During dense inference, endpoint training CV exposed one capture with a single
view below the camera-fit correspondence threshold. The new research-only
fallback masks unavailable views and retains the subject when at least three
views remain. A 185-subject training-only preview retained this case; ridge
scored 5.44% MAPE and the best MLP 5.65% on that incomplete, ordered subset.
These are development signals, not phone-domain or final full-training scores.
See `docs/MODEL_SELECTION_AND_NEXT_DESIGN.md` for the protocol and limits.

## Reproduction entry points

The five-view omission ablation found no stable cross-cohort view-drop rule:
the pooled Pan Shot midpoint result favored dropping the frontal view, but its
scan-reference sensitivity interval crossed zero, and the small Multiface
cohorts had broad subject-bootstrap intervals. The five-view production path
therefore remains unchanged. Details and per-subject output are in
`docs/VIEW_OMISSION_ABLATION.md` and `research-data/view-omission-ablation.json`.
The follow-up symmetric ±45° view-weight sweep also found cohort-dependent
behavior: reducing outer-view weight worsened Pan Shot midpoint error, while
Multiface leaned the other way with wide uncertainty. The current view weights
remain unchanged; see `docs/VIEW_YAW_WEIGHT_ABLATION.md`.

The current frontier review finds that leading single-view systems such as
Pixel3DMM are evaluated on dense mesh geometry, while recent clinical
reconstruction evaluation combines surface distance with anatomical landmark
morphometry. Those results support dense cues plus endpoint-specific scoring,
but do not establish the alar/inner-eye ratio accuracy of five casual RGB
photos. The comparison and transfer limits are documented in
`docs/FRONTIER_RECONSTRUCTION_METHODS_AND_GAP.md`.

Research-integrity note: an earlier 177-subject partial model was already
scored on the official 13-subject studio validation set and 15 Pan Shot phone
subjects (see `docs/MODEL_SELECTION_AND_NEXT_DESIGN.md`). Those cohorts have
not been used to select the current CV candidates, but they are no longer
unseen. The full 243-subject comparison is now complete as a repeated
confirmation: on the 11 exact-frame studio intersection, the MLP beat Face
Studio by 5.379 pp (95% bootstrap interval [-10.898, -1.113]), but it remained
8.957 pp worse at Pan Shot midpoint references (reference-interval-sampled
delta +3.386 pp, 95% interval [-2.125, +7.737]). Re-training with one Pan Shot capture group and testing
the other remained direction-dependent, with both reference-interval
comparison intervals crossing zero. A new independent phone-to-scan cohort is
still required for a fresh generalization claim.

The latest nested training-only CV on 229 completed scan subjects favored the
ridge endpoint head over the MLP (4.999% versus 5.325% MAPE; paired subject
bootstrap delta +0.327 pp, 95% interval [+0.103, +0.554]). This is a studio
training-subset result only. The nested protocol and fold selections are in
`docs/MODEL_SELECTION_AND_NEXT_DESIGN.md` and
`research-data/realdenseface-nested-train-cv-preview-229.json`.

The released SHeaP paper checkpoint was also scored on all 243 scan-training
subjects and the disjoint 13 scan-validation subjects. A five-view ridge
correction reduced its scan-validation MAPE from 13.777% to 7.570%, but on 22
phone cases the correction reached 26.126% versus 15.296% for Face Studio.
The phone reference intervals are broad: interval sampling gives a corrected
minus Face Studio delta of +4.151 pp with a 95% interval [-0.610, +8.141].
This is a useful negative transfer result, not a phone accuracy improvement.
See `docs/MODEL_SELECTION_AND_NEXT_DESIGN.md` and
`research-data/sheap-realdenseface-scan-transfer.json`.
On the scan-referenced MultiFace intersection (n=8), corrected SHeaP reached
12.294% versus Face Studio at 10.509% (paired difference +1.785 pp, 95%
subject-bootstrap interval [-3.131, +5.563]); raw SHeaP was 25.645%. The
cohort-level results were mixed and each contained only two subjects. This is
not evidence of a reliable improvement, but it shows a larger correction gain
against raw SHeaP on scan-referenced faces than on phone-reference midpoints.
A log-space blend selected by leave-one-MultiFace-cohort-out reduced that
cohort's MAPE to 8.246% from Face Studio's 10.509% (paired 95% interval
[-5.023, +0.643] pp), but its frozen transfer to Pan Shot reached 19.591%
versus Face Studio's 15.296%. It is not a universal improvement. Details are
in `docs/MODEL_SELECTION_AND_NEXT_DESIGN.md`.

A separate scan-trained SHeaP identity-shape prior blended into UVFaceFusion
reduced aligned mean surface error from 4.153 to 3.954 mm on the held-out
13-subject RealDenseFace split. Its frozen transfer to 22 interval-labeled Pan
Shot phone subjects reduced midpoint ratio MAPE from 27.01% to 24.47%, but the
gain is not robust across the full reference intervals: the exact mean paired
error change ranges from -3.36 to +4.78 percentage points, with no subject
guaranteed to improve for every allowed truth value. The uniform interval
sensitivity result is -1.10 points, which depends on an unverified assumption.
Phone dense-surface accuracy remains unmeasured. Details are in
`docs/SHEAP_MULTIVIEW_SHAPE_ABLATION.md`.

A follow-up learned a canonical per-vertex blend field using only the 243
RealDenseFace training identities and subject-held-out selection. On the
untouched 13-subject validation split, aligned mean surface error fell to
3.610 mm from 3.954 mm for the global blend (paired delta -0.344 mm, 95% CI
-0.395 to -0.294). Ratio MAPE was 5.201% versus 6.927% for the global blend
(paired delta -1.726 points, 95% CI -3.250 to -0.446), but the difference from
raw UVFaceFusion was uncertain. This is a promising studio-domain geometry
improvement; it still does not establish phone dense-surface accuracy. Its
five subject-fold alpha maps had mean pairwise correlation 0.9979, supporting
within-domain coefficient stability. On four frozen 3dMDLab subjects, the
vertex field improved local surface error
over raw UVFaceFusion but did not beat the global blend (10.41% versus 10.20%
IWD); ratio MAPE was 8.94%, also between raw and global. Treat its external
gain over the simpler blend as unconfirmed.
The unregularized field also produced 2,426 local triangle-orientation
reversals on validation meshes (global blend: 210). A post-hoc half-shrink
reduced this to 886 while retaining a 3.742 mm studio surface error, but its
four-subject 3dMDLab surface and ratio scores did not beat global alpha. This
regularized field is a mesh-quality tradeoff candidate, not a validated
replacement; see `SHEAP_MULTIVIEW_SHAPE_ABLATION.md`.
Training-only reversal-budget selection confirmed the tradeoff: shrinkage 4
retained a 0.115 mm studio validation gain over global alpha but had 349 local
reversals versus 210. On four external 3dMDLab subjects it increased local
surface error by 0.174% IWD (paired 95% CI +0.008 to +0.337). The tuned spatial
field therefore does not transfer as a general accuracy improvement.
I also tested whether five-view SHeaP disagreement can adapt the prior weight.
Its scalar signal had near-zero correlation with training-optimal weights,
and a local per-vertex gate selected no downweighting in training CV. This
uncertainty signal does not improve the reconstruction; see the SHeaP ablation
report for the protocols and per-subject values.
Training-selected symmetric view weights also failed to transfer: the
five-fold OOF gain over equal averaging was 0.003 mm, while validation was
0.006 mm worse (95% paired interval -0.008 to +0.020). Keep equal view
averaging for this prior.
With only two SHeaP input views (views 0 and 4) on the same held-out studio
identities, the frozen field still beat the global blend: surface error was
3.615 versus 3.947 mm (paired delta -0.332 mm, 95% CI -0.383 to -0.282).
This is a view-count stress check, not external validation, because the ridge
calibration and field remained trained on five-view studio data.
On 22 phone subjects with interval-valued references, this frozen field reduced
nominal ratio MAPE to 21.96% from 24.47% for global alpha 0.25. The exact mean
paired-error bounds across all allowed interval values remain -6.53 to +9.59
points, so this is not a robust phone-accuracy claim; dense phone-surface error
is unmeasured.

A separate blend of the SHeaP correction and endpoint MLP, weighted using
scan-training OOF predictions, scored 6.831% on scan validation versus 7.230%
for the endpoint MLP (uncertain difference). It reached 24.933% on Pan Shot,
worse than the endpoint MLP at 24.323% and Face Studio at 15.366%. It did not
improve phone transfer; details and per-subject results are in
`research-data/realdenseface-scan-model-ensemble.json`.

The AST-trained whole-shape PCA/ridge correction was also replayed on two
separate Pan Shot phone cohorts using AST-only hyperparameter and blend
selection. It changed midpoint MAPE from 15.36% to 26.39% on Pan Shot final
(n=9) and from 13.23% to 23.43% on fresh Pan Shot (n=6). Both paired
midpoint-label intervals indicated degradation; reference-interval sampling
was much wider and crossed zero. The AST geometry gain therefore does not
transfer to these phone photos under the tested correction. Re-fusion differed
from the stored app ratio by 1.30%/1.45% on average because detector transforms
and sharpness values were not retained in the replay. See
`docs/EXTERNAL_DATASET_AUDIT.md` and
`research-data/ast-shape-correction-phone-transfer.json`.

A separate five-photo fusion ablation selected Thai prior depth 4 in every
AST subject fold. Across 96 registered AST meshes, aligned mean vertex error
fell from 4.98 mm at depth 1 to 4.47 mm at depth 4 (paired subject-bootstrap
95% interval for the change: [-0.53, -0.49] mm). This gain did not transfer:
on 11 held-out RealDenseFace surfaces, depth 4 increased fixed-anchor surface
error by 0.33 mm (95% interval [+0.22, +0.42]) and increased scan-derived
ratio MAPE by 0.09 pp. The production five-photo path therefore retains depth
1. Details are in
`docs/EXTERNAL_DATASET_AUDIT.md` and
`research-data/photo-prior-depth-ablation.json`,
`research-data/realdenseface-prior-surface-score.json`.

The whole-shape PCA/ridge correction now uses exact closest points on the
registered scan triangles for supervision instead of nearest scan vertices.
On 11 held-out RealDenseFace subjects, fixed-anchor surface error fell by
1.37 mm (95% interval [-1.71, -1.09]) and ratio MAPE from 14.95% to 11.75%.
The updated model selected rank 50, lambda 1, and full blend from five-fold
subject-held-out training. It worsened Pan Shot final MAPE from 15.36% to
21.15% (+5.79 pp; 95% interval [+3.39, +7.97]) and fresh-cohort MAPE from
13.23% to 17.07% (+3.84 pp; reference-interval sensitivity crosses zero).
It is a same-domain studio result, not a casual-phone improvement, and stays
out of the general photo pipeline. On the matched RealDenseFace surfaces,
UVFaceFusion had 43.54 mm surface error and 7.82% ratio MAPE; the updated
correction had 43.03 mm and 11.75%. Their surface difference was uncertain
(-0.52 mm; 95% interval [-1.13, +0.13]), and UVFaceFusion had lower ratio error
by 3.93 pp (interval [-0.44, +9.52]). Details and per-subject rows are in
`docs/EXTERNAL_DATASET_AUDIT.md` and
`research-data/realdenseface-shape-correction-surface-score.json`,
`research-data/realdenseface-shape-correction-panshot-transfer.json`.

Mixing 96 AST-Face scans with the 232 RealDenseFace training scans gave a
similar RealDenseFace validation surface error (43.05 mm) and slightly lower
ratio MAPE (11.32%). It narrowed phone degradation: final Pan Shot MAPE was
20.05% and fresh was 16.38%, still above raw Face Studio at 15.36% and 13.23%.
Versus the RealDenseFace-only correction, paired final-cohort phone error fell
1.10 pp (95% interval [-2.18, -0.04]); the fresh-cohort change was uncertain.
The mixed model therefore does not establish phone improvement. See
`research-data/realdenseface-shape-correction-mixed-surface-score.json` and
`research-data/realdenseface-shape-correction-mixed-panshot-transfer.json`.

On six independent Multiface subjects with separate-camera manual ratio
references, the mixed correction reduced re-fused raw MAPE from 9.89% to
1.39% (all six improved; paired 95% interval [-11.30, -6.07] pp). The
RealDenseFace-only model scored 1.86% and AST-only 5.64%. This is encouraging
ratio transfer, but the recomputed raw ratio differs from stored FaceStudio
output by 0.0373 on average, and these six cases have no matched dense-surface
score. Their reference ratios span 1.030–1.121; a constant mean training ratio
scored 2.76% MAPE. A later close production-settings replay found a ratio
improvement, but it remains a small-cohort, research-only result. See
`research-data/realdenseface-shape-correction-multiface-score.json`.

An offline capture-appearance gate routed all 15 scored phone participants
correctly in leave-one-Pan-Shot-cohort-out checks and all 11 complete
RealDenseFace validation captures to the studio correction. Phone results
therefore stayed at raw Face Studio MAPE while studio surface error improved
to 43.03 mm. Removing width, height and aspect-ratio features kept the same
classification in both cohort directions. This is promising but limited to
two phone cohorts and 11 studio captures; the gate is not enabled in the app.
See `docs/EXTERNAL_DATASET_AUDIT.md` and
`research-data/realdenseface-shape-correction-domain-gate.json`.

Independent capture checks showed why the binary gate needs a fail-safe: it
called all five CAFCA subjects phone, and without dimensions it also called
the 4DMaja capture phone. A one-class RealDenseFace appearance-distance check
accepted all 13 RealDenseFace validation captures and rejected all 22 Pan
Shot captures plus all 17 captures from 3DMDLab, 4DMaja, CAFCA, and Multiface.
It kept the same counts without image-size and aspect-ratio features. This
supports restricting the correction to RealDenseFace-like inputs and using
raw Face Studio for unfamiliar capture setups. However, that OOD check rejects
the six Multiface cases where the mixed model improved ratio error. It is a
conservative abstention signal, not a complete correction-eligibility rule.
The OOD check remains outside the app pending larger validation cohorts.
Details are in `docs/EXTERNAL_DATASET_AUDIT.md` and
`research-data/realdenseface-shape-correction-ood-gate.json`.

A revised gate models RealDenseFace and Multiface as separate supported
capture families, with a separate distance threshold for each plus the phone
classifier. Leave-one-Multiface-cohort-out evaluation accepted all 13
RealDenseFace validation captures and all six scored Multiface captures,
while routing all 22 Pan Shot and all 10 3DMDLab / 4DMaja / CAFCA captures to
raw FaceStudio. The counts held after removing image-size features. This is
the best-supported routing candidate so far, but it still covers only two
phone cohorts and six scored Multiface subjects, so it remains research-only.
See `research/evaluate_supported_domain_capture_gate.py` and
`research-data/realdenseface-multiface-supported-domain-gate.json`.

  A follow-up ratio-only parity diagnostic applied the mixed model's
  multiplicative correction to each stored Face Studio ratio. On the same six
  Multiface subjects it scored 3.63% MAPE versus 6.44% for the stored app ratio
  (paired change −2.81 pp, subject-bootstrap 95% CI [−5.92, −0.13]). This
  partially addresses the re-fusion mismatch for the measurement endpoint but
  does not validate corrected production geometry or a full mesh correction.

  A higher-fidelity follow-up reran the full mixed shape correction with
  photo-mode fusion and sharpness weights recomputed from the hash-matched
  captures. The uncorrected re-fusion ratios were within 0.0085 on average of
  current production photo-settings ratios. Directly corrected mesh ratios
  reached 1.41% MAPE versus 9.69% for the current production reconstruction on
  the six Multiface subjects (paired change −8.28 pp, 95% subject-bootstrap CI
  [−11.55, −5.45]). This is still a small cohort and ratio-only validation;
  whole-face surface accuracy remains unmeasured here. The Pillow resize used
  to recompute sharpness approximates the app's browser resize, so fusion replay
  is close but not bit-exact. See `docs/EXTERNAL_DATASET_AUDIT.md` for the
  reproduction details and artifacts.

  An independent four-subject 3dMDLab check shows the mixed correction cannot
  be applied to every capture style: on exact two-view Face Studio meshes it
  worsened ratio MAPE from 6.82% to 16.25%, nose surface error from 8.15 to
  12.53 %IWD, and central-face error from 21.01 to 29.17 %IWD. All four
  subjects worsened on all three measures. This supports abstaining outside
  the capture families validated so far; it also confirms that the six-subject
  Multiface gain is not general-purpose transfer. Details are in
  `docs/3DMDLAB_EXTERNAL_SCAN_RESULTS.md` and
  `research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json`.

  A follow-up tried to address view-count and pose mismatch by training a
  RealDenseFace correction from each training subject's two views nearest
  +37° yaw. It lowered training-set OOF vertex error from 9.41 to 5.14 mm, but
  still worsened 3dMDLab ratio MAPE (6.82% to 13.23%), nose surface error
  (8.15 to 12.41 %IWD), and central-face error (21.01 to 26.53 %IWD) on all
  four subjects. Matching pose alone did not fix transfer; see
  `docs/3DMDLAB_EXTERNAL_SCAN_RESULTS.md`.

- `src/research/singleImageBenchmark.run.test.ts`
- `src/research/singleImageRatio.run.test.ts`
- `research/run_dense_benchmark.py`
- `research/statistical_benchmark_report.py`
- `research/run_mica_multiface.py`
- `research/score_mica_ast.py`
- `research/score_multiface_dense_surface.py`
- `research/score_face_studio_dense_surface_ast.py --repeats 3 --samples 12000`
- `research-data/dense-benchmark/statistical-report.json`
- `research-data/dense-benchmark/multiface-surface-summary.json`

The cross-fitted log-ratio stacker follow-up measured **3.268%** ratio MAPE versus **3.236%** for calibrated UVFaceFusion (paired difference +0.0315 percentage points; 95% CI [-0.1779, +0.2421]), so it did not establish a ratio win. It retained lower ICP-aligned dense-surface Chamfer L1 (**0.2214 mm**) than UVFaceFusion (**0.2370 mm**; paired difference -0.01560 mm, 95% CI [-0.02861, -0.00286]). The earlier, simpler ratio-guided mesh remains slightly better on both measured outcomes. The next research priority is external 3D-scan validation and stronger ratio baselines, not claiming superiority from this one controlled cohort.

An additional RealDenseFace ablation fitted a spatial correction weight per mesh vertex from cross-fitted training residuals. It did not establish a gain on the untouched 11-subject validation set: surface error changed by -0.068 mm (95% CI [-0.154, +0.014]) and ratio MAPE worsened by +0.240 points (95% CI [-1.003, +1.464]) versus the global correction. UVFaceFusion remains better on ratio MAPE (7.823% vs 11.992%). The next experiment will test whether image-conditioned per-view and dense-prior confidence cues can improve local geometry beyond the coordinate-only correction.

A view-omission uncertainty ablation also failed to improve the scan-trained
shape correction. The selected scalar-uncertainty model reached 3.776 mm
training cross-validation error versus 3.512 mm for the coordinate-only
control. On 11 held-out scans it was statistically tied on surface error
(43.017 vs 43.027 mm) and ratio MAPE (11.600 vs 11.752%). UVFaceFusion still
had the best ratio point estimate at 7.823%. These results show that local
stability across views alone is not enough to predict where the reconstructed
surface needs correction.

## Camera-conditioned normal refinement (late-2026 research addition)

A from-scratch normal predictor trained on RealDenseFace scans feeds a differentiable refinement of the actual FaceStudio 468-vertex mesh. The first unconstrained version improved face-region surface error by 1.67 mm but reversed 240 of 9,878 triangles, so it is not the selected mesh. A final local area projection was selected on training identities and frozen before the 11-subject evaluation. It has zero flips and zero extreme triangle-area ratios on validation; face-region error improved by 1.66 mm (95% CI -1.87 to -1.44, all 11 subjects). Whole-scan error was tied. The smooth local alar adjustment had a requested target-ratio MAPE of 7.33%; measuring the exported mesh gives 7.13% because the Gaussian field slightly moves the eye anchors. The train-selected 128-D pooled image-crop residual with an eye-locked RBF warp reached 6.78% actual mesh-ratio MAPE, but its paired difference versus the previous hybrid was not resolved (−0.36 percentage points, 95% CI −1.34 to +0.66). Face-region and whole-scan errors were 0.0069 mm and 0.012 mm higher than the previous hybrid. The Pixel3DMM-DINO decoder result (14.64° versus scratch 15.97°) and its mesh blend are exploratory: the official checkpoint was trained on Ava256, so overlap with this RealDenseFace-Ava256 cohort is possible and independent generalization is unproven. Do not treat those scores as a clean held-out gain. Nose length and tip measurements remain mixed. This does not establish an overall nose-shape win or phone-photo performance. The methods remain research-only. Details: [`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).

Follow-up with the generic, non-face-task-finetuned DINOv2 ViT-B/14 feature encoder reached 13.55° held-out normal error versus 15.97° for the scratch model (paired Δ −2.42°, 95% CI −2.80 to −2.04; 13/13 subjects improved). A training-selected blend of ratio-calibrated DINOv2 refinement and raw FaceStudio geometry reached 15.16 mm face-region surface error (−1.75 mm, 95% CI −1.96 to −1.55; 11/11 improved) and 6.96% mesh-derived ratio MAPE (−8.12 pp versus FaceStudio, 95% CI −14.01 to −2.84). Matched-seed re-scoring shows whole-scan error rises by 2.57 mm (95% CI +2.12 to +3.04; 0/11 improved); the earlier +0.99 mm estimate mixed surface-sampling seeds and is superseded. A later shared per-vertex blend map reduced whole-scan error relative to the 0.85 blend by 0.81 mm, but face-region error and ratio MAPE were worse. Neither candidate is an overall geometry improvement. Independent PLY audit found no triangle quality failures. DINOv2's broad LVD-142M pretraining may still have image overlap, and these results are in-domain studio validation, not phone transfer or a state-of-the-art claim. Full method and commands: [`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).

The first frozen external normal-refinement pilot on 3dMDLab did not transfer surface accuracy: the direct candidate increased the nose-centered error by 1.55 %IWD (95% subject-bootstrap CI +1.20 to +1.91; 4/4 people worse). Adding the RealDenseFace-train-frozen ratio calibration and 0.85 mesh blend reduced ratio MAPE from 6.82% to 6.17% with a wide interval crossing zero, but still increased nose-centered surface error by 1.14 %IWD (CI +0.85 to +1.43; 4/4 worse). Central-face error was tied. The eight scans share only four people, and camera poses were self-calibrated from FaceStudio meshes and image landmarks (14.86 px RMS), so this is limited transfer evidence. Texas 3DFRD was excluded. Details and reproduction commands: [`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).

A follow-up matched the 3dMDLab face scale to the RealDenseFace training crop using RGB landmarks and transformed the camera intrinsics. It did not help: direct surface error worsened by 1.60 %IWD; the calibrated blend worsened it by 1.23 %IWD and had 6.88% ratio MAPE versus FaceStudio's 6.82%. Crop scale alone does not explain the transfer failure. The detailed crop protocol and intervals are in [`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).

A camera-support gate based only on pose span used the 10th percentile of the 243 RealDenseFace training subjects (75.35°). It allowed the frozen method on 9/11 complete validation subjects and abstained on all four 3dMDLab subjects, whose estimated spans were below 4.5°. Validation face-region error improved by 1.44 mm, but the broader surface error worsened by 1.16 mm. The gate avoids applying the refiner to unsupported views; it is not an overall mesh-accuracy win or an external accuracy gain. Details: [`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).

## Latest mesh-plus-measurement experiments

Face Studio can deliver a corrected PLY mesh together with measurements recomputed from that exact mesh, including nose length, nasal height, tip projection, alar width/IOD ratio, and surface-error summaries when a scan is available as ground truth. On 11 controlled RealDenseFace validation identities, the two-view correction improves nose-length MAE (1.498 vs 4.049 mm), tip projection (5.821 vs 13.240 mm), and ratio MAPE (9.552 vs 15.087%) against Face Studio. It also improves face-region surface error (13.993 vs 16.919 mm for fixed pair 0/4), but worsens whole-scan error (43.782 vs 42.676 mm). Alar-width and nasal-height errors regress. Thus it is a trade-off, not an all-around win.

On the four-person external 3dMDLab pilot, ratio MAPE is lower than Face Studio (5.817 vs 6.824%), but nose and face surface errors are worse; all four face-surface comparisons regress. UVFaceFusion remains better on both surface measures. Pose/crop augmentation made transfer worse and was rejected. The main research priority is now resolving domain and registration mismatch and securing a larger accessible independent photo/3D-scan cohort. Do not claim general superiority from the controlled result.

A surface-aware scan-loss corrector scored 26.663 mm whole-surface and 12.478 mm face-region error on the reused 11-subject RealDenseFace validation cohort. Against UVFaceFusion (43.543 and 15.712 mm), paired differences were -16.880 mm (95% CI [-18.445,-15.016]) and -3.235 mm (CI [-3.864,-2.600]), with all 11 subjects better on both. Its ratio MAPE was worse: 9.478% vs 7.823% (difference +1.656 pp; CI [-2.162,+6.450]).

A local alar warp then set the corrected mesh's ratio to UVFaceFusion's same-input prediction. This hybrid scored 26.296 mm whole-surface and 12.319 mm face-region error, while matching UVFaceFusion's 7.823% ratio MAPE by construction. Mesh checks found no degenerate faces, flips or extreme triangle changes. It is a promising controlled Pareto point; ratio performance is inherited, not independently improved. The validation cohort has already been used in development.

A separate two-view variant from the same model family worsened nose and face surface errors on all four 3dMDLab identities. NeRSemble v2 provides a promising external single-view benchmark (391 images, 20 identities, held-out 3D point clouds), but access is request-based and the archive is not staged. The exact five-view candidate and hybrid need a locked external scan evaluation. Meshes and measurements are in `outputs/face-studio-native-scan-corrector/surface-aware-scan-loss-corrector/`.

## New frozen AST-Face transfer: native UVFaceFusion ratio correction

A RealDenseFace-trained native-topology alar-width correction with training-selected shrinkage alpha 0.20 was evaluated on 96 AST-Face subjects. All five input image hashes matched the official UVFaceFusion replay manifest, and no AST labels were used for fitting or selection. Against UVFaceFusion, the candidate reduced width/IOD ratio MAPE from 7.385% to 6.570% (paired -0.815 percentage points, 95% CI [-0.944,-0.687], 88/96 improved); native UV-anchor MAPE changed from 6.565% to 5.812% (paired -0.754 pp, CI [-0.886,-0.621], 87/96 improved). Alar-width MAE fell 0.322 mm (CI [-0.372,-0.273]). Whole 468-point error changed by -0.00024 mm, nasal-group error by -0.00894 mm, and length/height/IOD errors were unchanged. Thus this is a stronger external measurement gain with essentially preserved geometry, not a broad mesh-accuracy improvement. AST-Face consists of controlled renders and registered 468-point targets; the predictor was trained for two-view RealDenseFace inputs and tested on five views. No phone-domain or SOTA claim follows. Full protocol: `docs/NATIVE_UV_RATIO_WARP_AST_TRANSFER.md`; reproduce with `python research/evaluate_native_uv_ratio_warp_ast.py`.

## Frozen nose-length mesh constraint: negative transfer result

I reran `research/experiment_realdenseface_nose_length_mesh_constraint.py`. The predictor and local tip-warp radius were selected using only five-fold subject-held-out RealDenseFace training scans (232 identities), then frozen for the 96-subject AST-Face evaluation. The predictor reached 4.194% OOF nose-length/IWD ratio MAPE on RealDenseFace, but the tip warp transferred poorly: AST nose-length MAE was 4.873 mm versus 4.276 mm for same-input UVFaceFusion (paired +0.597 mm, bootstrap 95% CI [+0.054,+1.149], 52/96 worse), and 12-point nasal error was 5.337 versus 4.340 mm (+0.997 mm, CI [+0.966,+1.027], all 96 worse). Whole-mesh error was also 0.080 mm worse (CI [+0.077,+0.083]). It achieved the same width/IWD MAPE as UVFaceFusion by preserving its alar width, while nasal geometry degraded. Reject this local Gaussian tip deformation as a cross-domain nose-length correction. This is a warning that improving a scalar nose-length prediction does not imply that deforming the mesh to it improves nose length or surface fidelity.

## MICA dense-mesh baseline on AST-Face

The released MICA checkpoint was run on the same five frozen photo inputs used by UVFaceFusion. Five neutral MICA predictions were averaged vertex-wise per identity. On 96 matched AST-Face subjects, MICA width/IWD ratio MAPE was 12.936% versus UVFaceFusion's 6.565% (paired +6.371 percentage points, CI [+5.733,+6.984]). Against raw Face Studio's 14.214% point estimate, MICA was lower by 1.318 points but the paired CI crossed zero. In the equal-sampling dense-surface diagnostic (12,000 triangle-area samples, one repeat for every method, scale normalization and trimmed rigid ICP), MICA L1 Chamfer was 1.783 mm, compared with 0.237 mm for UVFaceFusion and 0.278 mm for Face Studio. It is not the best method on this five-photo controlled-render benchmark. The published MICA result on NoW is not numerically comparable to this AST protocol. All MICA meshes passed the basic finite/degenerate triangle check. Detailed results: `research-data/dense-benchmark/mica-dense-surface-ast.json` and user-facing `outputs/facestudio-base-uv-ratio-hybrid/mica-mesh-ast-comparison/`.

## MICA-to-Face-Studio local nasal fusion (development result)

A topology-aware transfer replaces the earlier nearest-vertex MICA readout: all 468 Face Studio points map uniquely by barycentric coordinates through the shared FLAME UV atlas. The corrected raw MICA measurements are 3.541 mm nose-length MAE and 1.363 mm nasal-height MAE, with 7.047 mm whole-face and 4.929 mm 12-point nose error. The previous 2.090 mm length result is superseded because nearest-vertex sampling biased it downward.

A five-fold held-out local MICA/Face Studio fusion yielded 4.525 mm whole-face error, 3.952 mm 12-point nasal error, 3.781 mm nose-length MAE, 1.502 mm height MAE and 3.530% width/IWD ratio MAPE. Against UVFaceFusion it improved 12-point nose error by 0.407 mm, nose length by 0.495 mm, height by 3.904 mm, and ratio by 3.855 percentage points; whole-face difference was +0.063 mm with a CI crossing zero. Against Face Studio, 12-point nose error regressed by 1.120 mm. Treat it as a measurement-oriented candidate, not a joint geometry/measurement win or SOTA result. Outer-fold selection used other AST subjects only, but AST remains previously used controlled-render development data. Detailed report and paired per-subject records: `mica-nose-geometry/result.md` and `mica-nose-geometry/crossvalidated-fusion-metrics.json`.

## MICA local fusion versus the strongest existing mesh baseline

The componentwise nasal fusion search now includes raw Face Studio, UVFaceFusion, the ratio-calibrated Face Studio mesh, and the cross-fitted stacked-ratio mesh. MICA is mapped barycentrically through the shared FLAME UV atlas and aligned without scale optimization, preserving the released metric scale. A geometry-prioritized grid search was repeated in five outer subject folds. Every fold selected the existing stacked-ratio mesh with both MICA blend weights equal to zero; all 96 saved candidate coordinate arrays equal the stacked-ratio baseline exactly. Its benchmark means are 1.78545 mm whole-face error, 1.83254 mm 12-point nose error, 1.05203 mm nose-length MAE, 1.07639 mm nasal-height MAE and 3.26755% ratio MAPE. MICA fusion does not beat the current best internal model; the apparent gain over raw UVFaceFusion was a baseline-selection effect. This is a negative experiment that narrows the next step to image-conditioned multi-view geometry evidence.

Public-benchmark context: NoW lists TokenFace at 1.24 mm mean for metrical alignment (no scale optimization) and 0.95 mm for non-metrical alignment (scale optimized); these settings cannot be compared directly with the AST registered-468 point metrics. Official TokenFace GitHub account lists no public repositories. Pix2NPHM's official page describes geometric ViT features, NPHM regression and optional Pixel3DMM normal/position-map refinement, but marks its code as coming soon. References: [NoW metrical](https://now.is.tue.mpg.de/metricalevaluation.html), [NoW non-metrical](https://now.is.tue.mpg.de/nonmetricalevaluation.html), [TokenFace code account](https://github.com/tokenface), [Pix2NPHM project](https://simongiebenhain.github.io/Pix2NPHM/).

## Superseding conclusion: strongest baseline fusion search

The earlier raw-mesh fusion gain does not beat the best current candidate. After adding both ratio-calibrated and cross-fitted stacked-ratio meshes to the candidate set and preserving MICA's metric scale, all five outer folds selected the existing stacked-ratio mesh with zero MICA blend. All 96 exported candidate coordinate sets match that baseline exactly. It remains 1.78545 mm whole-face error, 1.83254 mm 12-point nose error, 1.05203 mm nose-length MAE, 1.07639 mm nasal-height MAE, and 3.26755% mapped width/IWD MAPE under this AST protocol. This rejects the MICA nasal-fusion hypothesis as a way to improve the current model.

The next research direction is visibility-aware, image-conditioned multi-view geometry refinement trained on accessible scan-paired data and tested with strict subject splits. NoW currently ranks TokenFace at 1.24 mm mean under metrical (no-scale) evaluation and 0.95 mm mean under non-metrical (scale-optimized) evaluation; those results are protocol-specific and are not comparable to AST's registered-468 metric. TokenFace's official GitHub account lists no public repositories. Pix2NPHM has a relevant normals/canonical-position refinement design, but its official project page still says code is coming soon. Sources: [NoW metrical leaderboard](https://now.is.tue.mpg.de/metricalevaluation.html), [NoW non-metrical leaderboard](https://now.is.tue.mpg.de/nonmetricalevaluation.html), [TokenFace account](https://github.com/tokenface), [Pix2NPHM](https://simongiebenhain.github.io/Pix2NPHM/).

## Frozen surface-aware corrector: AST-Face transfer

I ran the frozen RealDenseFace-trained five-view `area-guard5` surface-aware
corrector on 96 AST-Face identities using five hash-matched views. It did not
transfer as a general mesh improvement: whole 468-point error rose from 4.569
to 8.142 mm versus Face Studio (all 96 subjects worse; paired 95% CI for the
change [+3.500,+3.648] mm), and 12-point nose error rose from 2.646 to 4.673
mm (all 96 worse). Nose-length MAE also rose by 2.562 mm. Width/IWD ratio MAPE
improved from 14.214% to 6.748%, while nasal-height MAE improved by 0.635 mm.
Compared with UVFaceFusion, the corrector was 3.699 mm worse on whole-face
error and 0.333 mm worse on nose-12 error; its 0.637 percentage-point ratio
advantage had a confidence interval crossing zero. This reinforces the need
to treat mesh geometry and individual measurements as separate outcomes. AST
is a previously used controlled-render cohort, so this remains exploratory
cross-dataset evidence. See
[`SURFACE_AWARE_CORRECTOR_AST_TRANSFER.md`](SURFACE_AWARE_CORRECTOR_AST_TRANSFER.md)
and `research-data/dense-benchmark/surface-aware-corrector-ast-transfer.json`.

### Image-domain fail-safe audit

To diagnose the transfer failure without using AST scans for the gate, I
pooled generic DINOv2 ViT-B/14 features over the five views and spatial tokens
for each subject, fit a Ledoit-Wolf Mahalanobis model on the 243 RealDenseFace
training subjects, and froze the 99th percentile leave-one-subject-out
threshold. It flagged 0/13 RealDenseFace validation subjects and 96/96 AST
subjects. The corresponding fail-safe keeps the raw Face Studio mesh whenever
the input is out of domain. This prevents the failed corrector from damaging
the AST meshes, but it does not improve their accuracy over Face Studio. It is
a small exploratory routing audit, not a validated reconstruction gain.
Details and reproduction are in
[`SURFACE_AWARE_CORRECTOR_AST_TRANSFER.md`](SURFACE_AWARE_CORRECTOR_AST_TRANSFER.md)
and `research/audit_surface_corrector_ood_gate.py`.

## Nested mixed-domain scan-supervised correction

I evaluated a low-capacity PCA shape correction trained on both AST-Face and
RealDenseFace paired subjects with nested subject-held-out selection. Five
outer folds held each identity out once; rank and ridge penalty were chosen
inside each outer training set using four inner folds and equal weighting of
the two datasets. All five folds selected rank 50 and penalty 1. On the outer
folds, whole corresponding-vertex MAE fell from 6.304 to 2.490 mm on 96 AST
subjects (paired change -3.814 mm, 95% CI [-3.893,-3.733], all 96 improved)
and from 7.852 to 3.580 mm on 232 RealDenseFace subjects (change -4.272 mm,
CI [-4.424,-4.116], 231/232 improved). The nose-12 error fell by 5.072 mm on
AST and 2.299 mm on RealDenseFace. A final fit using all 328 training subjects
also improved the separate 11-identity RealDenseFace validation split: whole
error 8.167 to 3.588 mm (change -4.579 mm, CI [-5.314,-3.826], 11/11
improved), and nose-12 error 4.618 to 2.086 mm (change -2.532 mm,
CI [-2.819,-2.230], 11/11 improved). These errors use direct corresponding
vertices in each cohort's saved frame; they cannot be compared to the
seven-point-aligned AST or surface Chamfer metrics elsewhere in this report.
This is a promising improvement within the two scan-paired research domains,
not evidence for ordinary phone-photo accuracy or a state-of-the-art claim.
The 11-person validation split has prior project use. Full protocol and
reproduction are in
[`MIXED_DOMAIN_NESTED_SHAPE_CORRECTION.md`](MIXED_DOMAIN_NESTED_SHAPE_CORRECTION.md)
and `research/train_mixed_domain_shape_correction_nested.mjs`.

The full correction had 179 triangle reversals across those 11 validation
meshes, so it cannot be exported directly. A scan-free topology guard chooses
the largest correction blend for which every triangle keeps its orientation
and area ratio stays in [0.1,10]. It selected a mean blend of 0.636 and left
zero reversals. On the same validation scans, guarded whole-surface error was
43.38 mm versus 44.39 mm raw (paired change -1.01 mm, 95% CI [-1.20,-0.83],
all 11 better); face-region error was 14.71 versus 16.93 mm (change -2.22 mm,
CI [-2.51,-1.90]); ratio MAPE was 11.82% versus 14.95% (change -3.13 pp,
CI [-4.36,-1.80]). The guard uses only the two meshes for alpha selection.
This makes the correction mesh-valid on the reused RealDenseFace validation
set, but the previous unguarded 3dMDLab transfer regressed and the phone-photo
gap remains open. Reproduce with
`research/audit_mixed_correction_topology_guard.py`.

I also tested a measurement-specific hybrid on the same 11 RealDenseFace
validation identities: start from the topology-guarded mixed mesh and apply a
local Gaussian alar warp to match the same-input UVFaceFusion ratio. The
topology guard accepted the full warp on all 11 subjects. Whole-surface error
was 42.79 mm, versus 44.39 mm raw Face Studio and 43.54 mm UVFaceFusion; the
hybrid-minus-UVFaceFusion change was -0.75 mm (paired 95% CI [-1.39,-0.13],
8/11 better). Face-region error was 14.24 mm versus 16.93 mm raw. The ratio
MAPE of 7.823% is inherited from the UVFaceFusion ratio target by construction,
so this is a geometry improvement with a matched measurement baseline, not an
independent ratio win. It remains exploratory on a reused validation set and
has not transferred to phone photos. Details are in
[`MIXED_DOMAIN_NESTED_SHAPE_CORRECTION.md`](MIXED_DOMAIN_NESTED_SHAPE_CORRECTION.md)
and `research-data/realdenseface-shape-correction-mixed-topology-guard.json`.

I applied the same scan-free topology guard to the four-person 3dMDLab transfer.
It reduced the unguarded model's ratio MAPE from 16.25% to 9.55%, nose surface
error from 12.53 to 8.44 %IWD and face surface error from 29.17 to 22.42 %IWD,
with all four people improved on each metric. It still trailed raw Face Studio
(6.82%, 8.15 %IWD and 21.01 %IWD respectively). The topology guard therefore
reduces damage from the domain-mismatched correction but does not make it
transfer-accurate. See [`3DMDLAB_EXTERNAL_SCAN_RESULTS.md`](3DMDLAB_EXTERNAL_SCAN_RESULTS.md)
and `research-data/dense-benchmark/3dmdlab-face-studio-topology-guard-comparison.json`.

Applying the same-input UVFaceFusion ratio to this topology-guarded mesh also
failed to beat raw Face Studio on the four 3dMDLab subjects: ratio MAPE was
9.20% versus 6.82%, nose surface error was 8.42 versus 8.15 %IWD, and central
surface error was 22.41 versus 21.01 %IWD. The ratio is matched to UVFaceFusion
by construction, and the small four-person intervals are inconclusive versus
raw Face Studio. This narrows the local hybrid result to the reused
RealDenseFace validation cohort. See the same 3dMDLab report and
`research-data/dense-benchmark/3dmdlab-face-studio-topology-ratio-hybrid-comparison.json`.

On real phone cohorts, the same geometry-only guard reduced but did not remove
the mixed correction's ratio regression: Pan Shot final MAPE was 18.61% versus
15.36% raw (+3.25 pp, paired 95% CI [+0.78,+5.25], one of nine improved); the
fresh cohort was 15.03% versus 13.23% (+1.80 pp, CI [-1.91,+4.21], one of six
improved). This means the guard fixes mesh validity and moderates overcorrection,
but the reconstruction method still fails to improve these phone-photo
measurements. See [`EXTERNAL_DATASET_AUDIT.md`](EXTERNAL_DATASET_AUDIT.md) and
`research-data/realdenseface-shape-correction-mixed-panshot-topology-transfer.json`.
