# Model selection and next design

## Decision from executed experiments

The best-supported model family remains **scan-supervised four-endpoint
correction**. The simplest control is the permutation-invariant ridge head,
implemented by `research/score_endpoint_set_invariant.py` and
`research/score_endpoint_offset_head.py`. A small summary-feature MLP now has
the lowest measured point estimate on the tested cohorts, but no reliable
statistical advantage over ridge.

Earlier shape-aware head comparisons on small real-photo cohorts:

| Experiment | Baseline | Candidate | Paired change |
|---|---:|---:|---:|
| Multiface leave-one-cohort-out, 9 subjects | 13.115% raw UVFaceFusion | 9.479% set-invariant endpoint head | -3.636 pp; bootstrap 95% CI [-6.203, -1.032] |
| Same Multiface protocol | 13.115% | 9.958% pairwise endpoint head | -3.158 pp; bootstrap 95% CI [-5.548, -0.634] |
| Pan Shot transfer, 9 subjects | 16.338% Face Studio | 14.742% yaw-ordered endpoint head | -1.596 pp; reference-interval CI crosses zero |

Permutation-invariant input avoids camera yaw ordering and beat the pairwise
head in that held-out Multiface experiment. Later MLP, set-encoder, kernel and
geometric-solver experiments below refine the current model choice.

## Executed MLP check

I implemented `research/score_endpoint_mlp_loso.py` and ran a nested
leave-one-subject-out comparison on the same nine Multiface endpoint cases.
The MLP predicts the same four 3-D endpoint offsets as the ridge head. Features
and targets are standardized within each training fold. A 4/8-unit one-hidden-
layer tanh head and weight decay 0.1/1/10 are selected by inner subject-held-out
MAPE; each outer subject remains untouched until prediction. Fixed training is
160 AdamW epochs with seed derived from fold ID.

| Method | MAPE | Change from raw UVFaceFusion | Paired bootstrap 95% CI for change |
|---|---:|---:|---:|
| UVFaceFusion raw | 13.115% | reference | — |
| Ridge endpoint head (lambda 0.1) | 9.432% | -3.684 pp | not computed in this run |
| Nested-selected shallow MLP endpoint head | 8.499% | -4.617 pp | [-10.005, 0.786] pp |

The MLP point estimate is 0.933 percentage points below ridge, but the paired
bootstrap interval for MLP minus ridge is [-5.517, 3.417] pp. This nine-person
experiment therefore does **not** establish a reliable MLP advantage. A
fixed width-8/decay-1 model scored 7.648% in the same outer folds, but that
setting was selected after viewing those fold outcomes and is exploratory, not
the primary estimate. The nested result is the one to use when choosing a
model. Full fold predictions, selected settings and candidate scores are in
`research-data/endpoint-mlp-loso.json`.

Decision at this stage: keep the shallow MLP as a research candidate, but do
not replace ridge until the external transfer and additional model tests below
are considered. It uses geometric residual features, not image crops.

## Independent Pan Shot transfer check

The MLP setting with the lowest Multiface leave-one-subject-out MAPE
(width 8, weight decay 1.0) was fitted on all nine Multiface subjects and run
on nine separate Pan Shot subjects. No Pan Shot labels were used to select the
setting. Results on the Pan Shot triangulated ratios:

| Method | Pan Shot MAPE | Median | P90 |
|---|---:|---:|---:|
| Raw UVFaceFusion | 27.913% | 27.870% | 38.119% |
| Original Face Studio | 16.338% | 16.488% | 24.347% |
| Multiface-trained ridge endpoint | 14.727% | 10.605% | 23.490% |
| Multiface-trained MLP endpoint | 14.458% | 13.902% | 22.766% |
| Multiface-trained RBF kernel endpoint | 15.348% | 13.306% | 25.875% |

MLP minus ridge is -0.269 pp (paired subject bootstrap 95% CI [-1.731,
1.186]); MLP minus Original Face Studio is -1.880 pp (CI [-6.449, 3.464]).
Both intervals include zero. The MLP clearly improves on raw UVFaceFusion in
this cohort (-13.455 pp, CI [-18.322, -7.015]), but the ridge comparison does
not support a reliable neural advantage. The LOSO-selected ridge/MLP blend
weight was 1.0 on the MLP, so blending did not add anything. Per-subject
predictions are in `research-data/endpoint-mlp-pan-shot.json`.

I also compared RBF kernel ridge over alpha {0.01, 0.1, 1, 10} and gamma
{0.001, 0.01, 0.1, 1}, with nested leave-one-subject-out selection. It scored
8.680% on the nine Multiface outer folds, versus 8.499% for the nested MLP and
9.432% for fixed-lambda ridge. Its difference from ridge was -0.752 pp (95%
paired bootstrap CI [-4.356, 1.833]). The setting selected from Multiface
training folds (alpha 0.1, gamma 0.001) scored 15.348% on Pan Shot, worse than
both MLP (14.458%) and ridge (14.727%). This argues against making the model
more nonlinear with this sample size.

Current model decision: use the set-invariant endpoint correction as the
research direction, with ridge as the simpler control and shallow MLP as the
nonlinear candidate. Neither is ready to be called the most accurate in
general: Pan Shot has nine subjects, and real-world ratio ground truth is
limited to scan-derived or triangulated references. Any deployment choice
needs a larger independent scan cohort.

## Actual shared per-view set encoder test

I implemented the shared per-view encoder in
`research/score_endpoint_shared_set_encoder.py`. Each photo supplies four 2D
endpoint residuals (eight normalized values). One shared tanh encoder maps each
view; symmetric mean and max pooling remove photo-order dependence; a small
decoder predicts four 3D endpoint offsets. Training-fold standardization,
nested subject-held-out selection, and a ±0.5 inner-eye-width offset bound are
applied. Width {4, 8} and weight decay {0.1, 1, 10} are selected only within
inner subject folds.

| Method | Multiface nested LOSO MAPE | Pan Shot external MAPE |
|---|---:|---:|
| Ridge endpoint | 9.432% | 14.727% |
| Summary-feature MLP | 8.499% | 14.458% |
| Shared per-view set encoder | 9.064% | 18.338% |

The set encoder is 0.367 pp below ridge on Multiface (paired bootstrap 95% CI
[-6.198, 4.109]) but 3.611 pp worse on Pan Shot (CI [-2.023, 9.225]). Its
external error also exceeds Original Face Studio at 16.338%. Symmetric pooling
and bounded corrections did not make the learned model more accurate across
these cohorts. It should not be the deployment candidate. Detailed results
and subject predictions are in
`research-data/endpoint-shared-set-encoder-loso.json` and
`research-data/endpoint-shared-set-encoder-pan-shot.json`.

## Robust geometric solve test

I also implemented a robust five-view reprojection optimizer in
`research/score_endpoint_robust_geometry.py`. It directly solves endpoint
offsets, uses a Huber reprojection loss, applies residual-based view weights,
and tunes the mesh prior strength using Multiface subject folds. It failed to
improve the learned endpoint correction: nested Multiface MAPE was 13.130%
versus ridge at 9.432%; on Pan Shot it was 27.922%, essentially raw UVFaceFusion
(27.913%) and worse than original Face Studio (16.338%). Its selected prior
strength was 100 in every fold, which pulled estimates back toward the raw
mesh. The projection objective by itself does not fix the scan-to-mesh bias.
Measured results are in `research-data/endpoint-robust-geometry.json`.

## Other available external cohorts

I ran the frozen low-capacity candidates on the two Stirling cases and four
available CaFCA cases. The models were trained only on Multiface. On Stirling,
raw UVFaceFusion was 1.112% MAPE, while the summary MLP was 20.243%, ridge was
22.073%, and the shared set encoder was 15.577%. Stirling has only two cases,
and its scan reference uses approximate single-rater texture annotation. On
the four CaFCA cases, raw UVFaceFusion was 26.780%, the summary MLP 52.541%,
ridge 61.151%, and the shared encoder 50.950%. CaFCA truth here is a
VHAP-fitted FLAME pseudo-reference, not an independent physical scan. Full
per-subject outcomes are in
`research-data/endpoint-models-other-external.json`.

## Current model design decision

The best observed candidate across these small tests is the **summary-feature
endpoint MLP**, which combines five-view residual statistics and predicts
corrections to the four 3D endpoints. It reached 8.499% on nested
Multiface folds and 14.458% on external Pan Shot, but its margin over ridge is
small and statistically uncertain. Raw UVFaceFusion did best on the two
Stirling cases, and all endpoint models transferred poorly to the four CaFCA
pseudo-reference cases. Keep the MLP as a research candidate and ridge as the
low-complexity control; there is no universal winner yet. Do not use the
shared per-view encoder or reprojection-only optimizer; both transferred
worse on Pan Shot.

Keep the tested summary-feature input. The ratio-aware objective is now
implemented and shows a small, uncertain Pan Shot gain; the next decisive
improvement requires more independent scan subjects. After data expansion,
test a displacement prior, uncertainty prediction and local image crops as
separate ablations. Current data do not support claiming a universally best
architecture.

## Direct ratio-loss experiment

I implemented `research/score_endpoint_ratio_loss.py`. It adds a SmoothL1 loss
on the log of predicted nasal/inner-eye ratio versus scan ratio to the
endpoint-offset loss. The ratio weight is selected from {0, 0.01, 0.1, 1, 10}
inside nested subject folds. On Multiface nested LOSO, the selected-ratio-loss
model scored 9.639% versus 9.403% for the same width-8 endpoint-only MLP; the
change was +0.236 pp (paired bootstrap 95% CI [-1.785, 0.834]). Nested tuning
therefore did not improve the training-cohort estimate.

The full Multiface LOSO sweep selected ratio weight 10 for independent Pan Shot
testing. Across five paired random seeds, the five-model mean prediction scored
13.284% MAPE versus 13.632% for the endpoint-only five-seed mean. Its paired
difference was -0.349 pp (95% CI [-1.632, 0.953]). Against the ridge head, the
ratio-loss ensemble was -1.443 pp (CI [-3.277, 0.403]); against original Face
Studio it was -3.054 pp (CI [-8.226, 2.810]). These intervals all include zero.
The ensemble does beat raw UVFaceFusion (27.913%, difference -14.630 pp, CI
[-20.051, -7.814]). So ratio supervision is a useful candidate, but the
measured margin over endpoint-only training or ridge is not yet reliable. Full
seed-by-seed scores are in `research-data/endpoint-ratio-loss.json`; the
independent Pan Shot comparisons and predictions are in
`research-data/endpoint-ratio-loss-pan-shot.json`.

The same frozen ratio-weight-10 five-seed model was also run on the small
remaining cohorts. It scored 25.470% on two Stirling cases, where raw
UVFaceFusion scored 1.112%; on four CaFCA pseudo-reference cases it scored
59.202%, where raw scored 26.780%. These cohorts are too small and their
reference quality differs, but they show that the Pan Shot gain does not carry
over. The ratio-loss model must not replace the production path yet.

This is also ahead of the earlier AST-plus-real weighted residual correction
on Pan Shot: its exploratory weight sweep scored 20.022%, and subject-level
weight selection scored 20.328%. Those results are recorded in
`research-data/mixed-domain-correction.json` and
`research-data/mixed-domain-subject-cv.json`. Mixing AST supervision into that
linear residual model did not provide a transfer gain here.

Current practical research candidate: a small summary-feature MLP trained with
endpoint and ratio losses, with a small seed ensemble only if runtime allows.
Keep ridge and endpoint-only MLP as controls. Do not claim that the ratio term
improves general accuracy until it wins on a larger independent scan cohort.

## RealDenseFace held-out check (recomputed)

After conversion `v' = 1-v`, the corrected cohort results are:

| Method | MAPE | Paired comparison |
|---|---:|---|
| Raw UVFaceFusion | 7.545% | — |
| Target-trained ridge, 13-subject LOSO | 6.107% | -1.438 pp vs raw; 95% CI [-3.614,+1.055] |
| Nested MLP | 7.822% | +0.277 pp vs raw; 95% CI [-2.476,+3.148] |
| Local patch refiner, 13-subject LOSO | 7.374% | -0.171 pp vs raw; 95% CI [-3.381,+3.831] |

No candidate is statistically better than raw UVFaceFusion. The local patch
refiner reduces RTMPose error, but the final ratio is already nearly as accurate
with the official dense model. On Pan Shot, the local patch reaches 25.889%,
worse than the Face Studio baseline at 16.338%. Older Huber/blend and
moment alignment, shrinkage and selective-correction ablations do not show a reliable gain; Huber and nested blend remain worse than ridge. Details are in
`docs/REALDENSEFACE_ENDPOINT_MAPPING_AUDIT.md`.

## Proposed next model

Use the small summary-feature endpoint MLP with a scan-supervised geometric
output:

1. For each view, compute the four 2-D landmark-to-mesh-projection residuals,
   normalized by face-box span. Add camera yaw, visibility, and detector
   spread. The compact local gradient descriptor tested below did not help.
2. Aggregate each endpoint's five-view residuals with mean, median, spread,
   and extrema. This preserves photo-order invariance and uses the tested
   summary representation.
3. Predict bounded 3D offsets for the four endpoints. Evaluate both endpoint
   and ratio losses so the target ratio directly affects training.
4. Measure nasal-width / inner-eye-width from corrected 3-D endpoints.

Fit the network and the endpoint-versus-ratio loss weight inside nested
subject-held-out folds. The deployed prediction is corrected geometry; report
the uncorrected and corrected ratio and correction magnitude for diagnosis.

## Experiments required before adopting it

Run one frozen comparison matrix with identical subject partitions:

| Candidate | Purpose |
|---|---|
| Raw UVFaceFusion | Strong reconstruction baseline |
| Fold-calibrated UVFaceFusion | Best AST-Face ratio baseline |
| Current permutation-invariant ridge endpoint head | Existing proposed method |
| Shared per-view set encoder | Already evaluated; negative Pan Shot transfer |
| Summary-feature MLP with endpoint + ratio loss | Tested; small uncertain Pan Shot gain |
| Local image crops | Compact gradient descriptor tested; no held-out gain |
| Uncertainty-weighted view summary | Tests view reliability after data expansion |
| Ratio-only head | Diagnoses scalar shortcut versus geometric correction |

Use nested subject-held-out AST-Face tuning, and leave-one-cohort-out Multiface
transfer. Report all cohort results separately, with MAPE, median, p90,
endpoint error, paired bootstrap intervals and failure counts. Use the same
five photos per subject and keep every view of a subject in one fold. Select
the final model only from inner folds; do not use Pan Shot, RealDenseFace or
other final transfer outcomes to select architecture or hyperparameters.

The present datasets are too small to justify a larger neural net. Keep the
summary MLP small, use nested subject folds, and keep ridge as the control.

## Evidence boundary

The comparisons above are executed local results. The summary-feature MLP,
ratio-aware loss, shared per-view encoder, robust reprojection optimizer, and
compact local gradient crop descriptor have been trained and scored. The crop
descriptor did not improve the held-out Pan Shot score. Learned appearance
embeddings and uncertainty prediction remain untested.
The current best observed single dataset number remains
UVFaceFusion plus training-fold calibration at 3.211% AST-Face MAPE; that is
calibration on AST-Face and is not evidence of real-photo generalization.

## Local appearance cue ablation

For each of the four endpoint crops in all five views, I extracted a frozen
2-by-2-cell, 8-bin gradient orientation histogram. Mean and standard deviation
across views were appended to the same 53 geometry features. Both variants
used the same Multiface scan-derived endpoint offsets, nested leave-one-subject-
out selection over the same ridge grid, and the same nine held-out Pan Shot
subjects.

| Input | Multiface nested LOSO MAPE | Pan Shot MAPE |
|---|---:|---:|
| 53 geometry features | 10.589% | 15.693% |
| Geometry + local gradient crops | 10.523% | 16.752% |

The crop change was -0.066 percentage points on Multiface and +1.059 points on
Pan Shot. The paired Pan Shot bootstrap interval for crop minus geometry was
[-1.313, 2.995] points. This compact appearance cue therefore provides no
evidence of an accuracy gain. Keep geometry-only as the control; do not add
these descriptors to the candidate. A learned appearance embedding would need
a larger scan cohort and a predeclared transfer test to justify its added
capacity. Exact predictions and per-subject scores are in
`research-data/endpoint-local-crop-cues.json`; the comparison is implemented
in `research/score_endpoint_crop_cues.py`.

## Face Studio research-code parity

`src/research/setInvariantEndpointHead.ts` now implements the measured
permutation-invariant ridge baseline in TypeScript: the same 53-feature order,
face-span-normalized residuals, training-fold feature scaling, unregularized
intercept, 12 outputs, and inner-eye-width-normalized endpoint offsets. The
model is exposed as research code and is not wired into the production
measurement flow; the available cross-domain evidence is not strong enough for
that change. `src/research/setInvariantEndpointHead.run.test.ts` checks feature
permutation invariance, training/prediction, ratio readout and five-view input
validation. Its synthetic prediction is locked to an independent Python ridge
result (ratio 0.6090025870282963). The focused Vitest run passed (3 tests), and
`npm run typecheck` passed.

## Ratio-aware MLP inference port

The strongest measured Pan Shot candidate is the five-seed, width-8 ratio-aware
endpoint MLP trained on the nine available Multiface scan subjects. I added a
Python checkpoint exporter and a research-only TypeScript inference module with
the same 53-feature input, tanh hidden layer, 12 endpoint outputs, and mean of
the five predicted ratios. Re-exported weights reproduce the Python Pan Shot
predictions for all nine subjects in the TypeScript parity test; the MAPE stays
13.2835%. The checkpoint and test require the locally available research data.
This is implementation parity, not independent evidence of accuracy: Pan Shot
has only nine subjects and the paired gain over the ridge correction remains
uncertain. The trained checkpoint is therefore kept research-only.

## Real-scan training-domain transfer test

I retested RealDenseFace-to-Pan-Shot transfer with corrected scan ratios. The
53-feature ridge selected lambda 100 by RealDenseFace-only subject-held-out
error (7.481%) and reached 27.460% on Pan Shot, only slightly better than raw
UVFaceFusion at 27.913% and far worse than Face Studio at 16.338%. Training-only
cohort-mass selection on Multiface and RealDenseFace chose the 25% Multiface /
75% RealDenseFace pool. It reached 23.412% on Pan Shot, still worse than the
Multiface-trained ratio-aware MLP at 13.284%. The corrected scan cohort does
not yet provide a transferable phone-photo accuracy gain. Full corrected
outputs are in `research-data/realdenseface-to-panshot.json` and
`research-data/pooled-scan-ratio-transfer.json`.

## Direct ratio head and domain routing refresh

I reran `research/score_endpoint_direct_ratio_head.py` with the current
Multiface, AST-Face, final Pan Shot and fresh Pan Shot cohorts. The direct
ratio head trained on Multiface scored 11.856% MAPE on the combined 15-person
Pan Shot set, compared with 15.366% for Face Studio. Sampling the scan-derived
reference intervals gave a mean paired change of -0.607 percentage points,
with a 95% interval of [-4.679, +3.734]. The point estimate is encouraging,
but this interval does not establish an improvement. Results differed across
the two phone sets: 14.334% versus 16.338% on final Pan Shot and 8.140% versus
13.908% on fresh Pan Shot.

The rerun retains one prediction and reference interval per subject. At the
reference midpoints, the direct head improves 12/15 subjects, with a paired
change of -3.510 points and a subject-bootstrap 95% interval of
[-6.782, +0.110]. That interval also crosses zero. The model therefore has a
promising point estimate across both capture sets, but the current cohort is
too small and its scan-reference uncertainty too wide to confirm a population
gain.

Transfer remains the failure mode. The Multiface-trained head scored 30.644%
on AST-Face, compared with 6.559% for raw UVFaceFusion. A nested AST-trained
head scored 3.269%, effectively tied with fold-calibrated UVFaceFusion at
3.210% (paired difference +0.060 points; 95% interval [-0.209, +0.346]).

I also tested separate Multiface and RealDenseFace experts with a router that
chooses the nearer source cohort in normalized feature space. It routed all
15 Pan Shot subjects to the RealDenseFace expert, producing 29.376% MAPE;
the Multiface expert alone scored 11.856%. The router identified the correct
source cohort on only 59.1% of held-out source subjects. It does not provide a
useful domain selection signal and should not be adopted.

Current decision: keep the direct ratio head research-only. It is the best
point estimate on these two small Pan Shot sets, but its paired interval
includes no gain, it fails on AST transfer, and other external cohorts also
show large regressions. The app has not yet been shown to reliably outperform
the current Face Studio pipeline across independent real-photo cohorts. The
machine-readable outputs are `research-data/endpoint-direct-ratio-head.json`
and `research-data/endpoint-direct-domain-routing.json`.

## Frozen ArcFace appearance cue check

The frozen `glintr100` ArcFace embedding was extracted from each of five
RTMPose-aligned views, averaged by subject, and added to the geometry feature
set. Embedding PCA and ridge settings were fitted inside training folds only.
Across the 15 Pan Shot subjects, geometry-only MAPE was 11.856%; geometry plus
ArcFace was 11.685%. The paired difference after sampling scan-reference
intervals was -0.057 percentage points (95% interval [-0.389, +0.298]); the
embedding variant had lower midpoint error for 7 of 15 subjects. Nested
Multiface MAPE changed from 7.065% to 7.042%, effectively no source-domain
gain. This is not evidence that ArcFace improves the model. Keep the embedding
out of the candidate until a larger scan-matched photo cohort supports it.
The run is reproducible with `research/score_endpoint_arcface_embedding.py`;
its predictions and fold settings are in the ignored
`research-data/endpoint-arcface-embedding.json`.

## Phone-domain supervised correction check

To measure whether the correction can learn the phone-photo bias when scan
labels come from the same capture domain, I ran nested leave-one-subject-out
on all 15 Pan Shot subjects. Lambda was selected inside each outer training
fold, and all five views of a subject stayed together. Direct correction
scored 10.927% MAPE, compared with 15.366% for Face Studio and 26.526% for raw
UVFaceFusion. The scan-reference-interval paired difference versus Face
Studio was -1.531 points with a 95% interval [-7.620, +5.478]. Fold-median
calibration scored 10.494%, so the learned head was not the best simple
correction in this cohort.

The two capture sets also failed to transfer consistently. Training on the
nine final Pan Shot subjects and testing on the six fresh subjects scored
15.364% versus 13.908% for Face Studio (paired interval [-9.141, +11.095]
points). Training on fresh and testing on final scored 12.579% versus 16.338%
(interval [-6.021, +5.994]). These small groups do not establish a gain in
either direction. This result suggests the correction can fit phone-domain
labels within a mixed cohort, but its value changes with capture set and
remains uncertain. The evaluator is
`research/score_endpoint_panshot_subject_cv.py`; output is in the ignored
`research-data/endpoint-panshot-subject-cv.json`.

### Phone-domain baseline correction audit

Because the fold-median calibration had a lower point MAPE than the learned
head, I reran it as a strict leave-one-subject-out baseline and compared it
directly with the frozen Face Studio outputs. For each held-out person, the
multiplier is the median truth-to-UVFaceFusion ratio among the other 14 people.
It reached **10.50% MAPE**, versus **15.37%** for Face Studio and **26.53%** for
raw UVFaceFusion. At reference midpoints, it won on 10/15 people and improved
mean error by 4.87 points, but the paired subject-bootstrap interval was
[-9.86, +0.55] pp. Sampling each person's annotated reference interval gave
-1.73 pp with a 95% interval of [-7.93, +5.35] pp. Thus even this strong
same-cohort point estimate does not establish an accuracy gain over Face
Studio, and the correction requires labels from other people in the same
phone domain. It is a development-domain control, not a ready-to-use model.
The audit is reproducible with `python research/audit_panshot_fold_median.py`;
its output is `research-data/endpoint-panshot-fold-median-audit.json`.

## Expanded scan-supervised endpoint model

I trained a residual landmark corrector from all **243** official
RealDenseFace-Ava256 train identities. Each subject has five fixed views. Its
54 inputs contain the raw UVFaceFusion ratio and five-view RTMPose-to-mesh
reprojection residual summaries, including a valid-view fraction. Its 12
outputs are normalized 3D shifts for the two nasal-wing and two inner-eye
endpoints; the final ratio is measured from the shifted points. A ridge
endpoint head and a training-only scalar multiplier are controls. This tests
whether scan supervision can correct the actual points that define the ratio,
instead of only adjusting the final scalar.

The official 13-identity RealDenseFace validation split and 15 Pan Shot phone
sets (nine final, six fresh) were excluded from model selection. All training
predictions came from the official UVFaceFusion model on the staged,
checksum-verified 1,215 images. Inference completed **243/243 subjects**, with
zero skipped subjects and no failed batches. The feature path retained all
subjects; 242 had five valid reprojection views and subject 85 had four after
one view fell below the 12-correspondence fitting threshold. Five-fold subject-disjoint
selection chose an MLP with width 8, weight decay 1.0 and ratio-loss weight
0.1. Ridge selected lambda 100; its fold MAPE was 5.122%, compared with 5.337%
for the selected MLP. Training used deterministic single-thread PyTorch; an
exact repeat matched the saved validation and Pan Shot MLP metrics.

| Method | RealDense validation MAPE (n=13) | Change vs raw | Pan Shot MAPE (n=15) | Change vs original Face Studio |
|---|---:|---:|---:|---:|
| Original Face Studio | — | — | **15.366%** | Reference |
| Raw UVFaceFusion | 7.545% | Reference | 26.526% | +11.160 pp (+72.63%) |
| Training-only scalar calibration | 6.955% | −0.590 pp (−7.82%) | **23.762%** | +8.396 pp (+54.64%) |
| Ridge endpoint correction | **6.814%** | −0.731 pp (−9.69%) | 23.878% | +8.512 pp (+55.39%) |
| Ratio-aware endpoint MLP | 7.230% | −0.315 pp (−4.17%) | 24.323% | +8.957 pp (+58.29%) |

On the 11 validation subjects with exact Face Studio replay-frame hashes, the
MLP scored **7.264%** versus **12.643%** for Face Studio (difference −5.379 pp,
paired subject-bootstrap 95% CI [−10.597, −0.980]). This is an in-domain gain
on that subset. Across all 13 validation subjects, the MLP's difference from
raw UVFaceFusion was −0.315 pp (95% CI [−1.993, +1.541]); it did not beat the
ridge or scalar controls, and those paired intervals also include zero.

On Pan Shot, the MLP improved over raw UVFaceFusion by 2.203 pp at the marked
reference ratios. The ordinary paired subject bootstrap CI was [−2.900,
−1.510] pp, but that treats the marked reference as exact. When each phone
subject's supplied reference interval is sampled, the MLP-minus-raw change was
−0.812 pp with 95% interval [−1.741, +0.481], which includes no gain. Against
the training-only calibration, the MLP was 0.561 pp worse at the point
references (paired CI [−0.035, +1.128]); its reference-interval-sampled
difference was +0.343 pp [−0.275, +0.813]. Against ridge, it was 0.446 pp
worse at the point references (paired CI [+0.006, +0.944]); the
reference-interval-sampled difference was +0.215 pp [−0.344, +0.577].

The scan-trained MLP is **not more accurate on phone photos than the existing
Face Studio method**: its 15-subject MAPE was 24.323% versus 15.366%, a
degradation of 8.957 pp (58.29% relative). The paired subject bootstrap
interval for that point-reference difference was [+6.507, +11.319] pp. The
reference-interval sensitivity interval was wider and crossed zero [+3.386
mean, 95% interval −2.125 to +7.737 pp], because Pan Shot ground truth comes
from sparse multi-view annotations. Both views of uncertainty are retained in
the JSON; the point estimate alone would overstate what the reference supports.

**Decision:** keep the MLP and ridge research-only. The endpoint model does
improve on Face Studio for one small, in-domain, exact-frame validation subset,
but ridge is better in the official validation set, calibration is better on
Pan Shot among the scan-trained controls, and the existing app remains clearly
better on the phone cohort. This experiment does not establish a new
phone-accurate model. The next accuracy experiment needs scan references from
the same phone capture domain; increasing model capacity on the current studio
scans is not supported by these results.

The result files are `research-data/realdenseface-243-train-model-selection.json`
and `research-data/realdenseface-243-comparison-summary.json`; the figure is
`docs/realdenseface-243-model-comparison.svg`. Reproduction uses
`research/run_dense_benchmark.py` and
`research/score_realdenseface_243_train.py`; paired summary/bootstrap code is
`research/summarize_realdenseface_243_results.py`. The inference used Python
3.11, PyTorch 2.11.0+cu128, CUDA 12.8, the pinned UVFaceFusion and Pixel3DMM
revisions, and an RTX 5050 Laptop GPU. Preprocessing took 595 s; official
reconstruction took 5,570 s across 31 batches of up to eight subjects. The
RealDenseFace scan registrations are automatic and may contain errors; its
studio capture geometry is not casual phone capture.

### Training-only development preview

To avoid inspecting official validation or Pan Shot labels while inference is
incomplete, `research/score_realdenseface_train_cv_preview.py` runs only the
five-fold CV on completed training meshes. The 185-subject preview
(`research-data/realdenseface-train-cv-preview-185.json`) scored the best MLP
at 5.649% MAPE and the ridge endpoint head at 5.440%. The preview is
exploratory: completion order is not random, it is not a final 243-subject
estimate, and it does not establish phone-domain transfer.

The preview exposed one sparse-view case: subject 85 had only eight usable
non-target UV correspondences in view 0, while its other four views had 126
each. The endpoint feature extraction now has an opt-in missing-view path: it
excludes cameras below the 12-point fitting threshold, summarizes the valid
views, and records the valid-view fraction. Subject 85 now produces a finite
54-element training feature from four views and remains in the training set.
The default behavior of other research callers is unchanged. This handles
missing view evidence; it does not fill in the absent view or guarantee that
the four-view estimate is accurate. The final scorer applies this path
consistently to train, validation and phone rows.
The training-only preflight command is `python research/score_realdenseface_train_cv_preview.py --prepare-only`.
At 202 completed meshes, it retained all 202 training rows: 201 had five
usable views and subject 85 had four. The output is
`research-data/realdenseface-train-feature-preflight-202.json`.

### Nested training-only comparison

The selected-candidate CV scores above reuse folds for hyperparameter
selection, so they are development scores rather than unbiased estimates of
candidate performance. `research/score_realdenseface_nested_cv_preview.py`
selects ridge regularization and MLP settings inside each outer training fold,
then scores the outer subjects. It reads no official validation or Pan Shot
data.

On the 229 completed training subjects, nested outer-fold results were:

| Training-only nested OOF method | MAPE |
|---|---:|
| Raw UVFaceFusion endpoint ratio | 5.645% |
| Scalar calibration fit within each training fold | 5.299% |
| Ridge endpoint-offset head | 4.999% |
| Five-seed MLP endpoint-offset head | 5.325% |

The paired MLP-minus-ridge difference was +0.327 pp (subject-bootstrap 95%
interval [+0.103, +0.554]); MLP had lower error for 101/229 subjects. Ridge
regularization selected lambda 100 in all five outer folds, while selected MLP
width, weight decay and ratio-loss weight varied. This favors a strongly
regularized linear endpoint correction within this incomplete studio subset.
It is not phone-domain evidence, and the bootstrap conditions on these fixed
outer-fold fits. The inference-order subset may also be unrepresentative of
the complete official train split.

Machine-readable predictions and fold selections are in
`research-data/realdenseface-nested-train-cv-preview-229.json`.

## RealDenseFace Ava-256 partial-cohort preview (superseded)

To test whether broader scan supervision can help the dense UV readout, I
trained a ratio-aware endpoint MLP on the currently completed UVFaceFusion
meshes from the official 243-identity Ava-256 training split. At this preview
stage, 177 identities had usable five-view features; one completed mesh
(subject 85) had too few non-target UV observations for camera estimation and
was excluded with its reason recorded. Five-fold subject-disjoint CV selected
the width-16, decay-10, ratio-weight-10 model (5.763% CV MAPE). Model choice
used training folds only. The official 13-identity validation split and the
15 eligible Pan Shot subjects (final plus fresh captures) remained outside
selection.

| Held-out cohort and method | MAPE |
|---|---:|
| Ava-256 validation, raw UVFaceFusion | 7.545% |
| Ava-256 validation, training-only scalar calibration | 6.891% |
| Ava-256 validation, ridge endpoint head | 6.220% |
| Ava-256 validation, selected five-seed MLP | 6.255% |
| Same-frame Face Studio, 11 validation identities | 12.643% |
| Same-frame selected MLP, those 11 identities | 6.405% |
| Pan Shot, original Face Studio | 15.366% |
| Pan Shot, raw UVFaceFusion | 26.526% |
| Pan Shot, selected five-seed MLP | 23.217% |

On the 11-subject exact-frame validation intersection, the MLP improved on
Face Studio by 6.24 percentage points (paired bootstrap 95% interval
[-12.39, -1.28]). On all 13 official validation identities, its 1.29-point
gain over raw UVFaceFusion was uncertain ([-3.45, +0.92]); it was effectively
tied with the ridge head at +0.04 points ([-0.81, +0.86]). On Pan Shot, it
improved the raw dense readout but remained 7.85 points worse than original
Face Studio; the reference-interval-sampled difference was +3.03 points
([-1.95, +6.97]).

This earlier partial-cohort run is retained as history and is superseded by
the complete deterministic 243-subject analysis above. Preview output is
`research-data/realdenseface-243-train-model-selection-preview-177.json`; the
The partial output records its incomplete cohort and must not be used for the
final recommendation.

## Cross-capture phone adaptation preview

I tested whether the scan-trained ratio head becomes more useful after adding
labels from one Pan Shot phone capture set. The direct log-ratio head was
trained with balanced total weight for 177 valid RealDenseFace scan subjects
and the source phone set. Regularization was selected by leave-one-subject-out
evaluation within that source set. The other Pan Shot capture set remained
held out. Face Studio, raw UVFaceFusion and the scan-only head were scored on
the exact held-out subjects; comparison intervals sample each subject's
reference interval.

| Train labels then test phone set | Scan-only head | Scan + phone head | Face Studio | Adapted head vs Face Studio, interval mean [95% CI] |
|---|---:|---:|---:|---:|
| Final (9) → fresh (6) | 21.86% | 11.15% | 13.91% | -0.51 pp [-3.35, +2.94] |
| Fresh (6) → final (9) | 25.42% | 16.75% | 16.34% | +0.07 pp [-2.10, +2.47] |

Phone labels sharply improve on the scan-only direct head and reduce its
transfer error toward Face Studio. They do not establish a reliable gain over
Face Studio: both paired intervals cross zero, and the direction changes with
the capture set. The experiment is also small and the Pan Shot reference comes
from sparse triangulation or approximate depth measurements. It supports
phone-domain adaptation as a candidate, but not a replacement model. Exact
outputs are in
`research-data/realdenseface-panshot-cross-capture-adaptation.json`; the
reproducer is `research/score_realdenseface_panshot_transfer.py`.

### Re-run with all 243 scan-training subjects

The cross-capture adaptation was rerun from the full 243-subject feature cache
and saved separately to preserve the earlier preview. Final-to-fresh
adaptation scored 11.169% on the six fresh subjects versus 13.908% for Face
Studio; the reference-interval-sampled paired delta was -0.505 pp with 95%
interval [-3.346, +2.930]. Fresh-to-final adaptation scored 16.778% on nine
subjects versus 16.338% for Face Studio; the interval-sampled delta was +0.080
pp [-2.029, +2.182]. Neither direction confirms improvement. The blend chose
weight 1.0 in the first direction and 0.85 in the second, so the result does
not support a universal phone-adaptation policy.

The report is `research-data/realdenseface-panshot-cross-capture-adaptation-243.json`.
It uses training labels from one Pan Shot capture set and scores the other;
these two phone sets have already been examined in earlier experiments, so
this remains a repeated small-cohort transfer check.

### Scan-trained SHeaP ratio correction

I evaluated the released SHeaP paper checkpoint on the same five-view sets as
the scan-supervised RealDenseFace experiment. The inference runner now accepts
the staged RealDenseFace manifests and verifies the exact five input image
hashes per subject. A small ridge correction was trained only on the 243
official scan-training subjects, using the five per-view SHeaP ratios and
their cross-view spread. Alpha was selected in nested subject CV.

| Evaluation | Raw SHeaP | Scan-trained correction | Face Studio |
|---|---:|---:|---:|
| Training subjects, nested 5-fold CV (n=243) | 15.077% | 5.838% | — |
| Official scan validation (n=13) | 13.777% | 7.570% | — |
| Phone captures (n=22) | 37.324% | 26.126% | 15.296% |

The correction improves over raw SHeaP on phones, but remains materially worse
than Face Studio. Its point-reference paired difference from Face Studio is
**+10.829 pp** (subject bootstrap 95% CI [+9.112, +12.218]). Sampling each
phone reference uniformly inside its broad annotated interval gives a mean
delta of +4.151 pp with central 95% interval [-0.610, +8.141]. Thus the
interval-aware comparison is uncertain, while the point estimate strongly
favors Face Studio. SHeaP's neutral shape prior and scan-domain correction do
not transfer well enough to replace the existing method.
The point-estimate gap also appears in each capture subset: corrected SHeaP
MAPE is 26.948% vs 15.147% for Face Studio on the original Pan Shot (n=7),
24.125% vs 13.908% on fresh (n=6), and 26.820% vs 16.338% on final (n=9).

On the scan-referenced MultiFace captures, the same frozen model scored
12.294% MAPE across the eight subjects with both SHeaP and Face Studio
predictions. Raw SHeaP was 25.645% and Face Studio was 10.509%; corrected
SHeaP minus Face Studio was +1.785 pp (subject-bootstrap 95% CI [-3.131,
5.563]). Per-cohort corrected SHeaP was 7.150% vs 5.257% on holdout (n=2),
6.731% vs 5.817% on expansion (n=2), 30.107% vs 22.713% on fresh-v1 (n=2),
and 5.187% vs 8.248% on fresh-v2 (n=2). These very small cohort results are
mixed and do not establish a general improvement. MultiFace measurements use
scan-based references and are more directly relevant geometrically than the
Pan Shot midpoint estimates, but eight subjects are not enough to rank methods
reliably.

I then tested a log-space blend between Face Studio and the scan-trained SHeaP
correction with leave-one-MultiFace-cohort-out selection. Weights were chosen
on the other three cohorts and applied to the two held-out subjects. This
reduced pooled MultiFace MAPE to 8.246% from Face Studio's 10.509%, but the
paired subject-bootstrap interval was [-5.023, +0.643] pp. The mean selected
SHeaP weight was 0.425. Frozen at that weight and transferred to the separate
Pan Shot phone cases, the blend scored 19.591% versus Face Studio's 15.296%
(point-reference difference +4.294 pp; reference-interval-sampled difference
+1.516 pp with 95% interval [-0.672, +3.416]). The apparent MultiFace gain
therefore does not transfer to the phone cohort. This supports keeping
cohort-specific results distinct and rejects a universal SHeaP blend.

Reproduce with `python research/run_sheap_ratio.py --capture
research-data/realdenseface-av256-train`, the corresponding validation command,
then `python research/score_sheap_scan_transfer.py`. Results and per-subject
predictions are in `research-data/sheap-realdenseface-scan-transfer.json`.

### Blend SHeaP with the scan-trained endpoint MLP

I also blended the scan-trained SHeaP correction with the selected endpoint
MLP. The SHeaP weight was selected only on the matched 243-subject
RealDenseFace training OOF predictions (0.43). This lowered the scan OOF
point estimate from 5.337% for the endpoint MLP to 4.934%; on the official
13-subject validation set it reached 6.831% versus 7.230% for the MLP, with
paired difference -0.399 pp (95% subject-bootstrap interval [-1.964,
+0.891]). The validation gain is uncertain.

On the 15 Pan Shot subjects, the frozen blend reached 24.933% MAPE, worse
than the endpoint MLP at 24.323% and far worse than Face Studio at 15.366%.
The blend-minus-MLP paired interval was [+0.045, +1.229] pp; the interval-
sampled blend-minus-Face-Studio difference was +3.531 pp with 95% interval
[-2.085, +8.177]. Dense-prior fusion therefore did not improve phone transfer.
The endpoint MLP candidate itself was selected on the same scan folds used
for its stored OOF predictions, so the training OOF blend score is optimistic;
the disjoint validation and Pan Shot numbers are the relevant checks.

Reproduce with `python research/score_sheap_scan_transfer.py` followed by
`python research/score_scan_model_ensemble.py`. Full subject mappings and
comparisons are saved in `research-data/realdenseface-scan-model-ensemble.json`.

This also tests the related hypothesis that dense SHeaP shape cues complement
the endpoint MLP. The scan-selected weight gave a small validation point gain,
but worsened Pan Shot relative to the endpoint MLP and Face Studio. The
current evidence therefore does not support deploying either the SHeaP head or
its blend as a phone correction.

I also selected a geometric blend with Face Studio using only source-capture
leave-one-out predictions. Final-to-fresh selected full weight on the adapted
head; fresh-to-final selected 0.80. On final, the blend scored 16.68% versus
16.34% for Face Studio, with an interval-sampled difference of +0.05 points
([-1.70, +1.96]). It does not change the conclusion: a training-only blend
does not deliver a confirmed phone-domain improvement.

## Spatially adaptive full-mesh correction ablation (2026-12-23)

I tested a per-vertex blend field for the RealDenseFace scan-supervised whole-shape corrector. The field was estimated from five-fold cross-fitted training residuals and its shrinkage/smoothing setting was selected using a second training-only split. It selected unsmoothed, full per-vertex adaptation. Training OOF error changed from 3.505 to 3.472 mm, but on the 11 untouched validation scans, surface error changed only -0.068 mm versus the global-alpha correction (95% CI [-0.154, +0.014]) and ratio MAPE worsened by 0.240 pp ([-1.003, +1.464]). UVFaceFusion remains substantially better on ratio MAPE (7.823% vs 11.992%). This ablation is rejected as a demonstrated improvement. See `docs/REALDENSEFACE_SPATIAL_SHRINKAGE_ABLATION.md`.

Next candidate: add image-conditioned per-view local evidence (view residuals, visibility, and dense UV/depth confidence) to shape correction, while retaining the coordinate-only model as control. The scientific reason is the observed failure of a coordinate-only global/per-vertex field to make validation gains; the risk is that screen-space priors can be miscalibrated or inconsistent across views. Keep all model selection on the 232 official training identities and reserve the 11 complete validation identities for a frozen comparison.

## View-omission uncertainty ablation (2026-12-23)

I tested whether per-vertex instability across five leave-one-view-out fusions could tell the scan-trained shape model where to correct. The XYZ-standard-deviation feature head scored 4.315 mm training OOF error; the simpler per-vertex magnitude head, selected at ridge 10, scored 3.776 mm. The coordinate-only rank-50 control scored 3.512 mm. On the 11 untouched validation scans, the selected uncertainty model was effectively tied with the control for fixed-anchor surface error (43.017 vs 43.027 mm; paired delta -0.010 mm, 95% CI [-0.146, +0.114]) and nose ratio MAPE (11.600 vs 11.752%; delta -0.153 pp, 95% CI [-1.612, +1.337]). It did not close the ratio gap to UVFaceFusion (7.823%). This is a negative result: view-omission sensitivity did not predict scan residuals reliably. Full details are in `docs/REALDENSEFACE_VIEW_UNCERTAINTY_ABLATION.md`.

## Dense UV confidence and calibrated triangulation (2026-12-23)

The per-vertex UV residual/spread/support cues were weaker than the coordinate-only model in five-fold subject-held-out selection (best mean vertex error 4.045 mm for UV-mean and 4.899 mm for all features, versus 3.562 mm for coordinates). With RealDenseFace camera calibration, direct triangulation covered about 95% of validation vertices and reached 43.293 mm fixed-anchor surface error, but ratio MAPE was 13.902% versus 7.823% for UVFaceFusion. Its scan-trained XYZ/magnitude displacement cue was also rejected in CV; the coordinate-only model remained best. Thus calibrated dense correspondences are a valuable local geometry diagnostic but have not improved the joint mesh/ratio result. Full protocols and outputs are in `docs/REALDENSEFACE_DENSE_UV_CONFIDENCE_ABLATION.md` and `docs/REALDENSEFACE_CALIBRATED_UV_TRIANGULATION.md`.
## Nasal weighting follow-up (RealDenseFace)

The nose-local confidence ablation in `REALDENSEFACE_NASAL_WEIGHT_REFINEMENT.md` rejects every nonzero weight on the 232 training scans. Weight 0 remains the selected visibility/smooth baseline. Its 11-scan validation score is 44.313 mm whole-face surface error and 9.919% nose-width ratio MAPE; UVFaceFusion is 43.543 mm and 7.823%. The ratio gain over raw Face Studio does not establish superiority over UVFaceFusion, and mapped-topology component errors show a length/width/height/depth trade-off.

Literature check: REALY (ECCV 2022) provides scan-derived topology-consistent faces, nose masks and region-wise evaluation, but its portrait inputs are rendered from scans. NoW is an important real-image benchmark but does not release test scans for local direct comparison. NeRSemble evaluates real captured images against multi-view-stereo point clouds; access and cohort compatibility require a separate check. The 2025 modular metric study warns that ICP-based estimators may change rankings. Keep fixed-anchor primary metrics for the current cohort and add regional nose surface metrics only when a validated nose mask/correspondence is available.

Next method hypothesis: learn a smooth, subject-disjoint local nose correction from scan-supervised residuals, with separate width, length, height and depth targets and an explicit whole-face geometry guard. Select hyperparameters inside the 232-person training set; evaluate once on the 11 validation subjects. The earlier AST-Face smooth blend improved ratio slightly but worsened nose length and height, so report each component and the nose region rather than optimize ratio alone.

## Smooth nasal blend follow-up (RealDenseFace)

I tested that local blend using five-fold subject-held-out predictions from the selected rank-50 ridge-10 scan correction. Across 20 combinations of mask sigma and raw-mesh retention, the joint geometry-guarded four-measurement objective selected zero raw retention. A small setting reduced width error slightly but raised depth and local surface error. The held-out mesh and ratios therefore remain exactly the global correction result. See `docs/REALDENSEFACE_SMOOTH_NASAL_BLEND.md`.

## Learned nasal residual follow-up (RealDenseFace)

The next learned local residual model used nested subject-held-out residual targets to avoid training stage two on in-sample global-correction errors. On 324 train-selected candidates, the joint candidate slightly reduced OOF four-distance MAE while preserving whole-face and nose-region error. On the 11 validation scans, however, it worsened whole-face surface error by 0.036 mm and width-ratio MAPE by 0.229 pp versus the global correction. Against UVFaceFusion the surface point estimate is 0.477 mm lower, but its paired interval crosses zero; ratio MAPE is 4.008 pp higher, also with a wide interval. Mapped width, length, height and depth MAEs all improved slightly, but that did not translate to the external scan-derived ratio. This is a measurement-reference warning, not a competitive win. Full result: `docs/REALDENSEFACE_LEARNED_LOCAL_NASAL_RESIDUAL.md`.

The new scorer quantifies that warning: mapped-topology target ratios differ from scan-derived reference ratios by 8.514% MAPE on the same validation subjects (mean ratios 1.118 vs 1.042). The learned correction is 6.036% from the mapped ratio but 11.601% from the scan-derived ratio. These labels need direct landmark reconciliation before measurement-supervised ratio fitting can be trusted.

## Direct scan-anchor supervision (RealDenseFace)

I traced the mismatch and changed the 468-point training targets so the four indexed measurement endpoints use the exact scan-atlas anchors; all other vertices keep the registered-surface targets. This is selected with the frozen rank-50/ridge-10 model and five-fold subject-held-out training. OOF scan-anchor ratio MAPE falls from 9.407% to 6.505%, while whole-vertex error remains 3.562 vs 3.565 mm. On the 11 held-out subjects, ratio MAPE falls from 11.601% to 8.752%, with surface error essentially tied at 43.019 vs 43.031 mm. UVFaceFusion remains at 7.823% ratio MAPE; paired intervals are wide and cross zero. This is the strongest current direction because it removes a demonstrated endpoint target mismatch, but it is not yet a significant competitive win. Full protocol and caveats: `docs/REALDENSEFACE_ANCHOR_CORRECTED_SUPERVISION.md`.

Follow-up train-only rank/penalty selection chose rank 75/ridge 10 (OOF ratio 6.354%, whole error 3.555 mm) but generalized worse than the fixed rank-50/ridge-10 control: validation ratio 10.053% vs 8.752%, surface error 43.034 vs 43.019 mm. This is not a successful tuning gain; it shows the need for more independent validation subjects or nested selection.

## Cross-cohort image-appearance calibration

I also tested a low-dimensional image-style model using per-view dimensions,
grayscale quantiles, saturation, sharpness and edge fraction. It predicts a
log-ratio correction, with ridge strength selected by leaving each entire
capture cohort out. This is not a learned visual embedding; it is a compact
photometric and capture-style summary. Across all 131 capture rows, pooled
MAPE rose from 13.779% for the original estimate to 27.680%. AST-Face rose
from 14.201% to 32.102%, and the 11-subject RealDenseFace validation cohort
from 11.145% to 16.331%. All four two-subject MultiFace cohorts also worsened.
Pan Shot changed only slightly (final: 16.064% to 15.987%; fresh: 13.640% to
13.155%). This is not a cross-domain accuracy improvement, so do not use
image-style statistics as a correction signal. Scores are in
`research-data/appearance-conditioned-ratio-calibration.json`; runner:
`research/score_appearance_conditioned_ratio.py`.

This result and the local-gradient ablation weaken the case for adding
appearance features to the current small scan-supervised model. They do not
test a pretrained semantic image embedding or dense image-to-surface
correspondence model. Such a candidate needs subject-held-out training and a
capture-cohort-held-out comparison against the geometry-only endpoint head
before its extra capacity is justified.

## Direct scan-anchor phone transfer

The direct scan-anchor correction above was transferred unchanged to the two
Pan Shot phone cohorts using the same Python PCA/ridge scorer as the selected
RealDenseFace validation model. Its ratio MAPE rose from 15.355% to 24.063% on
the nine-subject final cohort and from 13.226% to 19.676% on the six-subject
fresh cohort. None of nine final subjects and one of six fresh subjects
improved against the point reference. Reference-interval sensitivity
intervals crossed zero, so the triangulated phone labels remain uncertain,
but the point result is a strong negative transfer. This correction is a
RealDenseFace-domain supervision improvement, not a phone reconstruction
improvement. The exact protocol and outputs are in
[`REALDENSEFACE_ANCHOR_CORRECTED_SUPERVISION.md`](REALDENSEFACE_ANCHOR_CORRECTED_SUPERVISION.md).

## Anchor-corrected mesh transfer to 3dMDLab

The frozen RealDenseFace direct-anchor models also failed on the four-person, two-view 3dMDLab scan pilot: rank 50/ridge 10 scored 10.959% ratio MAPE and 12.537 %IWD nose-surface error, versus raw Face Studio at 6.824% and 8.146. UVFaceFusion scored 9.202% and 7.476. Do not transfer this model to new capture settings as a claimed improvement; diagnose the view-count and dataset shift on larger independent scans first. Details and per-subject meshes are in `REALDENSEFACE_ANCHOR_CORRECTED_SUPERVISION.md`.

## Corrected-target dense UV cue ablation

I reran the per-vertex image-conditioned UV reliability experiment after fixing scan-anchor endpoint supervision. Across 12 configurations, coordinate-only rank 50/ridge 10 remained the training-CV winner (3.565 mm OOF whole-vertex error; 6.505% OOF scan-anchor ratio MAPE). Mean UV residual cues scored at best 4.048 mm; all four confidence cues scored at best 4.901 mm. The selected validation mesh exactly matches the corrected-target coordinate control: 43.019 mm surface error and 8.752% ratio MAPE. UVFaceFusion has 43.543 mm and 7.823%. This rejects the tested UV-reliability features as useful predictors of scan residuals, while leaving richer pixel-aligned geometry priors untested. The results and mesh outputs are documented in `REALDENSEFACE_ANCHOR_CORRECTED_SUPERVISION.md`.

## Direct dense-shape cues: matched validation gain, failed external geometry

A stronger image-conditioned input cue than the old UV reliability summaries is the actual UVFaceFusion mesh mapped onto Face Studio's 468-point topology. I fitted rank-50 scan-target regressors with Face Studio PCA coefficients alone, plus the projected dense shape or its residual from Face Studio. Input shape/mode and ridge were selected using five-fold subject-held-out CV on 232 RealDenseFace training identities, against the direct-anchor-corrected scan targets. No validation subject entered selection. The selected mode was coordinates plus dense shape, ridge 100: 2.933 mm OOF whole-vertex error and 4.338% OOF ratio MAPE, versus 3.565 mm and 6.505% for coordinate-only ridge 10.

On the 11 held-out RealDenseFace validation identities, the selected mesh scored 42.586 mm surface error and 4.761% ratio MAPE, versus 43.019 mm and 8.752% for the coordinate-only direct-anchor control. Against UVFaceFusion the paired correction deltas were -0.957 mm surface error (95% CI [-1.637, -0.248]) and -3.062 pp ratio MAPE (CI [-5.912, -0.166]). Both point estimates and intervals favor the selected corrector on this same-domain validation split. Its output exports the full 468-vertex mesh and measurements derived from those vertices.

The frozen model failed to transfer its geometric gain to the independent two-view 3dMDLab scan pilot. Nose surface error rose from 8.146 to 10.403 %IWD, with paired difference +2.256 [1.501, 2.992]; central-face error also rose by +5.192 [2.999, 7.385]. Ratio MAPE was 6.858% versus 6.824% for Face Studio, a near tie. Against UVFaceFusion the model had a favorable ratio point estimate but worse nose surface. Thus the experiment produces a promising scan-held-out gain in the matched five-view domain, but does not meet the larger objective of robustly beating competitors across capture settings. It must not be described as universally superior or production-ready.

The result points to the next experiment: recreate the train and validation fusions with a fixed two-view input protocol, use the same view count for the dense baseline and corrector, and test the frozen two-view model on scans not used in selection. Keep the full nose geometry metrics and ratios together. Artifacts: `research/score_realdenseface_dense_surface_shape_cues.py`, `research-data/realdenseface-anchor-corrected-dense-shape-cues-predictions.json`, `research-data/realdenseface-anchor-corrected-dense-shape-cues-surface-score.json`, and the 3dMDLab transfer files named above.

The selected dense-shape correction improves the matched 11-subject RealDenseFace validation scores over both coordinate-only correction and UVFaceFusion, but its independent 3dMDLab two-view transfer worsens nose and central-face surface errors. Keep the method as a same-domain research candidate; the next test must train on a matched two-view protocol and retain the external scan cohort as a frozen test.
