# Counterfactual view supervision: first executable result

## Protocol correction (24 December 2026)

The first alternative-view runner accidentally constructed some candidates with
six photos. The generators were fixed so every candidate is exactly four
context photos plus one replacement photo (31 candidates per subject), and all
affected training, validation, oracle, selector, regional, control, and mixed-
domain runs were rerun. The values below are the corrected five-photo results;
the earlier six-photo values must not be cited.

## What was executed

`research/run_realdenseface_view_subset_scan_ablation.mjs` was rerun on the
existing RealDenseFace-Ava256 protocol. It evaluated all 26 non-empty subsets
of the same five synchronized phone views for 232 official training subjects
and 11 held-out validation subjects. Every subset used the frozen Face Studio
landmarks and production `fuseShape` path. No weights were fitted and no
validation target was used to create predictions.

`research/score_counterfactual_view_oracle.py` then compared each prediction
with the registered 468-point scan target. It reports ratio absolute percentage
error (APE) using the existing four canonical anchor vertices and full-mesh
RMSE in millimetres. The per-subject oracle is an upper bound: it chooses the
best subset after seeing the target and therefore cannot be deployed.

## Measured result

| split | fixed five-view ratio APE | ratio oracle APE | oracle gain | fixed five-view mesh RMSE | geometry oracle RMSE | oracle gain |
|---|---:|---:|---:|---:|---:|---:|
| train (n=232) | 12.121% | 5.358% | 6.763 percentage points | 10.546 mm | 9.542 mm | 1.004 mm |
| validation (n=11) | 14.950% | 7.664% | 7.286 percentage points | 10.937 mm | 9.699 mm | 1.238 mm |

The ratio oracle improved every held-out subject. The geometry oracle also
improved every held-out subject. The validation bootstrap 95% interval for the
ratio gain was [5.804, 8.752] percentage points; for geometry gain it was
[0.965, 1.544] mm. These are oracle intervals, not a claim about a trained
model.

## Train-fold-only policy check

`research/evaluate_train_selected_subset.py` selected one candidate using only
training-fold mean error and froze it before validation. The ratio-selected
candidate was `0-4` (two of the five existing views), giving 11.490% validation
ratio APE versus 14.950% for the five-view baseline (3.460 points, 23.15%).
The geometry-selected candidate was `0-1-2-3`, giving 10.428 mm versus 10.937
mm (0.510 mm, 4.66%). Only 8/11 validation subjects improved under either
fixed policy. This is a diagnostic, not the proposed final method, because it
changes the number of input views and uses a single global subset.

## Interpretation and next gate

The experiment passes the feasibility gate: view choice contains measurable
anatomical information beyond the fixed five-view fusion. It does not yet
demonstrate a new five-photo model. The current runner has only the original
five captured images, so the 26 candidates are omissions of those images rather
than replacements with new camera angles. A valid five-photo contribution now
requires extracting the remaining RealDenseFace camera views, running the same
landmark detector on them, and creating four-view-context/alternative-fifth-
view candidates. The learned selector must be trained on the 232-subject fold,
locked before the 11-subject validation fold, and compared against the fixed
five-view baseline and UVFaceFusion under the same ratio and surface metrics.

## Executed five-photo extension

The next gate was completed. All 13 validation identities were staged with all
24 calibrated camera images (312 images total). The pinned Face Studio
MediaPipe detector was run on every image. When full-frame detection failed, a
single 1.4x calibrated face-box crop retry was used and mapped back to full-image
coordinates. The same protocol was applied to 243 training identities after
staging six additional cameras per identity (2,673 images total). Failed
extreme-profile detections were excluded from candidate construction; the
original five-view baseline remained the fixed comparison whenever its five
detector outputs were available.

For each subject, the alternative runner created five four-view contexts (one
for each omitted baseline view) and up to six alternative fifth views per
context. Every evaluated candidate therefore still used exactly five photos.
The corrected validation run contains 31 candidates per subject (one baseline
plus 30 replacements); the training run uses the same candidate design where
the detector supplied enough valid alternatives.

| validation method (n=11) | ratio APE | full-mesh RMSE |
|---|---:|---:|
| Fixed five-view Face Studio | 14.950% | 10.937 mm |
| Learned selector: ExtraTrees (locked by grouped train CV) | **13.267%** | **10.078 mm** |
| Target-informed five-photo oracle | 10.294% | 9.661 mm |
| Learned selector change vs fixed | −1.684 pp (−11.26%) | −0.859 mm (−7.86%) |

The learned selector was trained only on the 232-subject training fold. Its
features are predicted mesh geometry, detector-landmark statistics, and the
fusion engine's target-free mean cross-view reprojection residual; it does not
read the registered scan target at inference. Five-fold subject-grouped
training CV selected ExtraTrees over HistGradientBoosting for both ratio and
geometry objectives. The validation result is therefore a genuine held-out
test of the locked selector, although the sample is still only 11 identities.
The ratio selector improved 10/11 validation subjects and the geometry selector
improved 6/11. The exploratory HistGradientBoosting row (13.991% ratio APE)
is retained in the JSON but is not used as the primary result because it was
not selected by training-fold CV. The target oracle remains an upper bound, not
a deployable result.

The primary selector improved ratio APE on 9/11 validation subjects and geometry
RMSE on 10/11. The ratio result is promising but statistically uncertain at
this small validation size; the geometry result is more consistent in this
cohort.

Five fixed ExtraTrees seeds gave ratio APE 12.455–13.396% (mean 13.047%, SD
0.367%), so the 13.267% primary run is not a single-seed anomaly. The seed
report is `research-data/realdenseface-counterfactual-selector-seed-sensitivity.json`.

The paired plot is [counterfactual-view-selector-validation.png](../research-output/counterfactual-view-selector-validation.png).

## Regional utility diagnostic: the central hypothesis is supported

Before treating global ratio selection as evidence for anatomy-specific utility,
I scored the same candidates against four fixed landmark groups: nose, eyes,
mouth, and jaw. For each group, a target-informed oracle selected the best
candidate independently. This is a diagnostic upper bound; the reference is
never available to the deployed selector.

| validation region | fixed five-view RMSE | regional oracle RMSE | oracle gain |
|---|---:|---:|---:|
| Nose | 5.714 mm | 4.663 mm | 1.052 mm |
| Eyes | 2.538 mm | 2.361 mm | 0.177 mm |
| Mouth | 13.785 mm | 10.176 mm | 3.609 mm |
| Jaw | 19.914 mm | 16.055 mm | 3.859 mm |

The regional oracle chose different candidates for at least two regions in
100% of the 11 validation subjects (100% of the 232 training subjects). This
directly supports the paper's central hypothesis: the photograph that helps one
anatomical region is generally not the photograph that minimizes error in every
other region. A global attention weight or a single whole-face residual cannot
represent this trade-off.

The next model should therefore predict a vector of regional utilities and fuse
regional features separately, rather than predict one scalar candidate score.
The result is an oracle feasibility result, not evidence that a deployable
regional model will generalize. The full per-candidate diagnostic is in
`research-data/realdenseface-regional-counterfactual-utility.json`, generated
by `research/score_regional_counterfactual_utility.py`.

### First learned regional predictor: mixed result

I trained one ExtraTrees utility predictor per region using only the 232
training identities and applied it to the 11 validation identities. I tested
both absolute regional RMSE labels and relative labels (candidate error minus
that subject's baseline error).

| Region | Fixed baseline | Absolute model | Relative-utility model |
|---|---:|---:|---:|
| Nose | 5.714 mm | **5.521 mm** | 5.595 mm |
| Eyes | 2.538 mm | 4.054 mm | 3.777 mm |
| Mouth | 13.785 mm | **10.749 mm** | 11.110 mm |
| Jaw | 19.914 mm | **17.273 mm** | **16.803 mm** |

The corrected absolute predictor improves nose by 0.193 mm, mouth by 3.036 mm,
and jaw by 2.641 mm, but worsens eyes by 1.516 mm. Relative-utility labels
slightly improve nose and jaw selection but still worsen eyes. A pose-aware camera-
calibration ablation produced nose 5.821 mm, eyes 4.181 mm, mouth 10.630 mm,
and jaw 16.743 mm; it is diagnostic only because calibrated rig-pose features
are not available from an ordinary phone capture.

The learned regional model successfully predicts useful mouth and jaw
replacements, but it does not yet predict eye or nose utility reliably. This is
an important negative result: the regional oracle is not enough; the utility
representation and training objective are inadequate for the ratio-critical
nose/eye regions. The ratio head should therefore remain the global selector
until a nose/eye-specific predictor passes a locked validation test. The output
is `research-data/realdenseface-regional-counterfactual-selector-results.json`,
generated by `research/train_regional_counterfactual_selector.py`.

### Utility predictability audit

The oracle result alone could still be explained by an unlearnable target-side
effect. I added `research/evaluate_counterfactual_utility_predictability.py` to
test this directly. It uses the same 232/11 identity split, five-fold grouped
out-of-fold training, the same ExtraTrees capacity, and three feature controls:
the full target-free candidate vector, the three mesh/anchor features, and the
cross-view residual alone. It reports candidate-level Spearman correlation and
within-subject ranking accuracy, then locks the model on all training identities
for the 11 validation identities. A shuffled-label negative control is included.

The locked full-vector model produced these validation selection changes (mm):

| Region | Full-vector gain | Candidate Spearman | Interpretation |
|---|---:|---:|---|
| Nose | +0.152 | 0.672 | weak positive signal; not deployment-ready |
| Eyes | −1.712 | 0.550 | predictor selects harmful candidates |
| Mouth | +3.114 | 0.709 | useful regional signal |
| Jaw | +2.122 | 0.645 | useful regional signal |

The anchor-only control was also positive for nose, mouth and jaw and did not
rescue eyes. The current representation therefore predicts broad candidate
quality better than eye-specific utility. This is a concrete design gate: the
next model needs stronger eye-specific visibility/occlusion and image evidence.
The local-eye attempt was negative (−1.519 mm), and adding calibrated camera
pose/asymmetry proxies reduced the regression but remained negative (−1.136
mm). A signed relative-to-baseline target also remained negative (−1.306 mm).
The combined camera-plus-RGB representation was also negative (−0.992 mm), so
the modest RGB improvement is not additive.
It must pass a locked eye-region test before regional weights are fused
into the production mesh. The machine-readable report is
`research-data/realdenseface-counterfactual-utility-predictability.json`.

### Frozen DINOv2 eye-crop control

To test whether the failure was caused by weak handcrafted image descriptors,
I extracted frozen DINOv2 ViT-B/14 embeddings from every detected eye crop in
the 2,387 unique staged views. Per-candidate embeddings were pooled by mean and
standard deviation; PCA and ExtraTrees were fit only inside subject-grouped
training folds. The validation result was:

| Region | DINO utility gain |
|---|---:|
| Nose | −0.328 mm |
| Eyes | **−1.386 mm** |
| Mouth | +1.056 mm |
| Jaw | +1.213 mm |

DINOv2 therefore carries useful broad facial evidence, but it does not solve
the eye-specific utility problem and is rejected for regional fusion. The exact
cache, protocol and results are in
`research-data/realdenseface-eye-dinov2-view-cache.npy`,
`research-data/realdenseface-dinov2-eye-utility.json`, and
`research/evaluate_dinov2_eye_utility.py`.

I also replaced absolute regression with a within-subject pairwise ranking
objective over the same DINO embeddings. It selected 4.130 mm eye RMSE versus
2.538 mm for the fixed baseline (−1.592 mm gain, 0/11 subjects improved).
Direct ranking therefore does not fix the failure; the pairwise report is
`research-data/realdenseface-pairwise-eye-utility.json`.

## Independent Multiface transfer (negative result)

To test domain bias, the selector was transferred without retraining to the
independent Multiface expansion cohort. This cohort has two real identities,
five original captures, three input-exclusive held-out cameras, and an
input-exclusive three-camera triangulated ratio reference. I ran 16 exact
five-photo candidates per identity (the original five plus each held-out camera
in five omission contexts). No Multiface labels were used to fit or select the
ExtraTrees model.

| Multiface expansion (n=2) | ratio APE |
|---|---:|
| Fixed five-view Face Studio | 10.060% |
| Transferred locked selector | 11.202% |
| Target-informed oracle | 7.655% |
| Selector change vs fixed | **+1.142 percentage points** (+11.36%) |

The holdout subset produced 8.947% baseline versus 9.172% transferred selector
APE (−0.225 points, 1/2 subjects improved). Pooled across the four usable
Multiface identities, the baseline was 9.504% and the selector was 10.052%
(+0.549 points).

The same locked transfer was also run on the available Multiface holdout cohort
(two identities with usable five-view baselines). Across all four independent
identities, the fixed baseline was 9.504% APE and the selector was 10.052% APE:
the selector worsened by 0.549 percentage points and improved only 1/4
identities. This is a negative transfer result, not a failed run. It indicates
that the learned utility features do not yet generalize across capture domains
and that the RealDenseFace gain cannot be claimed as a general improvement.
The Multiface cohort is too small for a statistical conclusion and has no
compatible whole-mesh metric in this experiment, but it is sufficient to reject
an unconditional superiority claim. The next model version needs domain-robust
features or mixed-domain training, followed by a larger independent scan
cohort.

The existing same-input UVFaceFusion measurements provide an additional
competitor check. On Multiface expansion, raw UVFaceFusion was 8.665% MAPE
versus 10.060% for the fixed Face Studio baseline and 11.202% for the
transferred selector. On the two holdout identities with usable Face Studio
baselines, UVFaceFusion was 7.988% versus 8.947% baseline Face Studio and
9.172% transferred selector. These are small external cohorts, but they show
the selector does not yet outperform the established dense competitor.

I also tested a scale/translation-normalized feature variant. Its grouped
training-CV ratio gain was 0.628 points, and its independent transfer remained
mixed: 8.730% on Multiface expansion but 10.092% on Multiface holdout. This
does not solve the domain shift. The fusion residual is retained because it
improves the in-domain held-out result; the independent negative transfer is
reported unchanged.

## Current research conclusion

This is stronger than a global calibration: the model keeps the five-photo
budget, chooses an identity-specific alternative view, and uses no scan data at
inference. The observed improvement is promising but not yet a superiority
claim. The validation cohort is small, detector failures are concentrated in
extreme profiles, and the independent Multiface transfer was negative. The
selector currently predicts candidate utility from Face Studio's own geometry,
landmarks, and internal residual. A first graph refiner now provides a stronger
in-domain held-out result, but it is still trained and tested on RealDenseFace
only. The next paper-grade step is mixed-domain graph training and a larger
independent cross-dataset scan test, with the selector and refiner frozen before
evaluation and raw and fold-calibrated UVFaceFusion compared on the same input
images and ratio definition.

### Expanded independent transfer: fresh Multiface v1/v2

I ran the identical locked selector on the two additional cohorts for which the
five-view detector and input-exclusive annotation references were complete.
Fresh-v1 subject 6 was excluded before scoring because its original five-view
landmark set was incomplete; fresh-v1 therefore contributes subjects 5 and 7,
while fresh-v2 contributes subjects 8 and 9. Fresh-v1 references were derived
from the existing three annotated held-out cameras by DLT, not from SHeaP or
Face Studio predictions. No fresh-domain labels entered training.

| independent cohort | n | fixed Face Studio | locked selector | target-informed oracle | selector change |
|---|---:|---:|---:|---:|---:|
| Multiface expansion | 2 | 10.060% | 11.202% | 7.655% | +1.142 pp |
| Multiface holdout | 2 | 8.947% | 9.172% | 6.299% | +0.225 pp |
| Multiface fresh-v1 | 2 | 20.396% | 19.075% | 17.980% | −1.321 pp |
| Multiface fresh-v2 | 2 | 10.662% | 10.609% | 8.081% | −0.053 pp |
| **All usable independent cases** | **8** | **12.516%** | **12.996%** | **10.004%** | **+0.480 pp** |

The locked selector improved only 3/8 independent identities. A subject
bootstrap interval for paired selector gain (baseline minus selector) was
[-1.107, -0.042] percentage points, but this eight-case interval is not a
population claim and is dominated by cohort heterogeneity. The oracle still
improves every cohort, so the failure is in predicting useful views across
domains, not in the absence of a possible five-photo choice. The plot is
[counterfactual-selector-external-transfer.png](../research-output/counterfactual-selector-external-transfer.png).

This is the decisive current result: the RealDenseFace selector's in-domain
gain does **not** transfer to the available real-photo cohorts. It should not
be presented as a generally better reconstruction model. The next experiment
must use leave-one-cohort-out mixed-domain training (AST train plus the other
real cohorts), remove camera-rig-specific features, and freeze the model before
the held-out cohort is scored. If that still fails, the contribution should be
reframed as a benchmark and diagnostic of anatomy-specific view utility rather
than a deployable accuracy improvement.

The graph refiner changes this conclusion slightly but does not overturn the
caution: transferred graph-refined selected meshes scored 12.228% pooled APE
on the same eight cases versus 12.516% for fixed Face Studio (0.288 pp gain,
5/8 improved). This is a small, unpowered external signal; the selector itself
still transfers negatively, and the graph result requires a larger independent
cohort before it can support a generalization claim.

### Leave-one-cohort-out mixed-domain follow-up

I executed that next experiment using subject-balanced ExtraTrees. AST-Face
training candidates were always included. For each held-out Multiface cohort,
labels from that cohort were excluded, while the other three real cohorts were
allowed as additional training data. The two feature families were fixed in
advance: the existing raw mesh/landmark features and scale/translation-
normalized robust features.

| feature family | pooled external baseline | pooled selected | gain | subjects improved | bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|
| Raw mixed-domain | 12.516% | **12.082%** | **+0.434 pp** | 5/8 | not estimated by script |
| Robust normalized | 12.516% | 12.589% | −0.073 pp | 4/8 | not estimated by script |

The raw variant improved expansion (10.060% → 8.730%) and holdout (8.947% →
7.288%), but worsened fresh-v1 (20.396% → 21.376%) and fresh-v2 (10.662% →
10.936%). The normalized variant also remained mixed. These cohort directions
are not stable enough for a superiority claim.
Adding all real-cohort labels also retained an in-domain RealDenseFace gain:
13.178% with raw features and 12.957% with robust features versus the fixed
14.950% baseline, but this is not an independent test of the mixed training
distribution.

This follow-up is evidence that real-domain supervision can reduce, but does
not reliably eliminate, domain shift. The confidence interval crosses zero and
the external sample remains only eight subjects. It is not sufficient to claim
an improved model or justify the graph-refinement stage yet. The next paper-
grade step is to collect a larger independent real-photo/scan cohort and
pre-register the feature family and cohort-level acceptance criterion before
training the final selector.

### Simple target-free controls

I also evaluated two controls on the same candidate sets: selecting the
candidate with the lowest target-free mean cross-view residual, and the
expected APE from uniformly selecting a candidate. On RealDenseFace validation,
the learned selector's 13.267% APE is lower than residual-only selection
(16.102%) but not lower than the uniform candidate-set expectation (14.389%).
This weakens the claim that the learned selector consistently beats a simple
random policy, although learned geometry features outperform the residual-only
control in this split.

The external controls were heterogeneous: pooled across the eight Multiface
cases, residual-only selection scored 12.882% and uniform selection 12.540%,
versus 12.516% for the fixed baseline. These controls reinforce that
candidate choice—not any one scalar residual—is the unstable part of the
problem. Results are in `research-data/counterfactual-selector-control-results.json`;
they do not change the negative transfer conclusion.

## Executed ablation suite (E1–E7/E9 first-stage gate)

The first-stage controls were rerun on the corrected candidate files. These are
not claims about the final graph-refinement network; they test whether the
utility signal adds value before investing in that network.

| method | validation ratio APE | validation mesh RMSE |
|---|---:|---:|
| B0 fixed Face Studio | 14.950% | 10.937 mm |
| E1 uniform candidate expectation | 14.389% | 11.394 mm |
| E2 residual-only selection | 16.102% | 10.279 mm |
| E3 geometry-only learned control | 13.840% | 12.687 mm |
| E4 camera-index/pose control | 13.401% | 11.841 mm |
| E5 whole-face utility, ratio head | **13.267%** | 13.436 mm |
| E5 whole-face utility, geometry head | 14.783% | **10.078 mm** |
| E9 shuffled utility labels (5-run mean) | 14.535% | 11.456 mm |

The ratio head and geometry head select different candidates, so one scalar
utility is not sufficient for both objectives. The shuffled-label control also
shows that candidate selection has a non-trivial chance improvement on only 11
subjects; the result requires a larger external test. E4 is explicitly a
camera-index/pose control, not a learned phone-ready pose model, and is retained
only to measure rig-angle leakage. The full machine-readable output is
`research-data/realdenseface-counterfactual-ablation-suite.json` and the plot
is [counterfactual-ablation-suite.png](../research-output/counterfactual-ablation-suite.png).

## First mesh-refinement gate (E8 prototype)

I trained a multi-output Ridge residual predictor on the 232-subject training
candidate meshes and selected its regularization by grouped five-fold subject
CV. The locked ratio utility selector then chose one five-photo candidate per
unseen validation subject. An input-only triangle-area/orientation guard was
applied before scoring; no validation scan geometry was used to choose a scale.

| selected mesh | ratio APE | full-mesh RMSE |
|---|---:|---:|
| E5 selected candidate | 13.267% | 13.436 mm |
| E8 residual refiner + topology guard | **13.163%** | **12.846 mm** |
| change | −0.104 pp | −0.590 mm |

The topology guard rejected the full correction for several subjects (minimum
accepted scale was 0), so this is only a first gate, not the final graph model.
It demonstrates that train-fold residual supervision can produce a small
held-out geometry gain, but it does not yet establish ratio superiority or
mesh-quality superiority against UVFaceFusion. The machine-readable result is
`research-data/realdenseface-counterfactual-mesh-refiner-results.json`,
generated by `research/train_counterfactual_mesh_refiner.py`.

### Graph-refinement prototype

I then replaced the flat Ridge residual model with a message-passing network
over the fixed 468-point Face Studio triangle graph. It was trained on the same
232 identities and evaluated after the same locked view selector and topology
guard:

| selected mesh | ratio APE | full-mesh RMSE |
|---|---:|---:|
| E5 selected candidate | 13.267% | 13.436 mm |
| Graph refiner + guard | **11.799%** | **12.429 mm** |
| gain | **1.468 pp** | **1.008 mm** |

Three fixed network seeds gave 11.487–11.799% ratio APE (mean 11.643%, SD
0.156%) and 12.121–12.429 mm geometry RMSE. This is stronger than the flat
residual control, but the topology guard still reduced some corrections to zero
and the validation cohort remains only 11 identities. The seed report is
`research-data/realdenseface-counterfactual-graph-refiner-seed-sensitivity.json`;
the primary run is
`research-data/realdenseface-counterfactual-graph-refiner-results.json`.
The model is exported at
`research-data/realdenseface-counterfactual-graph-refiner.pt`; the standalone
adapter is `research/apply_counterfactual_graph_refiner.py`. Loading that
checkpoint independently reproduced 11.7985% ratio APE and 12.4287 mm RMSE
(`research-data/realdenseface-counterfactual-graph-refiner-export-verification.json`).

I also tested selecting candidates against the predicted *post-refinement*
ratio rather than selecting with the pre-refinement utility. The three-fold
cross-fitted graph labels made this selector more conservative but less
accurate: it produced 13.956% ratio APE and 10.660 mm geometry RMSE after
refinement, versus 11.799% and 12.429 mm for the simpler locked selector plus
graph refiner. This negative result means the current graph-aware utility head
is not ready to replace the simpler selector. It is recorded in
`research-data/realdenseface-graph-aware-selector-results.json`.

Finally, I added an explicit log-ratio term to the graph training loss. It
reduced geometry RMSE to 12.157 mm, but ratio APE was only 12.958%, worse than
the ordinary graph loss (11.799%). This negative result shows that optimizing
the ratio directly can trade away the vertex configuration that makes the
unweighted graph refiner more accurate. The output is
`research-data/realdenseface-ratio-aware-graph-refiner-results.json`.

## Literature boundary checked

The closest published work is related, but it does not duplicate this exact
protocol. Learn-to-Score learns a ground-truth oracle for viewpoint utility in
robotic scene exploration, and Learning Patch Reconstructability learns
per-image-patch utility from ground-truth depth for multi-view stereo. Those
papers establish that supervised utility prediction is not new in 3D
reconstruction; neither targets face-specific regional ratios or a fixed
five-phone replacement budget. MVF-Net performs multi-view 3DMM regression with cross-view alignment;
it assumes a supplied multi-view set and does not learn which five views best
preserve a nasal/inner-canthal ratio. Zeng et al.'s CVPR 2023 method adds
multi-view consistency to facial landmark training, but its objective is
landmark detection accuracy rather than target-specific reconstruction utility.
FaceLift (ICCV 2025) generates a fixed set of six novel views from one image;
that is a view-generation design choice, not selection among real calibrated
phone photos. General next-best-view work learns geometric information gain or
view-quality utility, but is aimed at arbitrary objects/scenes rather than
anatomy-specific face ratios.

The defensible contribution claim is therefore narrow: **target-free,
anatomy-conditioned counterfactual view utility prediction for a fixed
five-photo RGB face-reconstruction budget**, trained from registered multi-view
scan supervision and evaluated on ratio and surface error. The independent
Multiface transfer has now been run and is negative, so the claim is currently
a research hypothesis rather than a demonstrated cross-domain improvement.

## AST-Face transfer of the graph refiner

I also applied the frozen RealDenseFace graph checkpoint to the exact 96
AST-Face five-view Face Studio meshes with complete detector replay rows. No
AST-Face labels were used for training, selection, or calibration. On raw
five-view fusion, graph refinement reduced ratio APE from **14.214% to
9.180%** (5.034 percentage points), while registered-468 vertex RMSE changed
from **6.618 to 6.604 mm**. The paired 10,000-resample 95% interval for the
ratio gain is **4.433–5.620 points** (93/96 subjects improved); the geometry
interval crosses zero (**−0.147 to +0.170 mm**, 60/96 improved). This is
evidence of some transfer, but it does not
replace the existing shape correction: applying the graph after held-out shape
correction increased ratio APE from **4.202% to 4.568%**. It also worsened the
ratio-calibrated mesh (3.295% to 3.707%) and stacked correction (3.268% to
3.723%). On the same 96-subject frame-matched cohort, this raw-fusion graph
result (9.180%) remains worse than raw UVFaceFusion (6.565%) and fold-calibrated
UVFaceFusion (3.211%). The graph module is therefore a raw-fusion research
candidate, not a drop-in replacement for the calibrated Face Studio pipeline.

Reproduce this transfer with `python research/evaluate_graph_refiner_ast.py`;
the complete output is `research-data/ast-face-graph-refiner-transfer.json`.

### 4DMaja real-photo diagnostic

I ran the frozen RealDenseFace graph checkpoint on the staged 4DMaja five-view
capture and its independently marked scan reference. The raw mesh had
**16.559%** ratio APE; graph refinement worsened it to **26.795%**. This is
only one subject and is diagnostic rather than a cohort-level failure, but it
is an important negative external check: the RealDense-trained residual is not
safe as a universal correction. Reproduce it with
`FOUR_DMAJA_GRAPH_BENCHMARK=1 npx vitest run src/research/fourDmajaGraph.run.test.ts`;
output is `research-data/4dmaja-real/graph-refiner-transfer.json`.

### AST-trained graph control

To rule out the possibility that the transfer result was being driven only by
the RealDenseFace checkpoint, I trained the same graph architecture separately
inside each of seven subject-disjoint AST-Face folds. The raw five-view mesh
improved from **14.214% to 8.348% ratio APE** and from **6.618 to 4.427 mm
vertex RMSE**. Paired bootstrap intervals were **5.301–6.422 points** for the
ratio gain and **1.966–2.411 mm** for the geometry gain; 95/96 subjects improved
on both metrics and no topology flips occurred. However, this remains weaker
than the existing held-out shape correction (4.202% ratio APE and 2.666 mm),
raw UVFaceFusion (6.565%), and calibrated UVFaceFusion (3.211%). It is a valid
architecture control and a useful implementation baseline, not the winning
method.

Reproduce with `python research/train_ast_graph_refiner_cv.py`; output:
`research-data/ast-face-graph-refiner-cv.json`.

I also tested fixed blends of the two out-of-fold outputs. A 10% graph / 90%
shape blend slightly reduced vertex RMSE (2.666 to **2.655 mm**) but worsened
ratio APE (4.202 to **4.249%**); larger graph weights degraded both metrics.
These weights were deliberately not selected as a final model because the
blend sweep is exploratory rather than nested. The negative result is recorded
in `research-data/ast-shape-graph-blend-exploratory.json`, generated by
`research/evaluate_ast_shape_graph_blends.py`.

References: [Learn-to-Score (ECCV 2018)](https://openaccess.thecvf.com/content_ECCV_2018/papers/Benjamin_Hepp_Learn-to-Score_Efficient_3D_ECCV_2018_paper.pdf), [Learning Patch Reconstructability (CVPR 2018)](https://openaccess.thecvf.com/content_cvpr_2018/papers/Poms_Learning_Patch_Reconstructability_CVPR_2018_paper.pdf), [MVF-Net (CVPR 2019)](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wu_MVF-Net_Multi-View_3D_Face_Morphable_Model_Regression_CVPR_2019_paper.pdf),
[3D-Aware Facial Landmark Detection (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/papers/Zeng_3D-Aware_Facial_Landmark_Detection_via_Multi-View_Consistent_Training_on_Synthetic_CVPR_2023_paper.pdf),
[FaceLift (ICCV 2025)](https://openaccess.thecvf.com/content/ICCV2025/papers/Lyu_FaceLift_Learning_Generalizable_Single_Image_3D_Face_Reconstruction_from_Synthetic_ICCV_2025_paper.pdf),
[VIN-NBV view introspection](https://arxiv.org/abs/2505.06219).

## Reproducibility artifacts

- `research-data/realdenseface-view-subset-scan-ablation.json`
- `research-data/realdenseface-counterfactual-view-oracle.json`
- `research-data/realdenseface-train-selected-view-policy.json`
- `research-data/realdenseface-validation-alternative-five.json`
- `research-data/realdenseface-validation-alternative-five-oracle.json`
- `research-data/realdenseface-counterfactual-selector-results.json`
- `research-data/domain-robust-counterfactual-selector-results.json`
- `research-data/multiface-expansion/counterfactual-five.json`
- `research-data/multiface-expansion/counterfactual-selector-transfer.json`
- `research-data/multiface-expansion/eight-view-landmarks.json`
- `research-data/multiface-holdout/counterfactual-five.json`
- `research-data/multiface-holdout/counterfactual-selector-transfer.json`
- `research-data/multiface-holdout/eight-view-landmarks.json`
- `research-data/multiface-fresh-v1/reference-ratios.json`
- `research-data/multiface-fresh-v1/counterfactual-selector-transfer.json`
- `research-data/multiface-fresh-v2/reference-ratios.json`
- `research-data/multiface-fresh-v2/counterfactual-selector-transfer.json`
- `research-data/realdenseface-av256-validation-24/input-manifest.json`
- `research-data/realdenseface-av256-train-alt/input-manifest.json`
- `research/score_counterfactual_view_oracle.py`
- `research/evaluate_train_selected_subset.py`
- `research/prepare_realdenseface_validation_24_views.py`
- `research/detect_realdenseface_validation_24_views.py`
- `research/run_realdenseface_validation_alternative_five.mjs`
- `research/prepare_realdenseface_train_alternative_views.py`
- `research/detect_realdenseface_train_alternative_views.py`
- `research/run_realdenseface_train_alternative_five.mjs`
- `research/prepare_multiface_expansion_eight_view_landmarks.py`
- `research/run_multiface_counterfactual_five.mjs`
- `research/evaluate_counterfactual_multiface_transfer.py`
- `research/train_counterfactual_view_selector.py`
- `research/train_domain_robust_counterfactual_selector.py`
- `research/plot_counterfactual_selector.py`
- `research/prepare_multiface_reference_ratios.py`
- `research/plot_counterfactual_external_transfer.py`
- `research/train_mixed_domain_counterfactual_selector.py`
- `research/evaluate_counterfactual_selector_controls.py`
- `research/run_counterfactual_ablation_suite.py`
- `research/plot_counterfactual_ablation_suite.py`
- `research/train_counterfactual_mesh_refiner.py`
- `research/train_counterfactual_graph_refiner.py`
- `research/run_graph_refiner_seed_sensitivity.py`
- `research/evaluate_graph_refiner_multiface_transfer.py`
- `research/plot_graph_refiner_transfer.py`
- `research/train_graph_aware_counterfactual_selector.py`
- `research/train_ratio_aware_graph_refiner.py`
- `research/apply_counterfactual_graph_refiner.py`
- `research/verify_exported_graph_refiner.py`
- `src/research/counterfactualGraphRefiner.ts`
- `src/research/counterfactualGraphRefinerModel.ts`
- `src/research/counterfactualGraphRefinerModel.json`
- `src/research/counterfactualGraphRefiner.test.ts`
- `research/evaluate_graph_refiner_ast.py`
- `research-data/ast-face-graph-refiner-transfer.json`
- `research-data/ast-face-graph-refiner-cv.json`
- `research/train_ast_graph_refiner_cv.py`
- `research/evaluate_ast_shape_graph_blends.py`
- `research-data/ast-shape-graph-blend-exploratory.json`
- `src/research/fourDmajaGraph.run.test.ts`
- `research-data/4dmaja-real/graph-refiner-transfer.json`

The graph-refiner checkpoint is now available as a browser-safe TypeScript
forward pass. It is a research module, not yet wired into the default capture
UI: the exported weights reproduce the Python checkpoint on a deterministic
468-vertex fixture (maximum coordinate error below 2e-6). This keeps the
production path unchanged while making the proposed method executable in the
Face Studio codebase for the next controlled integration experiment. The
reconstruction API exposes this as the explicit
`counterfactualGraphRefiner: true` option; its default remains `false`.
- `research/score_regional_counterfactual_utility.py`
- `research/train_regional_counterfactual_selector.py`
- `research/train_pose_aware_regional_selector.py`
- `research/evaluate_counterfactual_selector_controls.py`
