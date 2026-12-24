# Frontier reconstruction methods: what transfers to Face Studio

**Checked 2026-12-24.** The relevant target is the alar-width / inner-eye-
distance ratio from five casual phone photos. A model that produces a visually
convincing face or a low global mesh distance does not automatically estimate
that ratio accurately.

## Current evidence

| Work | Input and evaluation | What it establishes | Limit for this project |
|---|---|---|---|
| [NeRSemble single-view reconstruction benchmark](https://kaldir.vc.cit.tum.de/nersemble_benchmark/benchmark/svfr) | 391 cropped 512×512 images from 20 people; ground truth is a multiview-stereo point cloud; align with seven landmarks then ICP; report one-way L1/L2 point-to-mesh distance and normal similarity | The live benchmark lists RealDenseFace and Pixel3DMM among the leading evaluated systems | Single-view controlled crops and generic mesh geometry; it does not report the target ratio or casual-phone five-view accuracy |
| [Pixel3DMM](https://arxiv.org/abs/2505.00615) | Predicts per-pixel UV correspondences and surface normals, then fits FLAME; trains on over 1,000 identities and 976K images; evaluates posed and neutral geometry on NeRSemble | Dense image-aligned geometric cues can constrain a parametric face fit beyond sparse landmarks; the paper reports >15% better L2-Chamfer for posed geometry versus its strongest baselines | The gain is benchmark-specific and does not establish improved nasal/eye endpoint measurements under phone capture |
| [FaceLift](https://openaccess.thecvf.com/content/CVPR2024/papers/Ferman_FaceLift_Semi-supervised_3D_Facial_Landmark_Localization_CVPR_2024_paper.pdf) | Lifts 2D landmarks to 3D using a 3D-aware prior, with view-dependent masks and multi-view reprojection optimization | Occlusion-aware multi-view 3D landmark fitting and reprojection losses are established techniques | It does not optimize the alar/inner-eye ratio against metric phone-photo scan references |
| [M3DFB](https://arxiv.org/abs/2505.18025) | Modular comparison of 16 error estimators and 10 methods on real and synthetic data | Landmark initialization and elastic landmark registration affect error ranking; plain ICP-based estimates can rank methods incorrectly, while landmark-based nonrigid correspondence is more consistent | Its mesh-ranking metric is not a direct measure of an anatomical endpoint ratio; applying elastic registration to score this ratio could also hide endpoint displacement |
| [MOCHI](https://arxiv.org/abs/2605.01450) | CVPR 2026 dense-semantic multi-view face capture trained from raw scans without registered training meshes | Recent work is moving toward learnable multi-view reconstruction with explicit semantic correspondence and less registration-heavy supervision | It targets dense face geometry, not the four-point ratio or casual five-phone-photo accuracy |
| [Heredia-Lidón et al., Pattern Analysis and Applications (2026)](https://link.springer.com/article/10.1007/s10044-026-01726-8) | Same-day data from 82 participants; compares iPhone TrueDepth scans and 2D-image reconstructions against stereophotogrammetry, with five manually aligned anatomical landmarks and automatic 3D landmarking | The TrueDepth scans had mean unidirectional Chamfer 0.78 mm and 80.7% surface points within 1 mm; landmark-based shape and inter-landmark analyses revealed differences that surface distance alone cannot express | TrueDepth is depth sensing, not five ordinary RGB phone photos; the paper itself notes surface quality makes anatomical landmarks uncertain, so its numerical results cannot transfer directly |

## Method implication

The recent frontier suggests borrowing **dense correspondences and surface
normals as geometric cues**, while evaluating them with target-specific
landmarks and ratios. It does not justify replacing the app with a single-image
FLAME regressor or claiming the leaderboard's millimeter scores for this
pipeline.

The project already uses a dense UV reconstruction as the scan-supervised
training base. The official 243-subject train split and 13-subject validation
split are verified disjoint, and full inference has completed. In the
deterministic endpoint-offset run, ridge scored 6.814% on studio validation
versus 7.545% raw UVFaceFusion; the selected MLP scored 7.230%. On the 11
exact-frame validation intersection, the MLP scored 7.264% versus 12.643% for
Face Studio. On the 15 phone cases, however, the MLP scored 24.323% versus
15.366% for Face Studio. The point-reference subject bootstrap indicated
degradation, while the broader reference-interval sensitivity interval
crossed zero. The separate SHeaP experiment also completed on 243 scan
subjects and the same phone cohorts: scan-trained ratio correction reduced
SHeaP phone MAPE from 37.32% to 26.13%, still above Face Studio at 15.30%.
The small phone cohort and interval-valued references do not establish
generalizable phone improvement. See
[`MODEL_SELECTION_AND_NEXT_DESIGN.md`](MODEL_SELECTION_AND_NEXT_DESIGN.md) for
the full comparison and artifacts.

A separate scan-trained SHeaP identity-shape correction has now been blended
into the existing 6,986-vertex UVFaceFusion reconstruction. The blend strength
was selected on the 243 training scans using out-of-fold SHeaP shape codes.
On the untouched 13-subject validation set, similarity-aligned mean surface
error fell from 4.153 to 3.954 mm (paired 95% subject interval -0.280 to
-0.127 mm). Ratio MAPE changed from 7.545% to 6.927%, but its paired interval
crosses zero. This is a small dense-surface gain in the matched studio domain,
not a dense-surface or ratio improvement on RealDenseFace. With the same
frozen blend, the separate Pan Shot phone cohorts showed nominal ratio MAPE
falling from 27.01% to 24.47% across 22 usable subjects (paired subject
bootstrap 95% CI -2.86 to -2.25 points; 22/22 improved). A reference-interval
sensitivity analysis estimated a smaller -1.10-point mean change (95% CI
-1.95 to -0.07), under a uniform-within-interval assumption. Across the full
allowed intervals, the exact average paired-error change ranges from -3.36 to
+4.78 points, and no subject is guaranteed to improve for all reference values.
Eight subjects were excluded for unusable references. This is a nominal ratio
transfer signal, not robust evidence of phone gain; phone dense-surface
accuracy remains unmeasured. Details and reproduction are in
[`SHEAP_MULTIVIEW_SHAPE_ABLATION.md`](SHEAP_MULTIVIEW_SHAPE_ABLATION.md).

Applying the frozen RealDenseFace per-vertex field to those same phone subjects
reduced nominal MAPE further to 21.96% (21/22 better than raw; paired
improvement over global alpha 0.25 of 2.51 points, 95% CI -3.05 to -1.86).
Uniform interval sampling estimated a -2.08-point mean change (95% CI -3.80 to
-0.05), while the exact full-interval average bounds are -6.53 to +9.59 points.
Thus this suggests a stronger phone ratio signal under point references and the
uniform assumption, but broad intervals still prevent a robust claim; phone
dense-surface accuracy remains unknown. The field also did not beat global
alpha on the small external 3dMDLab surface pilot.
An additional five-fold subject-held-out experiment learned a spatially
varying blend field from the 243 training scans. On the untouched 13-subject
RealDenseFace validation split, it reduced mean surface error to 3.610 mm from
3.954 mm for global alpha 0.25 and 4.153 mm for raw UVFaceFusion (paired
vertex-field minus global 95% CI -0.395 to -0.294 mm). Validation ratio MAPE
was 5.201%, versus 6.927% for the global blend; this paired advantage was
-1.726 points (95% CI -3.250 to -0.446), although its difference from raw
UVFaceFusion remained uncertain (-2.344 points; 95% CI -5.181 to +0.530).
The per-vertex field is a promising studio-domain improvement, not phone
dense-surface evidence. Frozen transfer to the four-subject 3dMDLab scans gave
10.41% IWD local surface error, better than raw UVFaceFusion at 11.87% but
slightly worse than the global blend at 10.20% (per-vertex minus global
0.21% IWD; paired 95% CI -0.17 to +0.59). Its 8.94% ratio MAPE also fell
between raw at 9.20% and global at 8.08%. This small cohort supports surface
improvement over raw but not superiority over the global blend. The fixed
alpha 0.25 reduced the local normalized nasal-surface diagnostic on these four
scans by 1.66 percentage points of inner-canthal distance (paired interval
-2.15 to -1.19); its nominal ratio change was -1.12 points with a wide
interval (-3.51 to +1.27). See
[`SHEAP_MULTIVIEW_SHAPE_ABLATION.md`](SHEAP_MULTIVIEW_SHAPE_ABLATION.md).
A mesh-quality audit found 2,426 local triangle-orientation reversals for the
unregularized vertex field on the 13 studio validation meshes, compared with
210 for global alpha 0.25. Shrinking the learned field halfway toward 0.25
reduced reversals to 886 and retained an in-domain surface error of 3.742 mm
(global: 3.954 mm). On the four external 3dMDLab scans it scored 10.285% IWD,
slightly worse than global at 10.204%; paired difference +0.082% IWD (95% CI
-0.109 to +0.272). Its ratio MAPE was 8.332% versus 8.080% for global, with a
wide paired interval. This is a mesh-regularity tradeoff candidate, not a
general improvement. Orientation reversals are a local warning and do not by
themselves prove self-intersection. Details and commands are recorded in the
SHeaP ablation report.
Follow-up five-fold training-only selection optimized surface error under
fixed reversal budgets. At the 25% budget, shrinkage 4 (raw fitted field
deviation from alpha 0.25 divided by 5 before clipping; no graph smoothing)
gave 3.838 mm on the untouched studio validation scans and 349 reversals,
versus 3.954 mm and 210 for global alpha. On four external 3dMDLab subjects,
this refitted candidate regressed local surface error to 10.378% IWD from
10.204% (paired +0.174, 95% CI +0.008 to +0.337). Shrinkage 16 also regressed
slightly (10.252%, paired +0.049, CI +0.001 to +0.097). The regularized
spatial field is not a cross-cohort accuracy improvement. Full fold results
and the reversal-budget curve are in the SHeaP ablation report.
Additional training-only tests found no useful SHeaP view-adaptation signal.
Normalized disagreement across views had near-zero correlation with the
training-optimal prior weight (r = 0.065); a per-vertex disagreement gate
selected lambda 0. Symmetric learned view weights yielded only 0.003 mm OOF
gain and were 0.006 mm worse on validation than equal averaging. These
low-capacity aggregation changes are not meaningful geometry gains. The next
high-value experiment is image-conditioned, camera-aware normal guidance on
the existing paired scan corpus. The public Skullptor repo's DAViD baseline
can support that test, but its private-trained multi-view checkpoint is not
available. See `docs/SKULLPTOR_REALDENSEFACE_RESEARCH.md` and the SHeaP report.
In a two-view stress check within the same RealDenseFace validation cohort,
only views 0 and 4 were used for SHeaP inference, with the five-view-trained
ridge map and field fixed. The per-vertex field reached 3.615 mm versus 3.947
mm for global alpha (paired 95% CI -0.383 to -0.282). This suggests the studio
gain is not specific to five SHeaP inputs, but does not resolve external
domain transfer.

A separate three-view experiment held the RealDenseFace scan corrector fixed
and selected a Gaussian residual field around the nose and mouth in nested
subject folds. Its median setting used a 1.2-IOD radius, so the learned field
is broad rather than a small anatomical patch. On the reused 11-person
registered-template validation set, it improved whole/nose/mouth error over
raw Face Studio, but the global corrector remained more accurate on whole-face
and mouth error. On the one-person Pixel-Face scan example, it improved nose
tip and cropped-surface scores over both raw Face Studio and the global
corrector for generic, perspective-aware, and thin-profile input variants;
all remained worse than UVFaceFusion. On 90 3DWF identities, it produced a
small surface gain over Face Studio and the global corrector, while its
nose-tip interval crossed zero and mouth error was effectively tied with the
global corrector. This is a useful cross-domain correction signal, not
frontier-level reconstruction accuracy or ordinary-phone validation. Full
protocol and results are in
[`THREE_VIEW_MATCHED_UVFACEFUSION_COMPARISON.md`](THREE_VIEW_MATCHED_UVFACEFUSION_COMPARISON.md)
and [`RESEARCH_SCORECARD.md`](RESEARCH_SCORECARD.md); no production model was
changed.

## Evaluation priorities

1. Keep ratio error and the two endpoint errors primary; report broad mesh
   distances separately.
2. Keep endpoint reference uncertainty visible. The Pan Shot labels are
   interval-valued and automatic scan registration can introduce errors.
3. Avoid using unconstrained ICP or nonrigid landmark warping as the sole
   endpoint score: either may absorb the very nasal or eye displacement the
   method is meant to correct.
4. Compare methods on identical phone frames and hold out subjects, not views.
5. Treat the 243-subject studio result as scan-domain evidence. Phone
   generalization requires the disjoint Pan Shot cohort and a larger
   phone-to-metric-scan cohort with independent anatomical endpoint marks.

For an externally accessible phone-photo/scan cohort, NoW is the closest fit:
it has iPhone X images and registered scan targets for a 20-subject validation
split, subject to account registration and a noncommercial-research-only
license. That license bars commercial training, so it can evaluate research
methods but cannot directly authorize a product model. Stirling/ESRC offers a
second signed-access, controlled-camera scan collection. See
[`OPEN_FACE_SCAN_DATA_OPTIONS.md`](OPEN_FACE_SCAN_DATA_OPTIONS.md) for the
dataset comparison and terms. Florence Superface is another viable small
surface cohort (20 Kinect RGB-D sequences paired with 3dMD scans at reported
submillimeter accuracy), but it includes depth input and research/non-profit
terms, so it can stress-test surface transfer rather than phone-RGB accuracy.

## Conclusion

The defensible route toward recent research accuracy is not to optimize for
published mesh scores. Basic masked multi-view landmark optimization is
already established by FaceLift, and dense-semantic multi-view capture has
advanced in MOCHI. The possible contribution must therefore be more specific:
an uncertainty-aware, ratio-targeted refinement of four anatomical endpoints,
evaluated on identical five-photo phone captures with independent metric scan
marks. The current scan-trained correction has a nominal ratio improvement on
22 interval-labeled phone subjects, but that gain is not robust to all values
allowed by the reference intervals. It needs a matched phone-to-scan cohort
before it can support a new method claim.

## Newer sequence reconstruction routes

The official [Face Anything implementation](https://github.com/kocasariumut/FaceAnything)
is a relevant 2026 sequence model: it accepts an image folder or video and
predicts dense canonical facial coordinates, depth, and point clouds. It does
not directly return Face Studio's 468-vertex topology. Its published checkpoint
is about 15 GB, while the current research workstation reports an 8 GB RTX
5050; I did not download it or claim a local comparison. Its selected
NeRSemble canonical-map dataset is available by request, which also limits a
fully matched open-data reproduction. The repository is CC BY-NC 4.0.

[STFR](https://github.com/yxuhan/STFR) is closer to the casual-phone capture
setting because it reconstructs a detailed face from a smartphone video, but
its documented pipeline uses COLMAP, 2D Gaussian splatting, FLAME fitting, and
Wrap registration. That is a video-capture system with external components,
not a drop-in method for the current five-photo, 468-point pipeline.
[MOCHI](https://github.com/filby89/mochi) is a strong dense multi-view research
direction, but the official setup requires license-restricted FLAME and FaMoS
data access, so it is not a fully open-data matched baseline here.

The closest runnable test of image-conditioned dense priors in this worktree
remains the Pixel3DMM UV-consensus pilot. On 22 held-out 3DWF identities it did
not improve mouth-corner error; it is a sparse-landmark diagnostic, not a dense
surface result. The new 3dMDLab transfer test also rejected AST-calibrated
UVFaceFusion ratio-to-mesh warping: on four scanned subjects, ratio MAPE rose
from 6.82% to 11.11% and the local nose surface score worsened slightly. These
negative transfers sharpen the next research step: a genuinely image-to-3D
prior must be evaluated with a mesh-aware, scan-held-out protocol before
being blended into Face Studio.

### Dense-surface projection into the 468-point mesh

I tested a more direct use of the staged dense model: project the 468-point
Face Studio canonical template onto the UVFaceFusion canonical surface, reuse
those barycentric coordinates on each predicted dense mesh, then blend the
projected surface with Face Studio fusion. Seven-fold subject-held-out
AST-Face selection chose a 0.5 blend in every fold. Corresponding-vertex error
fell from 4.569 to 3.764 mm (paired 95% interval -0.847 to -0.764 mm).

The frozen blend also improved custom scan-masked nose and central-face surface
scores on the independent four-subject 3dMDLab pilot, while ratio MAPE changed
slightly in the wrong direction with an interval spanning zero. It remains
worse than UVFaceFusion's full dense surface on those same scans. This is the
first staged experiment with both a held-out 468-point AST gain and an external
scan-surface gain, but the four-subject external sample and imperfect
template-to-template vertex mapping make it a research candidate rather than
a production change. Full metrics and reproduction are in
[`UV_SURFACE_PROJECTION_BENCHMARK.md`](UV_SURFACE_PROJECTION_BENCHMARK.md).

## Late-2026 method and feasibility check

The official TEMPEH project is a relevant calibrated multi-view geometry baseline: its learned-registration model predicts dense semantic meshes from multi-view images and exposes coarse and refinement checkpoints. Its inference instructions specify about 10 GB of GPU memory, while this machine has an 8 GB RTX 5050 Laptop GPU; its FaMoS dataset also requires registration and license acceptance. I have not counted an unrun TEMPEH score as evidence. It remains worth pursuing if the checkpoint can be run under a memory-reduced setup or on larger authorized compute. See the [TEMPEH code and inference instructions](https://github.com/TimoBolkart/TEMPEH).

The 2026 journal version of Gen3D-Face synthesizes jointly conditioned views from a single image and reconstructs a surface. Its paper emphasizes FID, CLIP and identity-consistency metrics for generated views. Those metrics do not establish scan-aligned facial geometry or nose-ratio accuracy, so it is not a direct accuracy baseline for this mission. It does reinforce that synthesized views can supply missing appearance cues, but generated geometry must be checked against held-out scans before guiding a measurement-focused pipeline. [Paper](https://arxiv.org/abs/2409.16990).

### CVPR 2026: view-consistent normals as a reconstruction route

Skullptor is a more direct recent match to the geometric failure than the
single-view normal or dense-UV tests above. It adds cross-view attention to a
DAViD normal estimator, then optimizes one surface against the jointly
consistent normal maps. Its inference protocol accepts calibrated camera poses
and 3 to 26 views. The reported model weights cannot be redistributed because
they were trained on private data; the public repository supports a DAViD-base
fallback and custom training. This makes the paper's results a method lead,
not a performance claim for Face Studio. Sources: [paper](https://arxiv.org/abs/2602.21100),
[official code and training instructions](https://github.com/ubisoft/ubisoft-laforge-Skullptor).

I prepared the calibrated RealDenseFace-Ava256 scan-normal corpus (243 training identities, 13 validation identities) and trained a camera-conditioned U-Net from scratch. Its held-out mean normal error is 15.97 degrees. The first differentiable refinement of the actual FaceStudio 468-vertex mesh lowered face-region surface error by 1.67 mm, but reversed 240 of 9,878 triangles and is rejected as a safe mesh. A training-selected final local area projection reduced face-region error by 1.66 mm on all 11 validation meshes (95% subject bootstrap CI -1.87 to -1.44) with zero flips, degenerate triangles, or area ratios outside [0.1, 10]. Whole-scan error was tied. The local alar warp's requested ratio MAPE was 7.33%; actual exported-mesh ratio MAPE was 7.13%. The train-selected 128-D pooled image-crop residual plus an eye-locked RBF warp reached 6.78% actual ratio MAPE, but the paired gain over the previous hybrid was uncertain (−0.36 percentage points, 95% CI −1.34 to +0.66) and surface error increased by 0.0069 mm in the face region and 0.012 mm over the whole scan. A frozen DINO feature decoder improved validation normal error to 14.64 degrees (−1.33 degrees vs. scratch, 95% CI −1.59 to −1.04, all 13 subjects). A training-selected 20% DINO mesh blend reduced validation face-region error by 0.063 mm, while whole-scan error rose 0.082 mm and ratio MAPE changed by −0.10 points; the latter differences were not resolved. UVFaceFusion remained statistically tied on ratio. This is an in-domain candidate, not an overall frontier or phone-transfer win. Details and reproduction are in [`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).
The current RealDenseFace spatial-shrinkage ablation tested one low-cost extension of the scan-trained correction. Its tiny training-CV gain did not produce a reliable validation improvement (details in [`REALDENSEFACE_SPATIAL_SHRINKAGE_ABLATION.md`](REALDENSEFACE_SPATIAL_SHRINKAGE_ABLATION.md)). This strengthens the next hypothesis: correction needs image-conditioned local evidence, not only a fused shape vector.

### MultiFace transfer check for projected dense surfaces

The AST-selected projected-surface blend did not replicate on the six MultiFace
subjects with complete detector replays. Its mean full-surface normalized-ICP
Chamfer L1 was 35.649 mm versus 34.665 mm for Face Studio (paired change
+0.984 mm; 95% subject interval [-0.064, +2.151]); it worsened on four of six
subjects. The same blend had improved custom nose and central-face surface
scores on the four-subject 3dMDLab pilot. This cohort disagreement means the
blend is not a dependable cross-domain improvement. The fold-local projection
distance weighting did not change that conclusion. Full outputs and exclusions
are documented in [`UV_SURFACE_PROJECTION_BENCHMARK.md`](UV_SURFACE_PROJECTION_BENCHMARK.md).

### Internal dense-fusion confidence test

I exposed the per-scale feature uncertainty, view coverage and attention
entropy already computed inside UVFaceFusion, then tested whether any signal
could improve the projected-surface blend. The local confidence maps were
available for 96 AST identities and the six MultiFace scan cases. Coverage
correlated with UVFaceFusion's own AST surface error, but that association did
not identify where the dense surface should replace Face Studio. Across all
seven AST folds, every model-confidence candidate lost selection to the prior
template-distance gate. The frozen gate still worsened MultiFace Chamfer by
0.984 mm on average, with only two of six subjects improving. Thus learned
feature confidence did not make the blend transferable; it remains a rejected
research variant. The exact ablation and local runners are in
[`UV_SURFACE_PROJECTION_BENCHMARK.md`](UV_SURFACE_PROJECTION_BENCHMARK.md).

### Learned per-vertex blend follow-up

A subject-disjoint AST experiment learned one dense-model blend coefficient
per Face Studio vertex. It reduced AST held-out mean vertex error to 3.474 mm
from 4.569 mm, and beat the prior template-distance blend's 3.753 mm; all 96
subjects improved. The independent transfer was mixed: on four 3dMDLab
subjects, mean nose-surface error was 7.967% of intercanthal width versus
8.146% for Face Studio and 7.661% for the prior blend. Central-face error was
20.234% versus 21.010% and 19.722%, respectively. The paired intervals against
Face Studio included zero; on six MultiFace subjects, full-surface Chamfer
rose by 1.191 mm and only two improved. This is a controlled AST gain, not a
demonstrated general reconstruction improvement. Keep the per-vertex field
research-only; see the full results and protocol in
[`UV_SURFACE_PROJECTION_BENCHMARK.md`](UV_SURFACE_PROJECTION_BENCHMARK.md).

Direct scan-anchor supervision was also transferred unchanged to the two
Pan Shot cohorts with the exact selected PCA/ridge scorer. The model regressed
on both: ratio MAPE rose by 8.71 percentage points on nine final subjects and
6.45 points on six fresh
subjects. The phone reference intervals are broad, but the point-reference
results and large mesh displacement reject this as a phone correction. The
method fixes a RealDenseFace supervision mismatch, not general capture-domain
accuracy. See
[`REALDENSEFACE_ANCHOR_CORRECTED_SUPERVISION.md`](REALDENSEFACE_ANCHOR_CORRECTED_SUPERVISION.md).

## New external transfer finding (2026-12-23)

A frozen direct-scan-anchor mesh corrector trained only on RealDenseFace was transferred to the existing two-view 3dMDLab scan pilot. It did not improve either output: the rank-50 model raised ratio MAPE from 6.824% to 10.959% and nose-region surface error from 8.146 to 12.537 %IWD; the training-selected rank-75 model reached 10.812% and 13.595 %IWD. UVFaceFusion remained at 9.202% ratio MAPE and 7.476 %IWD nose error. Both predicted meshes and derived ratios are saved. The correction is rejected for cross-capture transfer pending a mesh-aware image-conditioned model and more independent scan subjects. Full details: `REALDENSEFACE_ANCHOR_CORRECTED_SUPERVISION.md`.

The direct-anchor target change did not make the existing dense UV reliability features useful. Repeating the same CV ablation on scan-anchor-corrected targets selected the coordinate-only mode (3.565 mm OOF error); mean residual and all-feature modes scored 4.048 and 4.901 mm. Held-out ratio and surface scores exactly matched the coordinate-only correction. This distinguishes these weak inverse-map confidence summaries from learned pixel-aligned normals/UV geometry; the latter remain the more promising image-conditioned candidate but require a runnable full mesh-fitting path and scan-held-out evaluation.

### Projected dense-shape correction (latest experiment)

Adding the actual UVFaceFusion projected mesh as a predictor cue (rather than only its UV confidence summaries) improved the direct-anchor corrector on the 11 RealDenseFace validation scans: 42.586 mm / 4.761% ratio MAPE, versus 43.019 mm / 8.752% for the coordinate-only model and 43.543 mm / 7.823% for UVFaceFusion. Paired subject-bootstrap intervals versus UVFaceFusion were favorable for both surface and ratio. However, the correction did not generalize geometrically to the four-person two-view 3dMDLab pilot: it increased nose error to 10.403 %IWD from Face Studio's 8.146, while ratio MAPE was nearly unchanged (6.858 vs 6.824). This is a domain-specific validation gain, not a general competitive win. Reproduction and caveats are documented in `REALDENSEFACE_ANCHOR_CORRECTED_SUPERVISION.md`.

### Literature update: evaluation validity and pixel-aligned geometry

### Literature update: nose-specific image constraints after the nasal ROI ablation

The controlled nasal point-map ablation recorded in [`NASAL_POINTMAP_ABLATION.md`](NASAL_POINTMAP_ABLATION.md) does not support simply increasing a 3D scan-loss weight around projected nose vertices: nose-length and tip-projection differences versus dense-only control were small and their paired intervals included zero. A better-supported next hypothesis is to add image-plane semantic contour evidence, while retaining scan geometry as the 3D supervision and scoring source.

Wang et al. (CVPR 2024) introduce Part Re-projection Distance Loss (PRDL). They convert each predicted semantic mesh part and its 2D segmentation into point sets, then compare min, max, and mean distance descriptors from image-grid anchors. Their motivation is that differentiable silhouette IoU can have local optima, weak gradients for distant shape errors, and gradient instability; PRDL supplies geometric descriptors instead. Their experiments use BFM/FaceVerse-specific part annotations, so the formulation is relevant but its reported gains cannot be transferred directly to Face Studio's 468-point topology. The paper explicitly includes a nose part. Source: [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_3D_Face_Reconstruction_with_the_Geometric_Guidance_of_Facial_Part_CVPR_2024_paper.pdf).

Tang et al. (Computational Visual Media 2022) target nose reconstruction with a coarse-to-fine sequence: sparse 3D-to-2D landmarks, then adaptively updated dense nose-curve correspondences and Laplacian deformation. Their rationale is that sparse facial constraints underspecify nose shape. This suggests testing dense nose contour support rather than another scalar 3D ROI weight. Source: [paper and abstract](https://doi.org/10.1007/s41095-021-0237-5).

**Initial feasibility check:** the local verified FaRL CelebM/448 checkpoint exposes a `nose` class (label index 10). On all five 512×512 views of one training identity (`atrain-1`), the detector found one face per view and nose labels covered 1.38–2.45% of image pixels. Of the five Face Studio nose/alar landmarks `[168, 4, 2, 98, 327]`, respectively 4, 5, 5, 2 and 3 projected into the FaRL nose mask across views 00–04. The overlay for view 03 shows that FaRL largely follows the visible nasal surface while missing several projected landmarks; these are detector/mesh/visibility observations, not manually annotated mask-accuracy results. The per-point coordinates and view overlays are in `research-data/farl-nose-mask-audit-atrain1/`.

I expanded this check to the 11 RealDenseFace validation identities (55 images). FaRL detected a face in all 55, produced nose masks averaging 1.75% of pixels, and contained 173 of 270 finite projected seed landmarks (64.1%). Five seed projections were non-finite. This is not a segmentation accuracy score: the projected 468-point mesh does not filter self-occluded/far-side vertices, and FaRL has not been checked against manual mask labels. It does show that the contour loss must explicitly handle visibility and unusable projections. The aggregate and per-view evidence is in `research-data/farl-nose-mask-validation-audit.json`. The checkpoint is 646,629,586 bytes, SHA-256 `bbc1f0e9f68c80eb83a0b23f33850d1e10f2ec1eda96884112d111c2c1f15c79`.

**PRDL-style ablation result:** I implemented an anchor-distance descriptor loss using the 24 vertices in Google's official `FACEMESH_NOSE` connections, 50 topology triangles containing at least two such vertices, rendered z-buffer visibility, and FaRL nose masks intersected with valid registered-scan pixels. Masks for 232 train identities/1,160 views were prepared from RGB only. On the 11 repeatedly used validation identities, weights 1.0 and 0.1 showed a mixed tradeoff. The added 0.01 arm also failed overall: nose-length MAE increased 0.126 mm, tip-projection MAE 0.170 mm, whole-surface error 0.874 mm, and face-region error 0.083 mm, while alar-width and nasal-height MAE improved 0.411 mm and 0.182 mm. All 11 subjects had worse whole-surface and nose-length errors at weight 0.01. Do not continue scalar weight tuning on this reused split. See [`PRDL_NOSE_CONTOUR_ABLATION.md`](PRDL_NOSE_CONTOUR_ABLATION.md) for paired intervals and artifacts.

The frozen 0.1-weight checkpoint also regressed on the four-person 3dMDLab pilot versus dense-only: nose-length error +1.69 pp IWD (4/4 worse), tip-protrusion error +3.71 pp (4/4 worse), and ratio APE +0.72 pp (3/4 worse). Nose surface and face surface were not significantly changed. This closes the current PRDL port as a negative overall method direction; do not claim external improvement from the lateral alar/height gains.

The next gate is manual pixel-mask and semantic-triangle validation before designing another contour loss. The 55-view validation mask check found FaRL nose classes on every image, but only 173/270 finite projected seed landmarks fell inside them; the projected points were not self-visibility filtered and are not annotation truth. A small manually reviewed mask audit is needed to distinguish parser error from mesh projection/occlusion mismatch. Any candidate must beat dense-only on nose length and whole-face geometry together on a locked external scan cohort, not just reduce an in-domain ratio or lateral-width error.

The 2025 M3DFB study changes how the current scan comparisons should be interpreted. It evaluates the *error estimator* as well as reconstruction methods and reports that the common ICP plus nearest-neighbour estimator can mis-rank the best methods (top-five correlation as low as 0.41); landmark-guided non-rigid correspondence variants had correlations above 0.90 on their synthetic ground-truth check. That does not invalidate our paired, fixed scan-anchor comparisons, but it means a single surface number should not be treated as unquestionable truth. The next paper-grade evaluation should report fixed-landmark rigid alignment as the primary protocol, then sensitivity results under an independent correspondence estimator, alongside direct anatomical measurements. This is especially important when comparing Face Studio's 468 topology with UVFaceFusion's dense topology. Sources: [M3DFB paper](https://arxiv.org/abs/2505.18025) and [implementation](https://github.com/sariyanidi/M3DFB).

Pixel3DMM remains a plausible image-conditioned route for the nose failure: it predicts per-pixel canonical UV coordinates and surface normals, then optimizes a FLAME mesh against those cues. It reports over 15% geometric accuracy gain over its strongest baselines for posed faces on its own new benchmark; this result is not transferable to our data without a matched rerun. Its code notes that normals are in FLAME coordinates and flags weaker UV prediction around the eyes due to training-data quality. Locally, the UV prior has been smoke-tested, while a complete fit still depends on a licensed FLAME asset. The next test is a scan-ground-truth comparison of nose-region depth/length errors after fitting against the current mesh and UVFaceFusion on identical subjects and views. Sources: [paper](https://arxiv.org/abs/2505.00615), [official code and fitting notes](https://github.com/SimonGiebenhain/pixel3dmm).

UVFaceFusion is a strong comparator because it fuses per-view dense point maps in canonical UV space and directly samples a fixed-topology mesh. Its published headline uses 16 images and an RTX 4090; our two-view run is a lower-view-count condition and must be reported separately. Sources: [paper](https://arxiv.org/abs/2607.18798), [official implementation](https://github.com/grignarder/UVFaceFusion).

### Matched two-view dense-shape correction

To address capture-count mismatch, I reran UVFaceFusion for the exact two images (original views 0 and 4) used by Face Studio for the 232 training and 11 held-out RealDenseFace identities. Cross-validation selected a coordinate-plus-dense-shape correction (ridge 100, residual blend alpha 1.0) from 60 mode/ridge/blend combinations. The training-only shrinkage sweep therefore selected the full correction, not a conservative blend toward the raw mesh. On the 11 held-out scans, it improved whole-surface error to 42.383 mm from 44.189 for Face Studio and 43.490 for two-view UVFaceFusion; nose-region error to 8.911 %IWD from 23.027 and 18.091; and scan-anchor ratio MAPE to 5.516% from 11.490% and 7.844%. Paired subject-bootstrap intervals favored the new model in all three metrics within this cohort.

Frozen transfer to four two-view 3dMDLab scans regressed geometrically: nose-surface error rose by 2.086 %IWD and whole-face surface error by 5.926 mm versus Face Studio; ratio MAPE changed by +0.383 percentage points with a wide interval spanning zero. The result is therefore a promising matched-view in-domain method, not evidence of general superiority. Full protocol, per-measurement results, external transfer and commands are recorded in [`REALDENSEFACE_TWO_VIEW_DENSE_SHAPE_EXPERIMENT.md`](REALDENSEFACE_TWO_VIEW_DENSE_SHAPE_EXPERIMENT.md).

### Separate geometry/ratio hybrid result

A two-view 0.5 blend between Face Studio and projected UVFaceFusion geometry, paired with a RealDenseFace-train-only component ratio warp, improved 3dMDLab nose and central-face surface distances versus raw Face Studio. It did not improve geometry over UVFaceFusion, and its ratio MAPE advantage over either baseline is statistically uncertain with only four independent subjects. On RealDenseFace validation it was inferior to the selected dense-shape correction on whole, nose-region and ratio metrics. Keep it as a negative/tradeoff experiment rather than the selected method. See [`TWO_VIEW_UVBASE_COMPONENT_RATIO_HYBRID.md`](TWO_VIEW_UVBASE_COMPONENT_RATIO_HYBRID.md).

### Alar warp radius ablation

I selected the local ratio-warp radius using training-only folds while selecting the component ridge by ratio MAPE. Training chose a small 0.04-IWD radius (versus the prior fixed 0.12). Held-out RealDenseFace and external 3dMDLab surface and ratio results were nearly unchanged. The local warp radius is not the main cause of the hybrid's transfer tradeoff. The rerun and frozen hyperparameters are appended to [`TWO_VIEW_UVBASE_COMPONENT_RATIO_HYBRID.md`](TWO_VIEW_UVBASE_COMPONENT_RATIO_HYBRID.md).

### Signed external nose-dimension residuals

Added signed predicted-minus-scan residuals for nose length (bridge root to tip), nasal height (bridge root to subnasale), and tip protrusion from the scan eye plane to the 3dMDLab score artifact. Positive means the predicted dimension is larger than the scan measurement. Across four independent subjects, Face Studio's mean signed residuals were +46.13%, +12.03%, and +22.00% of intercanthal distance, respectively. The frozen two-view RealDenseFace dense-shape correction was +44.65%, +33.28%, and +21.16%; this confirms the correction makes the nasal-height overestimate worse on this external cohort. The UV-projected surface/component-ratio hybrid was +50.88%, +19.96%, and +26.39%. UVFaceFusion was +56.22%, +28.02%, and +30.82%. These signed values explain the absolute-error pattern: the measured nose length is consistently overestimated by these methods under this landmark protocol. They are diagnostics on only four subjects, not population estimates or tuning targets. Before changing a nose-length objective, verify the bridge/tip definitions and transferred landmark correspondence against scan annotations; the large same-direction residual across distinct mesh methods could partly reflect protocol or correspondence mismatch. The hybrid's improved ratio MAPE (4.713% vs Face Studio 6.824%) does not fix anatomical nose length and does not establish overall superiority. See `research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json`, now including `noseMeasurementSignedBiasPercentIwd`.

### Multi-metric, nose-weighted correction experiment

I added a training-only selection objective that gives equal relative weight to whole-mesh vertex error, alar-width/intercanthal ratio APE, nose-length APE, nasal-height APE, and nose-depth APE. A 300-setting grid also varied a Gaussian output weight centered on Face Studio nose/alar vertices (sigma 0.55 IWD, peak 1.0–4.0); all settings were scored by five-fold subject-held-out CV on the 232 RealDenseFace train identities. The selected candidate was `coordinates_plus_dense_shape`, ridge 10, full correction, nasal weight peak 1.5. Raw OOF-to-corrected OOF changes were 8.165 to 3.436 mm whole-vertex error, 9.061 to 4.723% ratio APE, 7.541 to 2.171% nose-length APE, 5.671 to 2.484% nasal-height APE, and 112.307 to 12.409% nose-depth APE. This looked promising in training CV, but on the untouched 11-subject validation set it regressed every metric versus the previously selected unweighted ridge-100 correction: whole mesh 3.311 to 3.487 mm, ratio APE 5.516 to 5.773%, nose length 2.037 to 2.547%, height 2.299 to 3.046%, and depth 11.437 to 11.788%. The weighted candidate was frozen and transferred to 3dMDLab without adaptation. There it had 6.584% ratio MAPE (Face Studio 6.824%), but nose surface error was 10.433 vs 8.146 %IWD and central-face error 27.255 vs 21.010 %IWD. Against the existing frozen dense corrector, its nose surface was +0.201 %IWD and central face +0.319 %IWD, both with subject-bootstrap intervals above zero. Signed nasal-height bias remained +32.48% IWD. Reject this candidate: weighting nose vertices improved some training-fold scalars but overfit and worsened held-out geometry. Keep the mesh+measurements output as a research artifact only. Full predictions and PLY files are in `research-data/realdenseface-two-view-anatomical-balanced-predictions.json` and `research-data/3dmdlab-two-view-anatomical-balanced-transfer.json`.

### Literature follow-up: GRAPE and the capture-domain gap

GRAPE (ECCV 2024) is a relevant multi-view geometry method because its central idea addresses camera-array transfer directly: build a visual hull from masks and camera projections, aggregate image features only from views visible to each voxel, then predict and refine a registered mesh with coarse and local 3D networks. It also uses an update-by-disagreement rule to reduce the effect of noisy registered-mesh and scan supervision. The paper reports cross-camera-array tests, but the in-domain training/testing experiments use calibrated synchronized capture, and its main FaMoS setup uses eight color images. Its evaluation is scan-to-mesh point-to-surface distance; it does not report Face Studio's alar/inner-eye ratio or the nose length/height/depth set. The reported millimeter values therefore cannot be ranked directly against this project's metrics. The method's two-stage volume network requires 12 GB and 22 GB GPU memory in the paper, and camera calibration is an input. I did not find an official code/checkpoint link in the paper or publication pages during this audit; treat exact reproduction availability as unverified. Sources: [ECCV paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06392.pdf), [arXiv record](https://arxiv.org/abs/2407.10193).

The actionable lesson for this project is not to import GRAPE's scores or network wholesale. It is to test whether per-region, per-view visibility and pose support can predict where the current 468-point mesh is underconstrained. Face Studio's five photos are not a calibrated synchronized camera array, so any port needs estimated per-view camera pose with an uncertainty measure and must abstain from hallucinating depth when views do not constrain it. This is more directly connected to the observed domain transfer failure than adding a larger nose-only weight: the 300-setting nose-weight sweep regressed every held-out RealDenseFace metric and worsened external surface scores. A practical next ablation is a visibility/pose-conditioned residual with train-fold-only selection, reporting full surface, nasal surface, alar ratio, nose length, height and depth, and the same frozen external scans. Existing view-yaw and regional-support ablations should be treated as prior evidence; do not repeat their scalar weight sweeps without a new pixel- or camera-conditioned cue.

### Generic pretrained visual features: local evidence

To avoid using Pixel3DMM's Ava256-trained face prior as if it were independent,
I repeated the normal decoder experiment with generic DINOv2 ViT-B/14 features
and the same 195/48/13 identity split. The held-out normal error fell from
15.97° for the scratch U-Net to 13.55° (paired 95% CI −2.80° to −2.04°,
13/13 subjects). With a train-selected calibration and 0.85 blend of the
corrected DINOv2 mesh with raw FaceStudio, face-region error fell 1.75 mm and
mesh-derived ratio MAPE fell 8.12 percentage points on the 11 complete
validation scans. A matched-sampling audit found that whole-scan error rose by
2.57 mm (95% CI +2.12 to +3.04, 0/11 improved); the earlier +0.99 mm estimate
mixed surface-sampling seeds and is superseded. A later shared per-vertex map
reduced whole-scan error relative to the 0.85 blend by 0.81 mm, but had worse
face-region error and ratio MAPE. These are tradeoffs, not overall geometry
improvements. A fold-selected two-region blend covering 401 of 468 template
vertices chose the same 0.85 strength inside and outside its scan-supported
face mask, so this coarse regional gate did not change validation output. The
generic DINOv2 LVD-142M corpus could still contain
overlapping images.
It does not yet establish transfer to casual phone capture or competitive
state-of-the-art accuracy. The independent 3dMDLab/phone-scan transfer remains
the key next gate. Full data, loss, selection and mesh audit are in
[`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).

A scan-independent local topology projection now repairs the two-view
candidate's four orientation flips and all area-ratio violations without
removing its in-domain surface gain (31.52 mm whole-scan; 12.00 mm face
region). Applying the same repair to the frozen 3dMDLab meshes leaves the
external accuracy regression unchanged. It solves mesh validity, not domain
generalization. The next loss-design lead is MOCHI (CVPR 2026): rendered
point-map and normal supervision plus a FLAME shape-manifold constraint,
instead of relying on sampled point-to-surface loss alone. MOCHI itself was
not reproduced because this worktree lacks its licensed FLAME 2023 asset and
FaMoS registration. Its official sources and the nvdiffrast-enabled local
follow-up are recorded in [`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).

I then tested a 128 x 128 rendered scan point-map and normal loss in the local
nvdiffrast trainer. It improved the reused RealDenseFace face-region mean to
11.03 mm, with clean topology after the scan-independent projection, but
increased the four-person 3dMDLab face-surface error to 25.29 %IWD (versus
22.59 for the prior two-view surface-loss model and 21.01 for FaceStudio).
Nose and ratio transfer also regressed. The current point-map implementation
therefore does not deliver MOCHI-like generalization; it is rejected as a
cross-domain fix at the tested weight. Details and exact outputs are in
[`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).

### Current toolchain recheck and FaceLift comparison (23 Dec 2026)

The current Windows Python 3.11 environment has Torch 2.11.0+cu128 and a CUDA
GPU, but no `nvdiffrast`; the Python 3.12 and 3.14 environments also lack it.
`nvcc`, the CUDA Toolkit and MSVC `cl.exe` are absent, so this environment
cannot build the missing rasterizer. This recheck supersedes earlier notes
that implied the current environment had nvdiffrast. I attempted the full
five-view point-map/normal-loss run; it stopped at import, before any training
or scoring. The earlier two-view point-map report above is a recorded prior
run and should not be mistaken for this new five-view experiment.

FaceLift (ICCV 2025) addresses synthetic-to-real appearance shift by training
its multi-view diffusion generator to reconstruct the original input view in
addition to generating identity-consistent novel views. Its output is a 3D
Gaussian head, and the paper's claims emphasize identity, detail and rendering.
That idea is relevant to future data generation, but its result does not show
improved scan-distance or nasal-measurement accuracy on our matched protocol.
MOCHI is a closer geometry reference because it predicts a dense mesh from
calibrated multi-view images and uses rendered point maps, normals and a
FLAME-manifold constraint; however, its licensed-data/model prerequisites and
our missing rasterizer prevent an exact reproduction in the active
environment. The next runnable path is therefore to keep the already staged
scan-supervised mesh experiment, correct its source/target preprocessing and
domain features, and use an authorized external scan cohort for frozen
validation. Sources: [FaceLift paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Lyu_FaceLift_Learning_Generalizable_Single_Image_3D_Face_Reconstruction_from_Synthetic_ICCV_2025_paper.pdf), [MOCHI paper](https://arxiv.org/abs/2605.01450), [MOCHI implementation](https://github.com/filby89/mochi).

A fixed outer-pair camera-axis gate selected from the RealDenseFace training
distribution passes 10/11 complete validation identities and retains a
10.68 mm whole-scan and 4.42 mm face-region gain. It abstains on all four
3dMDLab identities and returns the unmodified FaceStudio mesh. This is a
useful fail-safe within the observed camera-support mismatch, though it gives
no external gain and does not cover other domain shifts. The cutoff protocol
and paired results are in
[`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).

### Cross-view normal-fusion ablation and current frontier

Skullptor's central mechanism is cross-view attention before normal prediction,
then inverse-rendering mesh refinement. Its official repository describes a
view-aware predictor; its purpose-trained checkpoint is not redistributed
because its training data are private, while the DAViD backbone is available
with a lower-quality caveat ([paper/project page](https://ubisoft-laforge.github.io/character/skullptor/),
[official repository](https://github.com/ubisoft/ubisoft-laforge-Skullptor)).
I tested a smaller local analogue using attention across the five cached
generic-DINOv2 feature grids at corresponding normalized crop locations. On
the untouched 13-subject RealDenseFace split it reached 13.72° macro normal
error versus 13.55° for the independent-view decoder (paired +0.165°, 95% CI
[−0.144°, +0.464°], 5/13 subjects improved). This does not establish a
normal-prediction gain, and it is not an exact Skullptor reproduction:
normalized crop locations do not give explicit 3D correspondence. A
displacement-regularization sweep on the same 11 identities moved whole-scan
error from −0.081 mm at weight 0.03 to −0.299 mm at 0.24 (all 11 improved at
0.24); face-region gain narrowed from −2.06 to −1.36 mm, and ratio MAPE
improved from 20.89% to 18.51% but remained worse than FaceStudio's 15.09%.
Because the held-out split informed this sweep, these are exploratory tuning
results, not an independent validation claim. Full details and reproduction
commands are in
[`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).
An additional label-free penalty preserves the initial mesh's alar-width to
inner-canthal ratio. On these same reused identities, it held ratio MAPE at
15.10% while retaining a 0.30 mm whole-scan and 1.71 mm face-region gain.
This is a balanced exploratory result, but it preserves the FaceStudio ratio
and therefore does not correct its 15.09% baseline error. An untouched cohort
is still needed before claiming generalization.
The constraint plus frozen normal refinement was also tried on independent
two-view iBUG 3dMDLab. Nose-region surface error worsened by about 1.2% of
inner-canthal width for both displacement settings, and scan-defined ratio
MAPE moved from 6.82% to 6.98–7.04%. Thus this RealDenseFace normal method does
not transfer to the available two-view cohort; details are in the research
log. The cross-view normal branch remains a research-only negative transfer
result, not a general-purpose improvement.

MOCHI is a separate CVPR 2026 candidate: it predicts dense semantic-correspondence
meshes from calibrated multi-view photos and adds per-scene test-time
optimization ([paper](https://arxiv.org/abs/2605.01450),
[official code](https://github.com/filby89/mochi)). Its released checkpoints
make it a more direct pretrained-mesh baseline than another normal decoder,
but its runner requires the license-restricted FLAME 2023 model, and its
expected calibrated multi-view input must be mapped to FaceStudio's capture
protocol. The FLAME model is not present in this worktree, so no MOCHI inference
or accuracy claim is made. This is the highest-value next candidate if the
required FLAME asset is available under its terms; Texas 3DFRD remains
excluded. I rechecked the official CVPR 2026 repository on 28 Dec: its README
confirms the checkpoints are public, while the install script prompts for
FLAME credentials; training additionally depends on license-gated FaMoS and
large precomputed landmark archives. The public weights therefore make
inference worth prioritizing, but they do not remove the missing FLAME asset
or the need for a camera-calibration adapter. See the [official MOCHI
setup](https://github.com/filby89/mochi#1-installation) and [pretrained
model instructions](https://github.com/filby89/mochi#4-pretrained-models).

That external gate is now a small frozen-transfer pilot, not a pass. On the
four-person 3dMDLab cohort, generic-DINOv2 normal refinement increased the
nose-centered surface error by 1.55 %IWD (95% subject-bootstrap CI +1.20 to
+1.91, 4/4 people worse). Applying the RealDenseFace-train-frozen ratio
calibration and 0.85 mesh blend reduced ratio MAPE from 6.82% to 6.17%, but
the interval crossed zero (−0.65 pp, CI −4.09 to +3.47) and surface error
still increased by 1.14 %IWD (CI +0.85 to +1.43, 4/4 worse). The test used a
shared camera self-calibration from FaceStudio meshes and image landmarks
(14.86 px in-sample RMS), so it is a limited stress test rather than a
camera-calibrated deployment result. It argues against claiming external
surface-accuracy improvement from this method. Texas 3DFRD was excluded. See
the 3dMDLab transfer section in
[`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).
A follow-up landmark-normalized the larger 3dMDLab face crops to the
RealDenseFace training scale and updated camera intrinsics accordingly. It
also failed to improve transfer: the calibrated blend regressed the
nose-centered surface metric by 1.23 %IWD (CI +0.58 to +1.76) and reached
6.88% ratio MAPE versus FaceStudio's 6.82%. Crop scale alone does not explain
the negative surface transfer.

The view-support follow-up chose a hard cutoff from training-camera coverage
only: the 10th-percentile maximum pairwise view span was 75.35°. Nine of 11
complete RealDenseFace validation subjects passed; two abstained. The gate
retained a 1.44 mm face-region gain, but broader surface error still rose
1.16 mm. All four two-view 3dMDLab cases fell below the cutoff, so the gate
returned the FaceStudio baseline and avoided the normal-refinement regression
without claiming an external gain. This supports abstention outside the
trained pose-support range; it does not solve accuracy for sparse views. Full
protocol and reproduction are in the 3dMDLab transfer section of
[`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).

The proposed visibility/pose-conditioned residual follow-up was then tested
with per-vertex ridge blend weights and five-fold subject-held-out selection.
It failed to beat the frozen baseline on the training selection objective
(balanced relative score 1.135) and regressed held-out whole-surface error
(42.68 to 44.18 mm) and ratio MAPE (15.09% to 19.55%), while face-region
error improved modestly (16.92 to 15.91 mm). Predicted weights collapsed to
roughly 0.55–0.58 per validation identity. Keep this as a rejected experiment;
the camera-support abstention rule remains the only positive outcome from this
branch. Details and reproduction command are in
[`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).

The newer projected-vertex DINO corrector has a stronger localized signal but
still fails the whole-scan objective: nasal and face-region measurements
improve while whole-scan error rises 1.27 mm. On the reused validation set, a
1.0–1.5 IOD Gaussian attenuation around the nose/inner-canthal anchors brought
whole-scan error close to baseline (−0.08 mm), retained a smaller face-region
gain (−0.47 to −1.32 mm), and produced no triangle orientation flips. These
exploratory application-level settings need selection on training identities;
the same validation subjects cannot establish a final claim. See the
projected-corrector ablations in
[`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).
Selecting the radius on 44 subject-disjoint training identities chose 1.5
IOD; it improved training whole-scan error by 0.34 mm and face-region error by
1.53 mm. Applying that fixed radius to the already-used validation cohort
produced −0.08 mm whole-scan delta (CI crosses zero), −1.32 mm face-region
delta, and zero orientation flips. This supports the trade-off direction,
but is still not independent confirmation because the validation split
already informed earlier experiments.
The train-selected attenuated projected corrector was also transferred to the
four-person 3dMDLab cohort. Its face-region surface error rose by 2.09 %IWD
(CI [+0.46, +3.42], 3/4 worse); the nose-region change was inconclusive and
the ratio-MAPE interval was very wide. This confirms that the localized
RealDenseFace result does not currently transfer to two-view 3dMDLab. See the
external projected-corrector section in
[`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).

The strongest new in-domain experiment uses sampled dense scan-surface loss,
edge smoothness and triangle-area barriers. With the strongest tested area
barrier, it reduced whole-scan mean surface error from 42.68 to 32.18 mm and
face-region error from 16.92 to 12.47 mm, with no triangle flips or extreme
area ratios across the 11 reused validation scans. The face-region score also
beat local UVFaceFusion and VGGTFace outputs for all 11 subjects. Ratio error
was mixed, and alar-width/nasal-height errors still regressed. The exact five-view area-guard5 candidate has not yet been evaluated on
3dMDLab. A separately trained two-view variant from this projected-corrector
family worsened nose and face surface errors for all four subjects; that is
family-level negative transfer evidence only. The validation set has been
repeatedly used, so the controlled result is not a fresh final test. See the
dense-surface corrector section in
[`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).

Random two-view training with the dense surface loss retained the in-domain
surface gains but did not improve the four-person 3dMDLab pilot: all four
subjects had worse nose and face surface error than FaceStudio. The selected
mesh also retained four orientation flips; raising the triangle penalty did
not remove them. Thus matching the external view count did not solve the
transfer failure, and this two-view checkpoint is not topology-clean. The
latest experiment and commands are documented in the two-view follow-up of
[`SKULLPTOR_REALDENSEFACE_RESEARCH.md`](SKULLPTOR_REALDENSEFACE_RESEARCH.md).

## Newly verified external benchmark and 2026 method screen

The 2026 NeRSemble v2 single-view reconstruction task gives 391 images of 20 people and evaluates submitted posed and neutral meshes against held-out multi-view-stereo point clouds. Its toolkit provides a request-based data path and official submission format. The dataset is not staged and access terms are not yet verified; it is a candidate for a frozen single-view geometry benchmark, not an available result or a substitute for five-view validation. The exact five-view surface-plus-ratio hybrid therefore remains unvalidated on independent scans.

PercHead (CVPR 2026) is a relevant perceptual single-image head model. Its paper reports rendering and identity metrics (PSNR, SSIM, LPIPS, DreamSim and ArcFace), not scan-to-mesh geometry, so it cannot establish better anatomical measurements. A 2026 high-fidelity topology method adds curvature and conformal constraints but its public abstract emphasizes topology and an artist study rather than scan-distance accuracy. These methods suggest geometry regularizers and image-conditioned priors, but the current evidence still favors evaluating the surface-plus-ratio hybrid with a locked scan-based protocol before claiming improvement.

## Current multi-view frontier recheck (24 Dec 2026)

The latest directly relevant published system is UVFaceFusion (ACM TOG 45(6),
Dec 2026). Its pipeline lifts VGGT point maps into Pixel3DMM UV coordinates,
canonicalizes views, and learns mask-aware feature fusion plus point-map
completion. Its main evaluation uses 16 views; the authors also report a
four-view setting. Their four-view table reports mean Chamfer errors of
1.31 mm on H3DS, 1.06 mm on NeRSemble, 1.02 mm on EmoTalk3D, and 1.12 mm on
RenderMe-360, against 1.37, 1.09, 1.21, and 1.28 mm for VGGTFace. These are
paper-reported benchmark results after similarity alignment and rigid ICP,
not alar/inner-eye measurement accuracy. The authors' view-count sensitivity
reports relative Chamfer 1.30 at three views and 1.20 at four views versus
1.00 at sixteen views; a retrained four-view model improves severe one-sided
view imbalance. Source: [UVFaceFusion paper and supplement](https://doi.org/10.1145/3842523),
Sections 4.1–4.2 and supplement Tables 1 and 3/Fig. 3.

This is not a distant baseline for Face Studio: the current study already
uses UVFaceFusion outputs and its UV topology as the strong multi-view
reference. The local RealDenseFace view-subset audit likewise does not show a
clear three-view win: the training-selected three-view subset scored 5.970 mm
whole-vertex and 3.320 mm on the 12 nose vertices on the reused 11-person
validation split, versus 5.727 and 3.337 mm for all five views. Its ratio APE
was 15.71% versus 14.95%. The broader median across all three-view subsets
gave 5.842 mm whole-vertex error and 14.68% ratio APE. These scan-mapped
correspondence results are not the paper's Chamfer metric, and the validation
identities have already informed multiple experiments; they are a sparse-view
diagnostic, not fresh confirmation. Source:
`research-data/realdenseface-view-subset-scan-ablation-scores.json`.

The first sparse-view follow-up is now implemented as a research adapter in
`research/experiment_uvfacefusion_three_view_vertex_corrector.py`. It samples
three canonical per-view UV geometry maps at the 468 Face Studio vertices and
trains a scan-supervised per-vertex ridge residual with nested subject-held-out
selection. On the reused 11-person RealDenseFace validation subset, its
topology-guarded output improves mapped surface errors over the five-view
UVFaceFusion replay but has a higher ratio MAPE; details and the BF16
low-memory inference limitation are in
`docs/RESEARCH_COMPLETION_AUDIT.md`. The official fusion training code remains
unreleased, so this is not a retrained UVFaceFusion model.

The training-only local ratio warp is now selected (beta 0.25, radius 0.18
IOD). On the reused 11-person validation subset, it reduces whole-face error
to 3.895 mm and nose-12 error to 2.210 mm while reducing width/IOD MAPE to
8.51%, close to five-view UVFaceFusion at 8.06%; see the completion audit for
paired uncertainty and topology checks. A separately trained two-view
front/profile model (views 0 and 4) gives 2.812 mm whole-face and 1.440 mm
nose-12 error in training OOF, and 3.670 mm whole-face, 2.107 mm nose-12, and
8.54% ratio MAPE on the reused validation subset. The four-person 3dMDLab
transfer check is now scored: alar-ratio MAPE is 5.19% versus 6.82% for Face
Studio, but scan-aligned nasal surface error is 19.23% IWD versus 14.58% for
Face Studio. The learned residual alone has 19.18% IWD surface error and
4.64% ratio MAPE, so the local warp adds a small geometry cost and also
slightly worsens ratio on this cohort. This is negative external geometry
transfer evidence and means the candidate should not be presented as a
general mesh-accuracy improvement. A subject-held-out-trained per-vertex
scalar gain calibration barely changed either validation or external scores,
so it did not repair the domain shift. A frozen RealDenseFace+3DWF endpoint
model is less harmful than the dense residual on the same small transfer,
but adding both corrections further worsens nasal surface and ratio errors;
the gains do not compose. On a separate 90-identity 3DWF sensor-cloud
transfer, the RealDenseFace-only three-view model reduced held-out nose-tip
error by 0.339 pp IOD and opposite-mouth error by 1.230 pp, while symmetric
surface error changed by +0.017 pp (subject-bootstrap interval crosses zero).
The topology guard attenuated most corrections, and the 2K clouds are low
resolution; this is targeted landmark evidence, not a whole-mesh win. The
training-only smoothing sweep selected zero smoothing. One CPU FP32
validation pilot changed the corrected mesh by 0.585 mm mean versus the BF16
cache, so cohort-level precision parity remains open. Do not tune nasal shape
on the single Faro subject. A clean, unused external scan cohort remains
necessary for a strong generalization claim; FaceScape and Stirling/ESRC
require signed research agreements, and Texas 3DFRD is excluded per the
user's instruction.

The nested 3DWF shape model plus RealDenseFace residual now gives a small
same-cohort surface gain over Face Studio (−0.167 pp IOD) and a clear
opposite-mouth gain (−1.000 pp), while 3DWF-only remains 0.070 pp better on
surface error. A nested geodesic-mask search selected the exact global
residual in all five folds; localized mouth fields did not improve that
trade-off. This is the strongest joint result on the staged sensor-cloud data,
but the low-resolution reference and prior project use prevent a broad phone
or high-resolution scan claim. On the single staged Pixel-Face structured-light
scan, the frozen 3DWF ensemble plus RealDenseFace residual was worse than the
matched RealDenseFace-only correction on nose surface, tip error and ratio.
This is another limited transfer diagnostic, not population evidence, but it
does not support adding the 3DWF residual for independent high-resolution
geometry.

The Pixel-Face surface comparison also changed rank when I removed alar
anchors from scan alignment. Eye-and-chin alignment favored VGGTFace over
UVFaceFusion on the same one-person nose crops, while the alar-anchored
protocol favored UVFaceFusion. Treat this as an alignment sensitivity and
avoid a single-scan method ranking until a larger independently annotated
cohort is available.

Other recent candidates do not currently offer a more reproducible route:
Pixel3DMM's official full fitting requires licensed FLAME assets; GLVD's
published NeurIPS 2025 method has no official runnable model repository or
checkpoint in the checked public project; ToFu's official multi-view code
requires known camera calibration and its trained model is provided by
request. Sources: [Pixel3DMM official instructions](https://github.com/SimonGiebenhain/pixel3dmm),
[GLVD paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/60ad54a20c2ee3a2ff414ad664d2af44-Abstract-Conference.html),
[ToFu code and model access](https://github.com/tianyeli/tofu).

## Metric-estimator robustness and consequences for this project (2026-12-23)

A recent modular benchmark, [M3DFB](https://arxiv.org/abs/2505.18025), separates alignment, correspondence, distance and correction choices and evaluates 16 error estimators against 10 reconstruction methods on two real and two synthetic datasets. Its authors report that plain ICP-based estimation can distort the ranking among leading methods. Their more consistent estimators include landmark-based elastic registration with topology-consistency correction (E12); removing the correction increases rank inconsistency substantially. The [reference implementation](https://github.com/sariyanidi/M3DFB) makes these stages explicit. These findings concern the estimator's ability to recover true ranking, not an endorsement of elastic registration as an anatomical measurement protocol.

This does not invalidate the project's AST-Face results: the main AST comparison uses the same registered 468-point topology and direct corresponding-vertex Euclidean errors, without ICP or elastic registration. For scan cohorts with different topology, project results use fixed non-nasal anatomical alignment and custom nearest-surface or nearest-vertex diagnostics; those must remain distinct from NoW leaderboard error and from M3DFB E12. In particular, elastic alignment must not be used to score the nose-width or endpoint errors, since it can absorb the displacement those metrics are meant to measure.

Protocol update for future external-scan studies: keep registered-correspondence error as the primary metric where available; for different-topology scans, report fixed anatomical alignment plus a declared point-to-triangle surface distance and region masks, together with a sensitivity analysis using a documented alternative estimator such as M3DFB E12. Report ICP only as an additional alignment sensitivity result. Keep scan-anchored ratio, width, length and height errors independent of nonrigid surface alignment. Do not pool rankings across these protocols.

## Updated model direction after checking existing experiments

Pixel3DMM remains a relevant method: it predicts per-pixel FLAME UV coordinates and surface normals, then fits FLAME from those dense cues. Its benchmark separates posed from neutral geometry and reports that these tasks do not rank methods identically. This supports careful expression-specific evaluation, but it does not establish that explicit identity/expression factorization will improve Face Studio.

The repository already contains a five-view GLVD-inspired dynamic-anchor corrector. It predicts 3D anchor displacements and conditions per-vertex updates on them, but does not explicitly factor identity from expression. It improved RealDenseFace validation surface error by 13.694 mm whole face and 4.476 mm face region, then regressed on all principal AST geometry/ratio comparisons: 7.365 mm whole and 5.410 mm nose-12 versus 4.569/2.646 mm for Face Studio and 4.443/4.340 mm for UVFaceFusion; ratio MAPE was 14.719% versus 14.214% and 7.385%. See the detailed paired evidence below. Thus another unconstrained image-conditioned vertex residual is not the next useful experiment.

An explicit shared-neutral-identity/per-view-expression model remains scientifically distinct, but current RealDenseFace training records provide a shared registered target per five-view capture rather than verified expression-specific scans for each view. The accessible 3dMDLab expression-matched set has only four independent people. I should not fit a population model or present an expression disentanglement result from that sample. The decisive next step for this hypothesis is a sufficiently sized, authorized multi-expression scan cohort with synchronized input views. Meanwhile the existing GLVD-inspired run is retained as negative evidence about cross-domain transfer, not rebranded as an expression-aware model.

## Detailed GLVD-inspired dynamic-anchor audit

The earlier turn suggested a shared neutral mesh with per-view expression variables as a possible next architecture. Inspection of the current worktree shows a closely related GLVD-inspired model has already been trained: `research/experiment_glvd_dynamic_anchor_corrector.py` adds predicted 3D anchor displacements and conditions a per-vertex residual on them, while pooling projected image features from five views. It is not an exact GLVD reproduction and it does not explicitly factor identity from expression, so it is not identical to the proposed formulation.

On the reused 11-identity RealDenseFace validation split, its scan-surface loss reduced whole-surface error from 42.676 to 28.982 mm (paired change -13.694 mm, 95% CI [-15.902,-11.485], all 11 improved) and face-region error from 16.919 to 12.443 mm (-4.476 mm, CI [-5.070,-3.898], all 11 improved). This in-domain improvement did not transfer to AST-Face: on 96 controlled-render subjects, whole-468 error was 7.365 mm versus 4.569 mm for Face Studio and 4.443 mm for UVFaceFusion; nose-12 error was 5.410 mm versus 2.646 and 4.340 mm. Its width/IOD MAPE was 14.719%, versus 14.214% for Face Studio and 7.385% for UVFaceFusion. The candidate was worse than Face Studio on whole/nose geometry and ratio; it was also worse than UVFaceFusion on all three. A ratio hybrid fixed the ratio at the UVFaceFusion target but worsened whole and nose errors further to 7.384 and 5.689 mm. These are exploratory, previously used cohorts, but the transfer regression is large and consistent.

Therefore the next experiment should not simply add another unconstrained anchor-conditioned vertex residual. The explicit identity/expression factorization remains untested, but the current five-view RealDenseFace supervision provides one registered target per subject capture and does not give reliable expression-specific ground truth per view. The accessible expression-matched 3dMDLab set has only four independent people and is too small to train a general factorization. A valid population test needs an authorized multi-expression scan dataset or another carefully constructed subject-disjoint scan cohort. Keep the existing GLVD-inspired result as evidence that in-domain surface loss is insufficient to solve capture-domain transfer.

Source outputs: `research-data/glvd-dynamic-anchor-ablation/realdenseface-train-validation.json` and `research-data/glvd-dynamic-anchor-ablation/ast-transfer.json`. Reproduce with `python research/experiment_glvd_dynamic_anchor_corrector.py`; AST-only scoring is included in that runner.
