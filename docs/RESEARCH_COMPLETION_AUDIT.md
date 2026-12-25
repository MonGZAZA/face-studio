# Research objective completion audit

## Current code audit (verified in the worktree)

The application already produces both outputs requested in the research
mission:

- `src/reconstruct/reconstruct.ts` calls the multi-view `fuseShape` stage and
  returns a `FaceModel` containing mesh positions, canonical triangle
  connectivity, UVs, texture, and capture statistics. The app mesh has 468
  canonical MediaPipe vertices; it is a template-topology facial surface,
  not a dense scan or high-frequency pore-level reconstruction.
- `src/analysis/metrics.ts` computes face dimensions and ratios from the
  reconstructed position array. The measurement and mesh are therefore
  coupled, but a ratio can still be accurate while other mesh regions are
  wrong. Surface metrics and direct component errors remain necessary.
- Scan-supervised endpoint heads in `src/research/` remain research modules;
  the source search found no import from the production reconstruction or
  Studio path. The graph-refiner is the explicit exception: it is exposed only
  through the opt-in `counterfactualGraphRefiner` option and is disabled by
  default. Benchmark scores for all research heads must not be presented as
  default app output.

The AST-Face archive and staged neutral folder each contain 98 subject IDs,
and `registration.json` contains 98 rows. The five-render detector cache has
97 complete subjects because subject 90 lacks a usable detection at +60°.
Thus “98 registered reference meshes” and “97 usable five-view evaluation
subjects” are both correct but describe different counts. AST-Face is a
controlled registered-mesh dataset (not a casual-phone, independent-scanner
benchmark) and its local research release is marked CC BY-NC-ND 4.0 in the
branch notes.

The current tested ratio comparison is 3.211% MAPE for fold-calibrated
UVFaceFusion versus 6.565% raw UVFaceFusion and 14.214% for the Face Studio
replay on the same 96-subject comparison. Calibration is trained within the
subject folds, so it is a controlled result for this ratio and dataset; it is
not evidence of state-of-the-art whole-mesh accuracy. On the small Pan Shot
phone cohort, the selected endpoint head's 15.693% point estimate versus
16.338% Face Studio has an interval crossing zero. The current files therefore
do not establish a reliable real-phone win.

The first exact-frame five-view geometry comparison is now executed and saved
in `research-data/five-view-mesh-benchmark.json`; its runner is
`src/research/fiveViewMeshBenchmark.run.test.ts`. It rebuilds current Face
Studio fusion from the same five image hashes used in the official dense-model
ratio comparison, excludes the one exact-frame detector failure (subject 80,
view 3), and uses 7-fold subject-disjoint outer evaluation. PCA rank and ridge
strength are chosen in an inner five-fold subject split. Evaluation applies a
single seven-semantic-landmark rigid alignment, preserves scale, and does not
use ICP or per-region alignment.

| Metric (lower is better) | Current five-view fusion | Nested shape correction | Change |
|---|---:|---:|---:|
| Corresponding-vertex mean error | 4.569 mm | **1.767 mm** | −61.3%; paired 95% CI for candidate minus baseline [−2.927, −2.678] mm |
| Nose-group vertex error | 2.646 mm | **1.776 mm** | −32.9%; paired 95% CI [−0.969, −0.766] mm |
| Eye-group vertex error | 3.470 mm | **1.190 mm** | −65.7% |
| Lower-face-group vertex error | 7.670 mm | **2.575 mm** | −66.4% |
| Alar-width MAE | **1.646 mm** | 1.735 mm | +0.089 mm (slightly worse) |
| Inner-eye-distance MAE | 4.405 mm | **0.713 mm** | −3.692 mm |
| Nose-length MAE (nasion to pronasale) | 4.458 mm | **1.052 mm** | −3.406 mm |
| Nasal-height MAE (nasion to subnasale) | 5.340 mm | **1.076 mm** | −4.263 mm |
| Nose-width / inner-eye-distance MAPE | 14.214% | **4.202%** | −10.012 percentage points; paired 95% CI [−11.081, −8.899] pp |

The 4.202% corrected ratio MAPE is better than raw UVFaceFusion on the exact
96-subject intersection (6.565%; paired change −2.364 pp, 95% CI
[−3.176, −1.517]) but worse than its training-fold-calibrated result (3.211%;
correction minus calibrated UVFaceFusion +0.990 pp, 95% CI [+0.446, +1.541]).
So this is a strong improvement over current fusion geometry and raw-model
ratio readout, but it is not the best ratio result. The slight regression in
alar width despite lower nose-group error shows why the next ablation must add
explicit component supervision or a held-out nasal-width objective; a ratio
loss alone could improve the denominator while leaving the user's nose-width
complaint unresolved.

This cohort still contains registered 468-point meshes rather than dense
independent physical scans, and the transform is estimated from seven
evaluation landmarks. The result is held-out identity evidence within this
controlled dataset, not proof of phone generalization or whole-face superiority
over published dense mesh methods. Next compare the shape-correction output
against accessible dense scan references and run a measurement-aware loss
ablation that reports alar width, nose length, nasal height, nose-region error,
and whole-face error separately.

### Graph-refiner audit update

The proposed graph residual is now implemented in both Python and the Face
Studio reconstruction API (`counterfactualGraphRefiner: true`). A 7-fold
subject-disjoint AST-Face training control scores **8.348%** ratio APE and
**4.427 mm** vertex RMSE, improving raw fusion but remaining behind the nested
shape correction (**4.202%**, **2.666 mm**) and fold-calibrated UVFaceFusion
(**3.211%**). A RealDenseFace-trained transfer was positive on AST-Face but
negative on the staged 4DMaja real-photo case (**16.559% → 26.795%**). These
results rule out presenting the graph residual as a validated universal model;
it remains a reproducible research ablation pending a larger independent
scan-backed cohort.

### Measurement-aware nasal-width ablation (negative result)

To test whether an explicit measurement head could repair the small alar-width
regression, we trained a fold-local ridge predictor of scan-defined 3D alar
width from the full observed shape, then changed only the two alar vertices in
the nested shape-corrected mesh. Its ridge penalty was selected inside each
outer training fold using five-fold subject-disjoint validation on alar-width
MAE. The exact 96-subject five-view AST-Face split and fixed seven-point rigid
evaluation alignment were unchanged.

| Metric | Shape correction | Plus width head | Paired delta (95% bootstrap CI) |
|---|---:|---:|---:|
| Whole-mesh vertex error | 1.7669 mm | 1.7669 mm | +0.00004 mm [−0.00005, +0.00015] |
| Nose-region error | 1.7765 mm | 1.7782 mm | +0.00175 mm [−0.00210, +0.00581] |
| Alar-width MAE | 1.7353 mm | 1.7907 mm | +0.0555 mm [−0.0313, +0.1419] |
| Nose-width / inner-eye ratio MAPE | 4.2019% | 4.3329% | +0.1310 pp [−0.0793, +0.3360] |

This hypothesis is rejected: the calibrated width head did not improve width
or ratio accuracy, and its paired intervals include no effect. A two-point
edit is also not a satisfactory geometric correction by itself. This motivated
the following spatially coherent nasal blend ablation.

### Smooth nasal blend ablation

The follow-up uses a fixed Gaussian spatial mask over the canonical nasal
landmarks (sigma 0.45 cm). Inside this mask, it blends the raw multi-view
fusion with the globally corrected mesh; outside it, the global correction is
unchanged. For vertex i, the output is
`corrected_i + (1-alpha) * w_i * (raw_i - corrected_i)`. Alpha was selected
from `{0, 0.25, 0.5, 0.75, 1}` in inner subject-held-out folds to minimize the
sum of nasal-region mean vertex error and alar-width MAE, both in millimeters.
All 96 outer-test cases selected alpha=0.75.

| Metric | Global correction | Smooth nasal blend | Paired delta (95% bootstrap CI) |
|---|---:|---:|---:|
| Whole-mesh mean vertex error | 1.7669 mm | 1.7701 mm | +0.00317 mm [−0.00327, +0.00961] |
| Nose-region mean vertex error | 1.7765 mm | 1.7997 mm | +0.02329 mm [−0.00037, +0.04566] |
| Alar-width MAE | 1.7353 mm | 1.6916 mm | −0.04371 mm [−0.10071, +0.01082] |
| Nose length MAE | 1.0520 mm | 1.3346 mm | +0.2826 mm |
| Nasal height MAE | 1.0764 mm | 1.6421 mm | +0.5657 mm |
| Nose-width / inner-eye ratio MAPE | 4.2019% | 4.0617% | −0.14020 pp [−0.28057, −0.00520] |

The local blend gives a small paired ratio improvement over the global shape
correction, while the alar-width interval still crosses zero. Nose length and
nasal height get worse, so it does not improve the full set of nasal
measurements. It beats raw UVFaceFusion ratio MAPE (6.565%; delta −2.504 pp,
95% CI [−3.307, −1.657]) but remains behind fold-calibrated UVFaceFusion
(3.211%; delta +0.850 pp, 95% CI [+0.343, +1.365]). Treat this as an
exploratory trade-off, not a selected final method or a general mesh win.

### Nested joint nasal component ablation

I extended the same 7-fold subject-disjoint benchmark to tune both the
Gaussian nasal blend radius `{0.25, 0.45, 0.65, 0.90} cm` and retained-raw
blend weight `{0, 0.25, 0.5, 0.75, 1}`. Within each outer training split,
the geometry correction was refit in inner subject folds. The blend setting
was selected by the equal-weight sum of nasal-region mean surface error,
alar-width MAE, nose-length MAE, and nasal-height MAE, all measured in mm.

All 96 outer-test subjects selected `alpha=1`, `sigma=0.25 cm`, which is
exactly the global shape-corrected mesh with no local blend. Consequently,
all six paired deltas (whole mesh, nasal region, width, length, height, ratio)
were exactly zero. This rejects a local raw/corrected blend under the
multi-component objective: the validation procedure preferred preserving the
global correction. It does not prove that a learned local nasal predictor
cannot help; that would require a different residual model and a separate
held-out test. The rerun and selected settings are in
`research-data/five-view-mesh-benchmark.json`; implementation is in
`src/research/fiveViewMeshBenchmark.run.test.ts`.

### Learned coherent nasal patch predictor

As a different hypothesis, I added a fold-trained ridge head that predicts
all coordinates in a local nasal patch from the full observed shape, then
blends that patch into the global shape-corrected mesh with Gaussian spatial
weights. Rank remains selected for the global correction; local ridge penalty,
patch radius `{0.15, 0.20, 0.30, 0.45, 0.65, 0.90} cm`, and blend strength
`{0, 0.25, 0.5, 0.75, 1}` are selected inside the outer training fold using the same four-component
nose objective. Outer evaluation still uses the exact five-frame replay and
one seven-anchor rigid alignment; no scale change or ICP is allowed.

Across the 96 AST-Face outer-test subjects, the global correction scored
1.7669 mm whole-mesh error and 1.7765 mm nose-region error. After extending
the radius grid downward to `{0.15, 0.20, 0.30, 0.45, 0.65, 0.90} cm`, the
patch candidate scored 1.7666 mm and 1.7652 mm, respectively. All folds
selected the lower boundary `0.15 cm`, with blend strength 0.25 or 0.50;
this boundary selection makes the local-scale result sensitive to the tested
grid and needs another validation cohort. Alar-width MAE changed from
1.7353 to 1.7168 mm; nose-length MAE rose slightly from 1.0520 to 1.0814 mm;
nasal-height MAE changed from 1.0764 to 1.0749 mm; ratio MAPE changed from
4.2019% to 4.1416%. All paired bootstrap intervals include zero: nose-region
delta -0.0113 mm [-0.0283, +0.0059], whole mesh -0.00030 mm [-0.00294,
+0.00234], width -0.0184 mm [-0.0767, +0.0415], and ratio -0.0603 pp
[-0.2087, +0.0877]. Thus this is not a confirmed improvement. The small
point-estimate gain supports testing a more expressive, independently
validated local model, but does not justify replacing the global correction.
The executable model is `src/research/nasalPatchCorrection.ts`; all folds,
scores, and selected settings are in `research-data/five-view-mesh-benchmark.json`.

The frozen patch was also transferred without adaptation to the independent
four-subject 3dMDLab scan pilot. Against the AST global correction, it lowered
nose-length error by 2.049 %IWD, nasal-height error by 1.360 %IWD, and
tip-projection error by 0.613 %IWD (each four-subject paired bootstrap
interval excluded zero). Nose-surface distance changed only -0.004 %IWD
([-0.032, +0.026]); ratio MAPE worsened by +0.929 pp ([-0.029, +2.531]).
Compared with uncorrected Face Studio, the patch's nose surface error is still
12.987% IWD versus 8.146% IWD, so the scan pilot does not show a mesh-surface
gain. It also has worse nose-length, nasal-height, and tip-projection errors
than raw Face Studio. The patch's lower ratio point estimate is not significant
against raw Face Studio or UVFaceFusion with four subjects. This result does
not improve the production baseline; full output and limitations are in
`docs/3DMDLAB_EXTERNAL_SCAN_RESULTS.md`.

### External scan and metric-estimator evidence

The local iBUG 3dMDLab pilot contains only four independent people (eight
expression-specific scan references). On its scan-defined alar-width / inner-
canthal-distance ratio, UVFaceFusion has 9.20% subject-mean MAPE and VGGTFace
71.74%; the small sample makes both estimates exploratory. UVFaceFusion's own
template prior is 4.09% on the same four subjects, lower than its image-based
prediction. This warns that the model output can worsen a ratio already close
to the cohort prior, and that a four-person ratio check cannot validate general
3D identity reconstruction. Results are in
`research-data/dense-benchmark/3dmdlab-ratio-results.json`.

The M3DFB evaluation paper decomposes face reconstruction error into cropping,
correspondence, alignment, and scan-distance choices and finds that ICP-based
estimators can distort method ranking. That supports reporting our AST
corresponding-vertex score separately from external scan surface distances and
not treating the current rigidly aligned AST score as a universal mesh score.
Source: Sariyanidi et al., *3D Face Reconstruction Error Decomposed: A Modular
Benchmark for Fair and Fast Method Evaluation*, FG 2025,
https://arxiv.org/abs/2505.18025 and
https://pmc.ncbi.nlm.nih.gov/articles/PMC12380054/.

### Exact-frame external 3dMDLab reconstruction pilot

We ran the Face Studio detector and two-view `fuseShape` path on the exact
eight photos already used by UVFaceFusion and VGGTFace. The LSFM-registered
scans were not used by reconstruction. Face Studio outputs a 468-vertex mesh
and mesh-derived alar width, inner-canthal distance, ratio, nose length, and
nasal height. On scan-defined ratio error, the four-subject mean MAPE is
**6.82%** for Face Studio versus **9.20%** UVFaceFusion and **71.74%** VGGTFace.
The paired four-subject Face Studio minus UVFaceFusion difference is
−2.38 percentage points, 95% subject-bootstrap interval [−4.93, +0.18]; it
includes zero and does not establish a win.

A uniform 30,000-point-per-mesh nose-surface diagnostic, aligned by seven
non-nasal eye, mouth, and chin landmarks, gives 8.15% IWD for Face Studio,
7.48% for UVFaceFusion, and 26.07% for VGGTFace. Face Studio is worse than
UVFaceFusion by +0.67 %IWD, with four-subject paired bootstrap interval
[+0.33, +1.18]. This custom metric is not the official ITWMM score and uses
neutral-template-transferred correspondences for baseline eye/mouth/chin
points. It provides no evidence of superior Face Studio nose geometry. The
numbers remain exploratory; the evaluator and exact-frame mesh artifacts are
`research/score_3dmdlab_face_studio_surface.py`,
`research-data/3dmdlab-face-studio-landmarks.json`,
`research-data/3dmdlab-face-studio-meshes.json`, and
`research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json`.

The same scorer now reports a scan-masked central-face surface diagnostic.
Using one 68-landmark jaw/brow convex hull with a fixed forehead extension,
Face Studio is at 21.01 %IWD and UVFaceFusion at 18.02 %IWD; the paired
FaceStudio-minus-UV interval is [+1.83, +4.17]. The custom mask is scale-
normalized and still has only four independent subjects, but it shows the
same direction as the nose-only surface result: the matched external scan
pilot does not support a mesh-geometry win for Face Studio. The ratio warp
changes central-face surface error by effectively zero. This result is
documented with its mask construction and limits in
`docs/3DMDLAB_EXTERNAL_SCAN_RESULTS.md`.

I also froze the AST-Face rank-30/lambda-1 shape correction and alpha-0.75
nasal blend from subject-held-out AST folds, trained on the 96 complete
five-view cases, and transferred them to 3dMDLab without scan adaptation. The
ratio MAPE fell to 3.66% (3.20% with the blend), while the nose surface error
rose to 12.99% and central-face error to 28.06% (raw Face Studio: 8.15% and
21.01%; UVFaceFusion: 7.48% and 18.02%). The correction therefore improves
the ratio point estimate while substantially worsening geometry. Treat this
as a domain-transfer failure, not a model win. The complete method and
uncertainty results are recorded in `docs/3DMDLAB_EXTERNAL_SCAN_RESULTS.md`;
the training runner is `src/research/astShapeTransfer3dmdlab.run.test.ts`.

The separate held-out RealDenseFace-Ava256 test runs Face Studio on the same
five images used by UVFaceFusion and VGGTFace. MediaPipe missed one profile
view for two subjects, so all-method results use the remaining 11 identities.
Current Face Studio obtains 15.09% alar-width / inner-canthal-width ratio
MAPE. AST-Face-only geometry-selected and ratio-selected shape corrections
reduce this to 8.44% and 8.21%, respectively; UVFaceFusion scores 7.82% and
VGGTFace 12.93%. The ratio-specific AST selection changes its own nested AST
score only from 4.202% to 4.173%. On RealDenseFace the ratio-selected model's
difference from UVFaceFusion is +0.39 percentage points (subject-bootstrap
95% CI [−3.51, +5.16]), which does not demonstrate superiority. Its alar-width
MAE is 2.49 mm versus 2.37 mm for UVFaceFusion. These ratios use scan-derived
UV-atlas endpoints, not manual clinical marks. See
`docs/REALDENSEFACE_FACE_STUDIO_EXTERNAL.md` for protocol and reproduction.

A follow-up same-domain calibration used 232 of the 243 RealDenseFace training
subjects with complete five-view Face Studio detection. Five-fold subject-held-
out selection chose a combined ridge model using five per-view ratios and
normalized nasal length/height/depth (6.62% training MAPE), but it scored 8.70%
on the untouched 11-subject validation intersection. A scalar calibration
scored 8.69%; AST ratio-selected mesh correction scored 8.21%, and adding
RealDenseFace log-affine calibration to that correction scored 8.29%.
UVFaceFusion remains at 7.82%. The lower training error did not transfer, and
no same-domain calibration beats the matched baseline. These calibrators alter
reported ratios only, not the mesh.

A secondary RealDenseFace-trained component-ridge transfer pilot applied the
frozen component model to four 3dMDLab subjects, then smoothly warped each Face
Studio mesh to realize its predicted alar ratio. Ratio MAPE was 5.63% versus
6.82% for raw Face Studio and 9.20% for UVFaceFusion; the paired
component-transfer minus UVFaceFusion interval is [−7.50, +0.22] pp and
crosses zero. The custom nose-surface score was 8.154 %IWD after the warp
versus 8.146 before it; the paired interval [−0.022, +0.027] shows no
measurable surface change. This four-person result is an exploratory ratio
point gain, not a confirmed model win or whole-mesh improvement. See
`docs/3DMDLAB_EXTERNAL_SCAN_RESULTS.md`.

Recent methods inform that choice but are not interchangeable baselines:
[Pixel3DMM](https://arxiv.org/abs/2505.00615) predicts dense UV and normal
cues and fits FLAME; its local UV checkpoint was replay-verified, but exact
full reconstruction remains blocked by the licensed FLAME2023 asset.
[FaceLift (ICCV 2025)](https://openaccess.thecvf.com/content/ICCV2025/papers/Lyu_FaceLift_Learning_Generalizable_Single_Image_3D_Face_Reconstruction_from_Synthetic_ICCV_2025_paper.pdf)
hallucinates side/back views and produces Gaussian splats, so its
appearance/detail claims do not directly establish a comparable metric-mesh
score. [High-Fidelity Single-Image Head Modeling (2026)](https://arxiv.org/abs/2605.04524)
uses curvature/conformal constraints and reports strong artist usability, but
that is not itself evidence of lower scan-surface error on our cohort. The
next additions should be ranked by matched held-out geometry, not rendering
quality or incompatible published numbers.

Verification performed for this audit: `python research/verify_research_deliverables.py`
passed (58 required artifacts, 25 comparison rows, six AST-Face rows), and
`npm test` passed (132 files, 657 tests; five files/tests skipped). These checks
confirm current artifacts and application tests, not a claim that all research
deliverables are complete or that a new model beats the field.

This checklist maps the research objective to current evidence. It is meant to
prevent a controlled AST-Face result from being presented as a general scan
benchmark.

| Requirement | Evidence in this branch | Status |
|---|---|---|
| Baseline pipeline inspection | `docs/SINGLE_IMAGE_RESEARCH_REPORT.md`, source under `src/research/` | Complete |
| Recent literature review | `docs/LITERATURE_GAP.md` and the focused query/screening record in `docs/LITERATURE_SEARCH_LOG.md`; includes MICA, MoSAR, Pixel3DMM, FaceLift, RealDenseFace, Face Anything, SS3DFR, NoW, VGGTFace and GeoFace | Complete for the declared focused search; no claim of exhaustive coverage |
| Existing-pipeline baseline measurement | AST-Face landmark lift and five-photo Face Studio replay | Complete |
| Implemented improvement | Subject-held-out PCA/ridge shape correction and scan-supervised endpoint heads | Complete |
| Same-split comparison | Seven subject folds for AST-Face; frozen 97-subject five-photo manifest for official models | Complete |
| Ablations | Population mean, PCA-only, dense-cue weighting, bootstrap ensemble, symmetry, pairwise, bundle and local-blend ablations | Complete |
| Official research baselines | UVFaceFusion, VGGTFace and MICA executed locally; DAD-3DNet checkpoint scored on matched AST renders with approximate endpoints; Pixel3DMM UV checkpoint loaded and replay-verified; DF-MVR checkpoints obtained but exact inference is blocked by POSIX `SharedArray`, licensed BFM09 and private Pixel-Face assets; GLVD was screened but has no public checkpoint/preprocessing package for exact reproduction | Partial |
| Statistical uncertainty | Paired bootstrap and sign-flip tests in `research/statistical_benchmark_report.py` | Complete for executed cohorts |
| Regional geometric metrics | Nose, eyes and lower-face errors; AST surface and Multiface diagnostics | Complete, with protocol caveats |
| Real-photo transfer | Pan Shot, Multiface, 4DMaja, Stirling and CaFCA audits | Complete as small exploratory cohorts; CaFCA subject 3 remains excluded because the official detector finds no face in the extreme profile view, even after installing the upstream `pyfacer` dependency |
| AST shape-correction transfer to phone photos | Rank, ridge strength and correction blend selected using AST-only subject folds; frozen on Pan Shot final (n=9) and fresh (n=6); replay/hash fidelity caveat recorded in `docs/EXTERNAL_DATASET_AUDIT.md` | Executed negative transfer pilot; midpoint error worsened and reference-interval uncertainty remains broad |
| Dense real-scan fixed-frame benchmark | Completed official UVFaceFusion inference and scan-supervised endpoint training on all 243 RealDenseFace-Ava256 train identities; evaluated on its disjoint 13-subject validation split and 15 Pan Shot phone sets; HSRD-100 and UEA still lack completed compatible benchmarks, and no sufficiently large casual-phone/metric-scan cohort is present | Partial: phone generalization unsupported |
| NeRSemble SVFR preparation | Toolkit-aware official-key enumerator plus strict explicit image/point-cloud manifest validator in `research/prepare_nersemble_svfr_manifest.py` and `research/prepare_nersemble_benchmark.py`; archive is still access-gated | Preparation complete; benchmark incomplete |
| Exact NoW validation | Official evaluator cloned under `research/external/now_evaluation`; dataset access is registration-gated and no NoW images/scans are in the worktree | Incomplete |
| Exact Pixel3DMM reproduction | Official UV checkpoint runs on an AST image; its field matches the frozen UVFaceFusion UV field with mean absolute difference 0.00927 and correlation 0.9972 after encoding conversion; full tracker/FLAME reconstruction and benchmark remain unavailable; details in `docs/PIXEL3DMM_REPRODUCTION_STATUS.md` | Partial |
| RealDenseFace dense-prior inference | Released ViT-S checkpoint produces coordinate/depth/log-variance maps on a Face Studio image; official FLAME fitting is not run | Partial |
| Publication-level generalization claim | Current real cohorts are too small and heterogeneous | Not supported |
| Reproducible code and reports | Audit runner, manifests, paper draft, JSON/CSV outputs, tests and build; reusable endpoint correction, ratio measurement and hierarchical adaptation implementations in `src/research/` | Complete |
| Deliverable integrity check | `research/verify_research_deliverables.py` checks 56 required artifacts, 25 comparison rows, the complete 243-subject UVFaceFusion run, exact repeat metrics, required methods, explicit limitation records and the four-valid/one-excluded CaFCA denominator | Complete |
| Official-model dependency lock | `research/official_model_requirements.txt` pins the upstream `pyfacer` commit; the audit imports it and verifies distribution version `0.0.5` | Complete |
| Final handoff | `docs/FINAL_HANDOFF.md` consolidates measured local results, recommended claim, deferred datasets and reproduction command | Complete |
| Research presentation | `research-output/face-studio-research-v18.pptx`; 9 slides with speaker notes, rendered-slide inspection and finalizer receipt; related-work slide includes GLVD screening and the deck retains the external-validation limitation | Complete |

## Current verified measurements

* AST-Face landmark lift: 5.214 mm mean vertex error.
* AST-Face learned shape correction: 1.616 mm, 69.0% reduction.
* AST-Face ratio MAPE: 22.14% to 5.02%.
* AST-Face ratio-aware endpoint ablation: nested subject-held-out nose-width /
  inner-eye-width MAPE **3.706%**, versus 17.550% uncorrected; the full-shape
  model remains slightly better at 3.590%.
* Frozen AST-Face UVFaceFusion: 6.565% MAPE on the matched 96-subject comparison.
* Fold-calibrated UVFaceFusion: 3.211% MAPE on that same matched split.
* Pan Shot endpoint head: 15.693% versus 16.338% baseline; the confidence
  interval crosses zero.
* AST-trained full-shape correction transfer: 15.36% to 26.39% midpoint MAPE
  on Pan Shot final and 13.23% to 23.43% on fresh Pan Shot; the correction
  harms both cohorts under the tested photo prior.
* Leave-one-cohort-out Multiface endpoint head: 9.479% versus 13.115% raw
  UVFaceFusion, paired bootstrap 95% interval [-6.203, -1.032] percentage
  points. This is encouraging but small-cohort transfer evidence, not a
  population estimate.
* Real-photo domain-distance gate: 21.359% on Pan Shot, worse than the
  uncalibrated Face Studio baseline (16.338%); retained as a negative ablation.
* RealDenseFace dense-prior endpoint readout: **30.182% raw MAPE** and
  **4.412%** after a subject-held-out scalar multiplier; a regularized feature
  head reaches **3.707%**, but this is a cue-level diagnostic, not a full
  RealDenseFace reconstruction result.
* Full RealDenseFace-Ava256 scan-supervised endpoint experiment: 243/243
  training identities reconstructed with five official UVFaceFusion views;
  zero training rows skipped. On the disjoint 13-subject validation set,
  ridge endpoint correction reached **6.814%** MAPE and the ratio-aware MLP
  **7.230%**, versus **7.545%** raw UVFaceFusion. On the 11 exact-frame
  validation subjects, the MLP scored **7.264%** versus **12.643%** for Face
  Studio (paired 95% bootstrap interval for MLP minus app [-10.597, -0.980]
  pp). On 15 Pan Shot phone sets, the MLP scored **24.323%** versus **15.366%**
  for Face Studio; the point-reference degradation was **8.957 pp** (+58.29%).
  Sampling the supplied phone-reference intervals gave +3.386 pp with 95%
  interval [-2.125, +7.737], so phone-reference uncertainty is wide. The
  endpoint MLP remains research-only.
* Sparse/dense endpoint fusion: **3.444%** MAPE versus **3.433%** for sparse
  fold calibration on the same 96 AST-Face subjects; the fusion is a negative
  ablation.
* SPIGA WFLW direct triangulation: **26.24%** MAPE on fresh-v2 and **25.54%**
  on expansion (two subjects each); detector substitution alone is not a
  validated improvement.
* Nonlinear RBF identity correction: **1.6054 mm** versus **1.6077 mm** for
  the linear head on 490 samples; the 0.0023 mm gain is regionally inconsistent
  and is not treated as a meaningful improvement.
* Per-view endpoint-centred residual normalization: **18.027%** Pan Shot MAPE,
  worse than the selected set-invariant endpoint head (**15.693%**); retained
  as a negative ablation.
* Log-space endpoint/UV blend: **19.708%** Pan Shot MAPE versus **15.693%** for
  the endpoint head; rejected as a negative combination ablation.
* Pixel3DMM UV-to-AST endpoint inversion diagnostic: ran on 97 subjects but
  produced a systematic **39.60 px** mean error because the FLAME UV anchor
  topology and AST's registered 468-point topology are not directly registered.
  It is retained as an incomplete diagnostic and is not used as a 3-D accuracy
  result.
* Fixed-frame Multiface UVFaceFusion diagnostic: seven valid rows without ICP,
  pooled mean Chamfer L1 **13.537 mm** (median 13.089 mm, p90 15.850 mm).
  Fresh-v2 could not be registered because its dense correspondences were
  insufficient; this is a stricter partial diagnostic, not a complete external
  benchmark.
* Pixel-Face public scan example: three synchronized views from one subject;
  raw UVFaceFusion error **2.86%** against the released near-alar reference and
  **3.19%** against independently marked lateral-ala points. This is an
  external sanity check, not a generalization estimate.
* RealDenseFace-Ava256 was recomputed after correcting the UV vertical origin.
  UVFaceFusion is 7.545% MAPE on 13 subjects; VGGTFace is 13.318%; Face Studio
  is 12.643% on 11 valid subjects. Paired intervals cross zero. The
  local-patch endpoint refiner is 7.374% under 13-subject LOSO versus 12.810%
  for RTMPose, also with an interval crossing zero. On Pan Shot it reaches
  25.889%, worse than Face Studio at 16.338%. This is exploratory evidence,
  not a phone-photo improvement. See `docs/REALDENSEFACE_ENDPOINT_MAPPING_AUDIT.md`.
* Corrected target-trained ridge is 6.107% versus 7.545% raw UVFaceFusion
  (paired interval crosses zero); few-shot 1/2/4/8-label means are
  8.273/8.225/7.714/7.576%, near raw. RealDenseFace-only training transfers to
  Pan Shot at 27.460%; training-selected pooling reaches 23.412%, still worse
  than Face Studio (16.338%). Corrected moment alignment reaches 6.975% with a paired interval crossing zero;
  shrinkage and selective correction reach 7.794% and 9.202%; Huber and blend
  candidates do not beat the target-trained ridge. See the mapping audit.
* The rank-50, lambda-1 mixed AST/RealDenseFace shape correction reached
  1.41% ratio MAPE on six held-out Multiface five-view cases after replaying
  current photo-mode fusion weights. On an independent four-subject, two-view
  3dMDLab scan check, it worsened ratio MAPE from 6.82% to 16.25%, nose
  surface error from 8.15 to 12.53 %IWD, and central-face error from 21.01 to
  29.17 %IWD. The 3dMDLab scans were not used for fitting or selection; this is
  a clear out-of-domain failure and supports the capture gate, not a general
  accuracy claim. A separate correction trained from two same-side RealDenseFace
  views reduced its training OOF error from 9.41 to 5.14 mm, but still worsened
  3dMDLab ratio MAPE to 13.23% and both scan-surface errors. View/yaw matching
  alone did not solve transfer. Details are in
  `docs/3DMDLAB_EXTERNAL_SCAN_RESULTS.md`.
* The symmetric VGGTFace fixed-frame attempt was incomplete: every available
  row failed the minimum correspondence check, so no VGGTFace fixed-frame
  metric is reported.

## Verification run on the current worktree

* `powershell -ExecutionPolicy Bypass -File research/run_research_audit.ps1`:
  completed; all included Python tests passed.
* RealDenseFace-Ava256 validation runner: all 13 official subjects staged;
  UVFaceFusion and VGGTFace coverage files each report **13/13 completed**;
  external scorer and comparison plot completed separately from the audit
  runner.
* `python research/score_multiface_fixed_frame.py --dataset multiface-holdout`:
  completed on all three holdout subjects with no ICP; the expansion and
  fresh-v1 cohorts were also scored where registration succeeded.
* `python -m pytest -q research/test_prepare_h3ds_benchmark.py
  research/test_facescape_benchmark.py research/test_prepare_now_validation.py`:
  **6 passed**. The preparation runners correctly reject missing or incomplete
  licensed archives.
* Official NoW download access was checked against the current project page:
  the Downloads link redirects to the registration/login page, and the
  OpenDataLab mirror's client likewise requires credentials before listing
  files. No hidden or substitute images were used.
  A similarly named Hugging Face `NJUyued/NoW` archive was checked and
  rejected because its dataset card identifies it as the unrelated Noise of
  Web image--text benchmark, not NoW face reconstruction data.
* `npm run typecheck`: passed.
* `npm run build`: passed.
* `npm test -- --run`: 129 test files passed, one skipped; 648 tests passed,
  one skipped (Vitest 5.1.2). The additional file covers the reusable
  permutation-invariant endpoint-correction implementation and corrected-ratio
  measurement guard; the hierarchical adaptation module adds four tests.
* The same results were reproduced through
  `powershell -ExecutionPolicy Bypass -File research/run_research_audit.ps1 -RunAppTests`.
  Latest rerun completed successfully after the DF-MVR audit (typecheck,
  build, research scripts and 128-file application suite all passed).
* The reusable TypeScript endpoint-correction and hierarchical-adaptation
  modules were verified independently
  (`src/research/fivePhotoEndpointCorrection.run.test.ts` and
  `src/research/hierarchicalEndpointAdaptation.run.test.ts`) and the full
  Vitest suite now passes with 129 files / 648 tests (one file and one test
  skipped).

The current AST global shape correction also has a label-free abstention
audit. A 6.513 mm threshold (95th percentile of AST outer-fold correction
displacement) retains the correction for 91/96 AST cases and rejects it for
all four 3dMDLab transfers. This preserves most AST geometry improvement and
avoids 3dMDLab surface degradation, while the AST whole-mesh score rises from
1.767 to 1.947 mm and its ratio MAPE from 4.202% to 4.689%; on 3dMDLab the
gate also discards the lower global-correction ratio point estimate. This is
an exploratory geometry-first safety gate, not a general-domain accuracy
claim. Reproduction is `research/audit_ast_correction_displacement_gate.py`.

## What must not be claimed

The branch does not establish that the method is accurate for arbitrary phone
photographs, that AST-Face calibration generalizes, or that the seven-row ICP
surface pilot is a formal scan-to-mesh benchmark. The final paper must retain
these limitations and acquire a larger metric-scan cohort before making a
general accuracy claim.

## Fold-local support-gate experiment (2026-12-22)

A fresh subject-disjoint benchmark learned each fold's correction-support threshold only from training inputs, then reverted unsupported held-out corrections to raw fusion. It accepted 95/96 AST-Face subjects. Whole-mesh error was 1.802 mm and ratio MAPE was 4.263%, compared with 1.767 mm and 4.202% for always-on correction. Alar-width MAE was 1.698 mm versus 1.735 mm. This does not establish an overall improvement; it is a conservative experiment whose threshold still needs validation on larger independent metric scans. Per-subject results are in `research-data/five-view-mesh-benchmark.json`.

The matched dense-surface diagnostic now adds an official UVFaceFusion geometry comparison on the same 96 AST-Face frames. Under uniform triangle-area sampling and the same isotropic scale-normalized trimmed ICP protocol, the nested Face Studio correction scored 0.2212 mm mean Chamfer L1 versus 0.2374 mm for UVFaceFusion; the paired subject-bootstrap 95% interval for candidate minus UVFaceFusion was [-0.0290, -0.0036] mm. Three sampling repeats gave stable direction. Treat this as an exploratory AST-Face geometry signal because ICP can distort rankings. The ratio readout remains 4.202% versus 3.211% for fold-calibrated UVFaceFusion, so the evidence does not establish a joint best model. Details and reproduction steps are in `docs/DENSE_FACE_BENCHMARK.md` and `docs/FACE_STUDIO_MESH_AND_RATIO_RESEARCH_PLAN.md`.

The current nested local ratio-to-mesh fusion retains the global correction's geometry: it scores 1.7665 mm whole-mesh error and 0.2211 mm dense-surface diagnostic Chamfer L1. Ratio MAPE is 3.295%, statistically similar to the seven-fold calibrated UVFaceFusion ratio at 3.236% (difference +0.059 pp; 95% CI [-0.066, +0.181]). Its alar-width MAE is 1.411 mm. Because its ratio guidance partly comes from UVFaceFusion, this is a hybrid result, not independent superiority over UVFaceFusion. Outer-fold scores are in `research-data/five-view-mesh-benchmark.json`.

## Surface-corrector and ratio-hybrid follow-up

The five-view surface-aware corrector and a local ratio-fused variant now have a same-input matched comparison on the reused 11-subject RealDenseFace validation cohort. The corrector scores 26.663 mm whole-surface and 12.478 mm face-region error against UVFaceFusion's 43.543 and 15.712 mm; paired candidate-minus-UVFaceFusion intervals are [-18.445,-15.016] and [-3.864,-2.600] mm. Its 9.478% alar-width/IOD MAPE is higher than UVFaceFusion's 7.823% (difference +1.656 pp, CI [-2.162,+6.450]). The hybrid sets the corrected mesh's alar ratio to the same-input UVFaceFusion prediction and scores 26.296/12.319 mm whole/face surface error, while matching the 7.823% ratio MAPE by construction. Mesh quality checks found no degenerate faces, triangle flips, or extreme area changes. This is the strongest controlled Pareto result so far, not an independent ratio win and not a final-test result; these identities have already informed development.

A separately trained two-view variant from the same model family worsened nose and face surface errors on all four 3dMDLab identities. The exact five-view area-guard5 checkpoint was also transferred to the same two-view inputs with an alternate generic runner: nose error was 11.756 %IWD, face error 22.971 %IWD, and ratio MAPE 8.223%, versus Face Studio's 8.146, 21.010, and 6.824%. The directions match the dedicated transfer report (11.745, 22.957, 8.223); small surface differences reflect runner/crop details. The five-view model's two-view input mismatch and sparse parser-mask support limit interpretation, but the result does not support an external improvement. The ratio-fused five-view hybrid remains untested on 3dMDLab. See `docs/SURFACE_AWARE_AREA_GUARD5_3DMDLAB_RERUN.md`.

The official NeRSemble v2 single-view track is now documented as the strongest newly verified external geometry candidate: 391 images from 20 people, evaluated against held-out multiview-stereo point clouds. Access requires an application; no data is staged. Use it as a separate single-view evaluation after approved access, not as a five-view substitute. Existing preparation entry points are `research/prepare_nersemble_svfr_manifest.py` and `research/prepare_nersemble_benchmark.py`.

Reproduction commands: `python research/compare_surface_aware_corrector_competitors.py` and `python research/experiment_surface_mesh_uv_ratio_hybrid.py`. Remaining gates for a paper-level general claim are exact candidate transfer, a locked independent 3D-ground-truth cohort, fixed endpoint/mask/alignment protocol, and a same-input multi-view comparison on that cohort.
## Accessible 3D-ground-truth cohort audit (24 Dec 2026)

The current best *staged* path for increasing external scan evidence is 3DWF: the worktree has three RGB camera folders with 92 IDs each, 92 Kinect depth maps per camera, and 88 same-ID high-resolution Faro E57 scans (IDs 20, 21, 62, 84 are absent). The dataset manifest labels its terms CC BY-NC-SA 4.0. This is not yet a valid 88-subject metric benchmark: paired Faro face crops/registration are not established cohort-wide. Existing checks are cautionary: only scan 1 has a manual crop, nearest Faro point to its transformed Kinect nose label is 20 mm away, whole-scan registration mapped eye width to an impossible 302.94 mm, and a top-seeded crop had only 8.89% precision against the scan-1 manually selected face points. Current 22-subject 3DWF held-out model results use sparse Kinect labels, not Faro surface ground truth. Do not upgrade those to mesh-accuracy results.

Two high-quality access-gated routes are independently verified. NeRSemble v2 defines 391 single-view images from 20 people and high-quality posed/neutral multi-view-stereo point clouds, but requires application approval and terms acceptance. Stirling explicitly offers a 3D reconstruction in-the-wild test set with Di3D scans as ground truth, but requires a signed license agreement; no new external request was sent. AST-Face and RealDenseFace are staged and useful for controlled/development results, but they do not substitute for a fresh locked external phone-photo test. The four-person 3dMDLab pilot and one-person 4DMaja case have already been used and remain diagnostic only.

Next gate: validate automatic RGB-D-to-Faro face registration across 3DWF identities with plausibility, overlap and perturbation checks before scoring any model; lock subjects first and compare identical three-RGB inputs for all methods. If this registration cannot be made reliable without hand-picked test crops, do not claim Faro accuracy. Use the 3DWF sensor data as a separately labeled diagnostic and prioritize authorized Stirling/NeRSemble access.

Primary references: [3DWF dataset record](https://edatos.consorciomadrono.es/dataset.xhtml?persistentId=doi%3A10.21950%2FUBTZOR), [3DWF paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6427725/), [NeRSemble benchmark](https://kaldir.vc.cit.tum.de/nersemble_benchmark/), [Stirling/ESRC access page](https://pics.stir.ac.uk/ESRC/).

## Clarification: 3DWF's 88-scan automatic registration artifact

A re-audit found `research-data/3dwf-faro-auto-registration-audit.json`, which applies one broad top-of-scan crop and fixed-scale registration recipe to all 88 Faro scans. All 88 registered eye distances are plausible (45.72–62.61 mm) and the median residuals are 4.20–9.24 mm. These checks establish neither correct face placement nor a clean facial crop. The fixed scale was calibrated on scan 1's manually cropped pilot; there are no independent face landmarks on the other Faro scans in the audit. On scan 1, the fixed-scale automatic alignment differs from the manual reference by a mean 227.8 mm over the mapped RGB-D landmarks. The automatic crop contains 122,024 points and only 8.89% precision against the 10,869-point manual face crop, despite high recall. Therefore the 88-row file cannot be used to claim validated 88-subject registration or reconstruction accuracy. It is useful as a starting hypothesis for a new face-local alignment method, subject to independent pose and crop checks.

Reproduction/evidence: `research/audit_3dwf_faro_inventory.py`, `research/audit_3dwf_auto_crop_registration_scan1.py`, `research/audit_3dwf_face_crop_grid.py`, `research/audit_3dwf_registration_start_selection_scan1.py`; scored artifacts `research-data/3dwf-faro-auto-registration-audit.json`, `research-data/3dwf-auto-crop-registration-scan1.json`, `research-data/3dwf-registration-start-selection-scan1.json`, and `research-data/3dwf-fixed-scale-auto-support-scan1.json`.

## 3DWF 90-subject coarse sensor-cloud baseline (24 Dec 2026)

I scored all 90 currently staged Face Studio three-view meshes with matching 3DWF 2K Kinect point clouds and five sensor landmark labels (IDs 36 and 63 do not have a staged mesh). Each mesh was similarity-aligned to eye-center averages and one mouth corner; nose tip and the opposite mouth corner were held out. The same protocol reproduced the existing five-subject pilot's symmetric surface and nose-tip numbers to floating-point precision for subjects 1–5.

Across 90 subjects, symmetric point-cloud/mesh distance averaged 9.824% of eye distance (median 9.482, p90 12.188). Held-out nose-tip error averaged 11.688% (median 10.610, p90 18.806); opposite-mouth-corner error averaged 12.772% (median 11.471, p90 20.842). This is a coarse same-capture sensor-cloud baseline, not Faro scan accuracy. The point cloud has roughly 2,000 Kinect-derived points per subject, scale and alignment are fitted per subject from sparse sensor marks, and these numbers are not comparable to Faro/NoW/NeRSemble metrics. The alar-width/IOD value is only a mesh-derived prediction, not an accuracy score.

A matched UVFaceFusion run on the same capture set was attempted. The batch failed with an LLVM out-of-memory error; single-subject retries exited with native status 3221225477 and wrote no meshes. Therefore no 90-subject competitor comparison or improvement claim is available yet. The existing five-subject UVFaceFusion comparison remains a separate pilot. Reproduce the Face Studio baseline with `python research/score_3dwf_full_coarse_surface.py`; output is `research-data/3dwf-full-coarse-surface-score.json`.

### Competitor inference feasibility

Same-input UVFaceFusion inference was attempted over the 92-subject/three-view 3DWF set using the staged `uvff-venv`. The full batch failed with LLVM out-of-memory; per-subject retries wrote no meshes. A one-subject probe with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` also failed, requesting 258 MiB with 304 MiB free. VGGTFace inference on the same input set failed with CUDA out-of-memory on one-subject batches. These are incomplete comparisons: no competitor scores are reported. The existing five-subject comparisons are not pooled with the 90-subject baseline.

## 3DWF nested sensor-supervised shape correction (24 Dec 2026)

Using the 90-subject same-capture 2K Kinect diagnostic, I trained a five-fold nested median template-coordinate residual correction. Outer-fold test subjects were excluded from correction fitting and inner alpha selection. The untethered correction reduced symmetric mesh/cloud mean distance from 9.822% to 9.492% eye distance (−0.330; 80/90 subjects; subject-bootstrap 95% CI [−0.386, −0.273]), but increased held-out nose-tip error from 11.688% to 11.991% (+0.303; 36 improved, 54 worse; CI [+0.009, +0.595]). It produced 21 triangle orientation flips across 90 meshes.

I then added a label-free, per-mesh correction line search requiring zero flips and degenerates and triangle area ratios within [0.2, 5]. The mean retained correction alpha was 0.939 (median 1.0); 35 of 90 meshes were reduced below full correction. The topology-gated candidate retained a significant coarse-surface gain: symmetric error 9.822→9.500% IOD (−0.322, 79/90 improved, 95% CI [−0.376, −0.266]); cloud-to-mesh error 9.082→8.629% (−0.453, 83/90); mesh-to-cloud 10.562→10.371% (−0.191, 72/90). Nose-tip error was 11.688→11.941% (+0.253, CI [−0.028,+0.527], so uncertain), and opposite-mouth-corner error improved 12.772→12.507% (−0.265, 64/90). All 90 exported meshes have zero degenerate triangles and zero orientation flips relative to baseline. The mean alar-width/inner-eye-width prediction changed 1.151→1.133, but there is no ground-truth ratio to score.

This is a geometry-only improvement on a coarse same-capture Kinect point-cloud diagnostic, not Faro-scan accuracy, not a matched SOTA comparison, and not evidence of improved nose measurements. The 3DWF-specific scan-supervised correction has no fresh external test. The complete report and reproducible outputs are in `outputs/facestudio-3dwf-nested-correction-result.md`; corrected PLY meshes and per-mesh ratio predictions are packaged in `outputs/face-studio-3dwf-sensor-correction-meshes.zip`.

## UVFaceFusion low-memory probes (26 Dec 2026)

To investigate whether the existing RTX 5050 8 GB GPU could complete the matched three-view UVFaceFusion pilot, the benchmark harness gained a controlled VGGT input-size override. The official default remains 518 px; 392 and 280 px are exploratory ablations. A 518 px run with BF16 autocast only around the final fusion CNN still failed before reaching that CNN, in VGGT attention layer normalization (6.03 GiB allocated, 756 MiB free, 18 MiB requested). A 392 px run failed in the same location (5.87 GiB allocated, 882 MiB free, 20 MiB requested). A 280 px run produced no meshes either; subjects 1–4 failed in the same attention block and the last attempt also reported the CUDA device unavailable. GPU status was clear after the process ended. There are no competitor accuracy scores from these attempts. They show resolution reduction alone did not solve the three-view memory bottleneck on this machine; they say nothing about model quality. The detailed result and next two-view matched experiment are recorded in `outputs/facestudio-uvfacefusion-low-memory-ablation.md`.

## Nasal surface blend: independent scan pilot (26 Dec 2026)

The existing AST-Face-fold-selected UV surface blend was checked on the independent iBUG 3dMDLab pilot (4 people, 8 scans; scan data not used in AST parameter selection). Nose surface distance improved from 8.146 to 7.661% IWD (paired mean change -0.485, subject-bootstrap 95% CI [-0.916, -0.162]); whole-face distance improved 21.010 to 19.722% IWD. Nose-width ratio MAPE changed 6.824 to 7.271% (worsened by 0.447 pp, CI [-2.310,+3.203], inconclusive). Thus the current candidate has evidence for better surface fit in this small pilot but not for better nose measurement accuracy. On 96 AST-Face development subjects it improved whole-vertex error and ratio MAPE while slightly worsening the nasal landmark-region error and alar-width absolute error, showing the objectives can conflict. Keep it as a surface-only research candidate; do not claim overall superiority or UVFaceFusion superiority. Detailed result: `outputs/facestudio-nose-surface-and-ratio-pilot.md`; source artifact `research-data/uv-surface-projection-benchmark.json`, protocol `research/benchmark_uv_surface_projection.py`.

## Two-view nasal candidate outcomes on iBUG 3dMDLab

A separately trained RealDenseFace-only nasal candidate was evaluated on four independent 3dMDLab people using matched two-photo inputs. Nose-width/IWD ratio MAPE was 9.18% versus mapped UVFaceFusion 9.41% (difference -0.23 pp, 95% CI [-4.01,+3.54], 2/4 people improved) and raw Face Studio 6.82% (candidate was +2.35 pp, CI [-1.63,+8.26]). Nose surface error was 7.94% versus mapped UVFaceFusion 7.66% (candidate +0.279% IWD, CI [-0.078,+0.656], 1/4 improved). Per-dimension errors (%IWD) were length 34.32 versus 56.22/46.13, height 22.50 versus 28.02/12.03, and tip protrusion 28.48 versus 30.82/22.00 (candidate / mapped UVFaceFusion / raw Face Studio). The candidate helps length against these baselines but not height or tip protrusion versus raw Face Studio. Four people are insufficient to claim superiority. See `outputs/facestudio-two-view-nasal-candidate-results.md` and source JSON `research-data/two-view-uvfacefusion-joint-nasal-measurement-3dmdlab-results.json`.

## Localized nose depth displacement ablation

A shared smooth depth displacement was swept on the 11 held-out RealDenseFace validation meshes using the scan-derived 468-point targets. The selected grid setting was -0.01 IWD amplitude with 0.24 IWD Gaussian support; nasal bridge/tip/base anchor error changed 2.41050 to 2.40875 mm (-0.00175 mm), while whole-face mean error changed 8.91615 to 8.91649 mm (+0.00034 mm). This is effectively a null result and was selected/scored on the same validation cohort, so it is exploratory only. Reject as an improvement. It suggests a uniform depth shift is insufficient; pursue a learned signed bridge/tip residual or asymmetric deformation using nested subject-disjoint folds. Full grid: `research-data/realdenseface-depth-axis-sweep.json`; report: `outputs/facestudio-depth-axis-sweep.md`.

## Asymmetric bridge-tip depth sweep

A follow-up validation-set sweep independently displaced bridge and tip landmarks using 11 held-out RealDenseFace identities. Best grid point left the bridge fixed and displaced the tip -0.02 IWD with 0.24 IWD support. Nasal bridge/tip/base anchor error improved only 0.0270 mm (2.4105 to 2.3835 mm), while whole-face error worsened 0.0030 mm (8.9162 to 8.9192 mm). Parameters were selected and evaluated on the same 11 identities, so this is optimistically biased and too small to establish meaningful improvement. It is a hypothesis for nested subject-disjoint follow-up, not a retained correction. Full grid: `research-data/realdenseface-asymmetric-nasal-depth-sweep.json`; report: `outputs/facestudio-asymmetric-depth-sweep.md`.

## Five-fold held-out RealDenseFace nasal residual correction

A five-fold subject-held-out experiment on 232 RealDenseFace training identities learned fold-train mean 3D residuals at bridge 168, tip 4 and base 2, transferred with fixed Gaussian support sigma 0.08 IWD. Mean three-anchor nasal error fell 6.206 to 2.893 mm (-3.313 mm); whole-face error fell 8.152 to 8.116 mm (-0.036 mm); absolute z-axis tip-to-bridge depth error fell 12.72 to 2.17 mm. This is a promising training-fold result, but the z-axis depth proxy is not the eye-plane protrusion scan metric, and this cohort result does not establish external generalization. Next: transfer the frozen operation to the separate validation identities and then score on 3dMDLab without tuning. Artifact: `research-data/realdenseface-nasal-residual-5fold.json`; report: `outputs/facestudio-nasal-residual-5fold.md`.

## Frozen nasal residual on separate RealDenseFace validation

The five-fold population residual was frozen and transferred using all 232 training subjects to 11 separate RealDenseFace validation identities (fixed sigma 0.08 IWD). Three-anchor error fell 6.590 to 3.365 mm; whole-face error 8.186 to 8.151 mm; mean absolute eye-plane tip-protrusion error 2.630 to 0.635 mm. Mean predicted bridge-tip length changed 4.683 to 4.341 cm; target length is retained per identity and must be compared before any length claim. This is same-source validation, not independent external evidence. Next gate is a frozen 3dMDLab score with separate surface, bridge-tip length, nasal height and tip-protrusion outcomes; no scan-based tuning. Artifact `research-data/realdenseface-nasal-residual-validation.json`; report `outputs/facestudio-nasal-residual-validation.md`.

## Frozen nasal residual on independent iBUG 3dMDLab scans

The exact RealDenseFace-trained mean bridge/tip/base residual (Gaussian support 0.08 IWD) was transferred without tuning to four iBUG 3dMDLab people. Subject-mean error (%IWD) changed: bridge-tip length 46.13→35.35 (-10.78); bridge-base height 12.03→18.82 (+6.79); eye-plane tip protrusion 22.00→28.49 (+6.48); nose surface 8.154→8.148 (-0.006). Thus length improves for all four people, but height and protrusion worsen for all four; surface is effectively unchanged. Reject as a general nasal fix. It exposes an objective tradeoff and motivates constrained dimension-specific correction with outer-fold evaluation. Dataset is only four people; exact per-scan output `research-data/realdenseface-nasal-residual-3dmdlab.json`, report `outputs/facestudio-nasal-residual-3dmdlab.md`.

## Tip-only nasal residual ablation

Five-fold RealDenseFace component ablation found tip-only residual reduces fold-held-out tip-projection error 2.893→0.826 mm and bridge-tip length error 3.192→0.847 mm. Frozen transfer to independent 3dMDLab improved length error 46.13→37.30% IWD and left nasal height unchanged (12.03%), but worsened scan eye-plane tip protrusion 22.00→28.49% IWD for all four people. Nose surface changed only 8.154→8.134% IWD. This is rejected as a general fix and indicates global XYZ residual does not transfer in the correct anatomical outward direction. Future correction should use tip displacement relative to the eye-plane normal. Artifacts: `research-data/realdenseface-nasal-component-ablation.json`, `research-data/realdenseface-tip-only-residual-3dmdlab.json`; report `outputs/facestudio-tip-only-residual-3dmdlab.md`.

## Eye-plane scalar tip residual transfer

A fixed training-mean scalar correction along each mesh's eye-plane normal reduced five-fold RealDenseFace tip-projection MAE 2.893→1.318 mm. Frozen transfer to four iBUG 3dMDLab people worsened tip-protrusion error 22.00→28.94% IWD and bridge-tip length error 46.13→50.89%; nasal height was unchanged and nose surface 8.154→8.151%. Reject simple population-mean scalar correction due to negative external transfer. Do not tune on the same scans; new capture-conditioned strategy requires a fresh locked scan cohort. Artifact `research-data/realdenseface-eyeplane-tip-residual-3dmdlab.json`; report `outputs/facestudio-eyeplane-tip-residual.md`.

## Additional external 3D scan cohort access audit

Current official-page checks identify Pixel-Face as the strongest newly found controlled multi-view scan benchmark: its repository describes synchronized three-view RGB and scan/registration results, with 655 training and 200 validation identities. Access is noncommercial research only; the roughly 50 GB package requires a signed agreement and credentials emailed by the maintainers. The repository lists 8,483 samples while the paper abstract describes a larger release, so the exact released count should be confirmed with the authors. UEA 3D Face is another identity-matched photo/scan option, but it requires noncommercial academic use at an accredited institution and a PI-endorsed agreement. Stirling/ESRC and FaceScape remain license-gated. No new immediately downloadable high-resolution real-image/scan cohort was verified; existing public 3DWF remains a coarse Kinect-cloud diagnostic. No access request was sent. Sources: `docs/OPEN_FACE_SCAN_DATA_OPTIONS.md`, [Pixel-Face repository](https://github.com/zyg11/Pixel-Face), and [UEA 3D Face Database](https://uea3dfaces.wordpress.com/).

A second check identified UoY 3D Face (request-distributed, 5.4 GB, non-commercial research) and Juyong 3DFace (image/geometry pairs derived from 300-W using a reconstruction method, not independent scanner truth) as possible research resources but not newly verified open high-quality scan test sets. FaceScape's bilinear model access differs from the license-gated participant scan/image data, so it is not counted as an accessible external scan cohort. Sources are recorded in the user-facing access audit.

## MultiFace ratio-only holdout check

The existing six-case MultiFace external cohort was rechecked for alar-width / inner-eye-width ratio APE: candidate 5.11% mean (4.37% median), mapped UVFaceFusion 8.50% (8.18%), raw Face Studio 9.90% (9.33%). Candidate was better than both on 5/6 cases; raw Face Studio beat it on one. This is ratio-only corroboration: no dense scan surface, length or protrusion evidence is available for these six cases, so it cannot offset the 3dMDLab protrusion regression. Report: `outputs/facestudio-multiface-nose-ratio-check.md`.

Paired case bootstrap intervals (six cases): candidate minus UVFaceFusion APE -3.39 pp (95% CI [-4.63,-2.41], 6/6 better); candidate minus raw Face Studio -4.79 pp (95% CI [-8.88,-0.37], 5/6 better). This is ratio-only and conditional on the small MultiFace case set; no inference about surface or protrusion.

## Consolidated research scorecard

A user-facing scorecard now consolidates cohort-specific evidence and keeps ratio, nasal dimensions, surface geometry and competitor feasibility separate. It records no overall SOTA win: ratio gains are cohort-specific, surface and ratio outcomes conflict on iBUG 3dMDLab, and RealDenseFace residuals improve length but regress protrusion/height externally. The file lists the next experiment gates and exact artifact sources: `docs/RESEARCH_SCORECARD.md`.

## Nasal point-map supervision ablation

A two-view projected corrector initialized from area-guard5 added dense registered scan point-map/normal supervision plus a smooth IOD-scaled nasal ROI penalty. On the reused 11-subject RealDenseFace validation cohort, nose-length MAE fell 4.049→1.014 mm and tip-projection MAE 13.240→7.650 mm, while nasal-height MAE increased 3.323→3.716 mm and alar-width MAE 2.336→3.776 mm. Face-region scan error fell 16.919→10.619 mm. Against UVFaceFusion, the candidate's 9.435% ratio MAPE remained worse than 7.823%. Frozen transfer to the four-person 3dMDLab pilot worsened nose surface error by +2.072 pp IWD and face surface error by +5.185 pp IWD, all four subjects. The run changes several factors simultaneously, and nasal ROI loss was not part of checkpoint selection; treat the in-domain gains as a promising but confounded development observation, not a demonstrated general improvement. Full protocol and artifact paths: `docs/NASAL_POINTMAP_ABLATION.md`.

A follow-up matched the nasal-loss run against dense-pointmap-only control from the same initialization, seed and training settings. On the 11 RealDenseFace identities, nasal-minus-control nose-length MAE was +0.073 mm (95% CI [-0.042,+0.185]); tip-projection MAE was -0.180 mm (CI [-0.415,+0.038]); neither excludes zero. The corresponding four-person 3dMDLab pilot was mixed: nose length improved -1.722 pp IWD, but height worsened +0.388 pp and tip protrusion +0.557 pp; face-surface error worsened +1.057 pp. Do not keep the nasal ROI as a confirmed nose-fidelity improvement. Paired artifacts are recorded in `docs/NASAL_POINTMAP_ABLATION.md`.

### PRDL-style nose contour supervision

An image-plane nose-part descriptor loss was implemented from FaRL RGB pseudo-masks and visible Face Studio nose triangles. At weights 1.0, 0.1, and 0.01, no overall improvement over dense-only was demonstrated. The 0.01 arm regressed whole-surface error by 0.874 mm, face-region error by 0.083 mm, nose length by 0.126 mm, and tip projection by 0.170 mm; alar width and nasal height improved by 0.411 mm and 0.182 mm, respectively. Its ratio-MAPE change was inconclusive. Frozen 3dMDLab transfer at weight 0.1 also worsened nose length, tip error, and ratio APE. The contour-loss direction is rejected as an overall model improvement; exact paired intervals and artifacts are in `docs/PRDL_NOSE_CONTOUR_ABLATION.md`.

## Geometry-conditioned tip depth transfer

A six-feature ridge predictor (nose length, height, alar width, tip projection, eye width, mouth width) was selected by five-fold subject-held-out RealDenseFace CV (ridge 10) and frozen for iBUG 3dMDLab. It worsened nose-length error 46.13→48.05% IWD and tip-protrusion error 22.00→25.56%, left height unchanged, and changed nose surface only 8.148→8.141%. Reject as an external improvement; same four scans remain diagnostic, not a tuning set. Artifact `research-data/realdenseface-conditioned-tip-depth-3dmdlab.json`; report `outputs/facestudio-conditioned-tip-depth.md`.

## Normal-guided nasal refinement readiness

Pixel3DMM documents per-image normal prediction, with normals in FLAME coordinates, and notes UV prediction limitations near the eyes. The official 1,469,022,184-byte normal checkpoint matches upstream SHA-256 `e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da`. We cached it on the exact two-view corrector's 1,160 training and 55 validation crops with an all-ones input mask and no scan labels supplied to inference. Under a primary four-eye-anchor scan alignment, its 11-subject development-validation normal angular error is 39.27° (95% subject-bootstrap CI 34.59°–44.59°; 55 valid views). A matched-resolution local DINOv2 normal decoder trained on the RealDenseFace training scans scored 11.75° (CI 10.28°–13.82°); Pixel3DMM was worse on all 11 subjects, paired difference +27.52° (CI +22.72° to +33.04°). This is an in-domain development reference, not a fair external-model ranking: the local decoder receives direct scan-normal supervision, while Pixel3DMM is FLAME-space and receives only a fitted channel map. A PnP-based frame conversion gave 35.29° on 54 views, but its estimated rotations differed from scan-anchor/camera rotations by 18.76° on average, so the score remains sensitive to pose mapping. Omitting pose gave 44.87° and is invalid. This is a normal-map diagnostic only, not a mesh result; the learned channel map uses training scan labels, and the validation identities have already been reused during development. Do not add this cue to mesh fitting until the pose/frame mapping is validated on known-pose renders and normal accuracy is compared at matched resolution with local predictors. Full Pixel3DMM tracking remains unavailable because licensed FLAME2023 and bundled preprocessing weights are absent. Details and cache/evaluation commands are in `docs/PIXEL3DMM_NORMALS_PILOT.md`.

Follow-up asset inspection confirms there is no local FLAME model usable by Pixel3DMM tracking: `research-data/MICA/data/FLAME2020` contains masks, landmark embedding and a helper template but not `generic_model.pkl`; Pixel3DMM's FLAME2023 file is absent too. Its bundled PIPNet cropper also lacks `FaceBoxesV2.pth` and its landmark model weights. The normal predictor remains runnable, but full tracking and exact official preprocessing are not. The current live NeRSemble benchmark and REALY scan benchmark are also access-gated (application/terms or signed Headspace agreement) and no payload is staged; neither qualifies as an already-accessible primary cohort under the user's data constraint. Current eligible scan-backed evidence remains the staged AST-Face and RealDenseFace development data and the four-person 3dMDLab external pilot, with the limitations already recorded. Details: `docs/PIXEL3DMM_REPRODUCTION_STATUS.md` and `docs/NERSEMBLE_AND_NOSE_EVALUATION_RESEARCH.md`.

### Generic-DINO normal-guided mesh optimization: metric conflict

A completed scan-backed optimization used the local generic-DINO normal predictor, RGB-derived masks, displacement/smoothness terms and a final triangle-orientation projection. It changed whole-scan error by +0.010 mm (95% subject bootstrap CI [-0.248,+0.263], 5/11 subjects improved), which is indistinguishable from the Face Studio input. Face-region surface error improved by 1.966 mm (CI [-2.214,-1.720], all 11 improved). However, the mesh-derived nose-width/inner-eye ratio MAPE worsened from 15.087% to 22.151%; UVFaceFusion was 7.823% and VGGTFace 12.932% on the same development cohort. Alar-width, nose-length, nasal-height and tip-projection MAEs also worsened (5.078, 6.913, 6.303 and 7.705 mm versus input 2.336, 4.049, 3.323 and 13.240 mm). Thus better dense face-region alignment from the normal loss does not guarantee accurate nasal measurements; this run is rejected as a joint improvement and is not a production change. It is exploratory because this 11-person validation set has been reused. Artifact: `research-data/skullptor-normal-estimator/normal-guided-mesh-validation-generic-dinov2-area-guard.json`; configuration: `research/experiment_realdenseface_normal_guided_mesh_refinement.py` with generic-DINO normals, silhouette 0.15, displacement 0.03, smoothness 0.025, view-weight alpha 2 and final orientation projection.

I then applied a smooth scan-independent update gate around the alar, inner-canthal, nasion, subnasale and tip landmarks (0.75 IOD radius). On the same RealDenseFace development subjects it preserved the input ratio and all four nasal measurements exactly, while retaining a 1.905 mm face-region gain (95% CI [-2.137,-1.676], 11/11 improved); whole-scan change was +0.063 mm (CI [-0.181,+0.304], tied). A frozen transfer to the existing four-person 3dMDLab pilot kept the input ratio (6.824% MAPE) but worsened nose surface error by +1.550 %IWD (CI [+0.656,+2.240], all four worse); face-region change was +1.047 %IWD (CI [-0.953,+3.915], three of four worse). All 9,878 RealDenseFace triangles and all 3,592 transfer triangles passed degeneracy, orientation and [0.1,10] area-ratio checks. This gate is a useful in-domain measurement-preservation control, not an external surface improvement. Full details and command lines are in `docs/SKULLPTOR_REALDENSEFACE_RESEARCH.md`.

The next candidate should train/select a low-dimensional nasal residual jointly against scan-derived nose surface distance, alar width, nose length, nasal height, tip projection, and the mesh-derived ratio, with a topology/whole-face guard. The normal-refinement output should be an input feature or proposal, not an unconstrained target. Select all weights on subject-held-out training folds, then reserve a new scan cohort for confirmation; do not tune the already reused RealDenseFace validation or 3dMDLab pilot. Report each dimension and region separately so ratio gains cannot hide worse nose shape.

### Strongest matched in-domain competitor result: nose-weighted dense-cue correction

The existing 16× nose-weighted `coordinates_plus_dense_shape` corrector was selected from 432 settings by five-fold subject-held-out CV using only the 232 RealDenseFace training identities. Its 11 held-out validation meshes averaged 2.014 mm whole-vertex error, 0.763 mm on the 12-point nose group, and 4.035% alar-width/IOD ratio MAPE. Against mapped UVFaceFusion on the same scan anchors and topology, paired candidate-minus-UVFaceFusion differences were -4.433 mm for whole-vertex error (95% CI [-4.917,-3.946]), -2.985 mm for nose-group error (CI [-3.441,-2.525]), and -4.029 percentage points for ratio MAPE (CI [-6.687,-1.330]); all 11 meshes and 9/11 ratios favored the candidate. This is the clearest current evidence that a Face Studio-topology research mesh can beat UVFaceFusion on a matched, scan-backed cohort. It is not an untouched project-wide test because the same 11 validation identities have been reused in other experiments.

The frozen corrector was transferred to four iBUG 3dMDLab people without scan fitting. It scored 7.46% width/IOD ratio MAPE versus 6.82% for raw Face Studio and 9.20% for UVFaceFusion; nasal surface error was 10.21 %IWD versus 8.15 and 7.48, and central-face error was 26.10 %IWD versus 21.01 and 18.02. Nose-length and tip-protrusion errors improved against both, but nasal-height error (27.05 %IWD) was worse than Face Studio (12.03). The small external cohort therefore contradicts a general mesh-and-nose win. Full transfer measurements and per-scan scores are in `docs/RESEARCH_NOSE_MESH_CORRECTION_RESULTS.md` and `research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json`.

A separate frozen candidate retained the dense UVFaceFusion mesh, lifted a scan-trained local nasal residual onto it, and applied the learned alar-ratio warp. On the same four 3dMDLab people, width/IOD MAPE was 5.11% versus 9.20% for full UVFaceFusion and 6.82% for Face Studio. The subject-bootstrap candidate-minus-UV ratio CI was [-7.56,-0.75] percentage points, but the Student-t interval crossed zero and the exact sign-flip p-value was 0.25. Nose surface error was 7.74 %IWD (UVFaceFusion 7.48); central-face error was 18.12 (UVFaceFusion 18.02). Thus it is a promising Pareto point with a lower ratio error and near-tied surface point estimates, but four subjects do not confirm superiority and the surface point estimates still favor UVFaceFusion. Details and protocol are in `docs/RESEARCH_NOSE_MESH_CORRECTION_RESULTS.md`.

### Two-view nose-weighted transfer: negative external result

Scored the frozen two-view RealDenseFace nose-weighted correction on four iBUG 3dMDLab people (eight scans), matching UVFaceFusion's two-image input condition and using seven non-nasal anchors for alignment. Width/IOD ratio MAPE was 7.81% versus 6.82% for Face Studio and 9.20% for UVFaceFusion. Nose and central-face symmetric surface errors were 10.61 and 27.28 %IWD, worse than both baselines; every subject regressed on both surface scores against Face Studio. Nose-length and tip-protrusion errors were 44.17 and 20.90 %IWD, lower than UVFaceFusion, while nasal-height error was substantially worse than both baselines. Reject as a joint improvement and do not tune on this four-person pilot. The per-scan score and paired intervals are in `research-data/realdenseface-two-view-nose-weight-3dmdlab-score.json`; the reproducible scorer is `research/score_realdenseface_two_view_nose_weight_3dmdlab.py`.

The finding is that matching the input-view count did not fix transfer. Candidate selection on RealDenseFace did not predict 3dMDLab nasal/full-face geometry. Follow-up should diagnose capture/expression mismatch and coordinate/scale protocol before trying a new training objective. No production model was changed.

Scoring correction: the first draft of this transfer scorer divided nose and surface distances by the outer span between landmarks 42 and 45. This did not match the shared scorer's inner-canthal normalization. The scorer now uses the documented inner-canthus pair (39, 42), and the JSON and scorecard above contain only the corrected values. Do not use the superseded 11.46/29.44 %IWD or 48.18/36.68/23.10 nose-error values from earlier commentary or artifact revisions.

## 3DWF nested surface and landmark objective (26 Dec 2026)

I extended the five-fold subject-held-out 3DWF sensor correction experiment so its inner validation fold selects the residual scale using both symmetric mesh-to-2K-cloud distance and the held-out nose-tip/opposite-mouth-corner landmark errors. The outer test identities remain excluded from both residual fitting and scale selection. The weight-2 objective selected residual scales [1.0, 1.0, 0.5, 0.0, 0.0] across the five outer folds. A label-free per-mesh topology line search then retained a mean scale of 0.454 (median 0.5); all evaluated meshes passed the zero-flip, zero-degenerate and [0.2, 5] triangle-area-ratio gate.

On 90 outer-fold test identities, topology-gated symmetric surface distance decreased from 9.822 to 9.657 %IOD (paired subject-bootstrap 95% CI −0.213 to −0.118; 45 improved, 6 worse, with the rest unchanged). Held-out nose-tip error changed from 11.688 to 11.765 %IOD (+0.077; CI −0.104 to +0.260), which is inconclusive and does not establish a nose-tip improvement. Opposite-mouth-corner error decreased from 12.772 to 12.602 %IOD (CI −0.228 to −0.113). By comparison, surface-only selection decreased symmetric distance by more (−0.322 %IOD after topology gating) but had a significant nose-tip regression (+0.253, CI −0.028 to +0.528 after topology gating; see the prior 3DWF nested-correction section). This objective therefore trades some coarse surface gain for a less adverse nose-tip result; it does not prove improved metric nose reconstruction.

This remains a same-capture, low-resolution Kinect-cloud diagnostic with per-subject similarity alignment from sparse landmarks. The released high-resolution Faro scans are not used in this experiment, and the 3DWF dataset supplies no ground-truth alar-width ratio. It is not an external cross-dataset or frontier benchmark result. Reproduce with `python research/evaluate_3dwf_multiobjective_sensor_shape_correction.py`; report: `research-data/3dwf-multiobjective-sensor-shape-correction.json`.

## 3DWF nested sensor-surface and nose-tip tradeoff (26 Dec 2026)

A nested five-fold, subject-held-out experiment selected the residual amplitude using a relative objective combining bidirectional surface error and the held-out nose-tip landmark error. The reference is the paired low-resolution Kinect 2K cloud and its sensor-derived landmarks, not the cohort's high-resolution Faro scan. The prior surface-only selection chose full residual strength for all 90 people: symmetric surface error improved from 9.822 to 9.492 %IOD (paired subject bootstrap 95% CI for change [-0.384, -0.274]), while nose-tip error worsened from 11.688 to 11.991 %IOD (CI [+0.006, +0.590]). With nose-tip weight 2 in the inner-fold objective, outer-fold exact surface error improved from 9.822 to 9.618 %IOD (CI [-0.257, -0.151]); scan-to-mesh and mesh-to-scan errors both improved. Nose-tip error was 11.752 %IOD (change +0.064, CI [-0.126, +0.261]), which is statistically unresolved rather than a demonstrated nose-tip gain. This selection reduces the surface-only setting's point-estimate nose-tip regression by about 79% while retaining a smaller surface improvement.

This is a useful multiobjective selection result, not a full success: the correction still does not beat the baseline on nose-tip error, and the sensor reference is too coarse for a high-quality facial-scan claim. The 3DWF archive has no scan-defined alar-width ratio, so the reported mesh ratio is descriptive only and has no ratio-accuracy interpretation. The exact outer-fold surface scores use the existing triangle-distance metric; only inner-fold selection uses the deterministic 16,000-point sampled-surface proxy. The outer test folds remain subject-disjoint. Results and per-subject rows are in `research-data/3dwf-nested-surface-nose-tradeoff.json`; reproduce with `python research/evaluate_3dwf_nested_surface_nose_tradeoff.py`.

## 3DWF shape-conditioned residual model (26 Dec 2026)

To test whether one shared median residual field was too rigid, I added a fold-local linear kernel ridge predictor from each identity's aligned, IOD-normalized Face Studio mesh to supported per-vertex deviations from the fold-local median cloud residual. The ridge and correction strength were selected inside the inner subject fold using the same surface-plus-landmark objective as the prior experiment; every outer test identity remained excluded. Each proposed mesh also passed through the same label-free topology line search.

At the weight-2 objective, the shape-conditioned model reduced symmetric 2K-cloud distance from 9.822 to 9.572 %IOD (paired subject-bootstrap 95% CI −0.303 to −0.197; 77 improved, 13 worse). Nose-tip error changed from 11.688 to 11.883 %IOD (+0.195; CI −0.015 to +0.392), so there is no statistically clear tip change. Opposite-mouth-corner error fell from 12.772 to 12.628 %IOD (CI −0.230 to −0.057). The topology-safe residual scale averaged 0.933 (median 1.0).

Direct paired comparison to the median-field weight-2 candidate shows the shape-conditioned model improves symmetric cloud distance by 0.085 %IOD (CI −0.116 to −0.055; 61/90 identities better) and scan-to-mesh distance by 0.120 %IOD (CI −0.156 to −0.083). Its nose-tip error is 0.118 %IOD higher than the median-field candidate, but the paired interval crosses zero (CI −0.006 to +0.242). Thus this is a measured coarse-geometry improvement over the simpler residual field, with no demonstrated nasal-tip benefit. Both methods use the same 3DWF capture domain and low-resolution Kinect clouds. Per-test-mesh alignment uses two eye centers and one mouth-corner 3D sensor landmark, so this is not photo-only inference. Neither result establishes Faro-scan or phone-photo accuracy. Reproduce with `research/evaluate_3dwf_shape_conditioned_sensor_correction.py`; compare candidates with `research/compare_3dwf_shape_conditioned_to_median.py`. Numeric reports: `research-data/3dwf-shape-conditioned-sensor-correction.json` and `research-data/3dwf-shape-conditioned-vs-median-paired.json`.

## Local nose-tip residual on 3DWF (26 Dec 2026)

Following the nested tradeoff experiment, I tested a second, anatomically targeted correction. In each inner-training fold, a robust median canonical-frame displacement was estimated from training subjects' sensor-measured nose-tip landmark minus the aligned mesh tip. The displacement was applied as a Gaussian local field around mesh vertex 1. Support radius (0.08/0.16/0.32 IOD) and amplitude (0.25/0.5/1.0) were selected by an equal-weight relative surface-plus-tip objective on the inner validation fold. The fixed surface-only residual remained the base. The outer five subject folds were evaluated with exact triangle-distance scoring.

On 90 outer-fold subjects, the local tip correction reduced nose-tip error versus the surface-only correction from 11.991 to 11.660 %IOD (paired change -0.330, 95% subject-bootstrap CI [-0.600, -0.067], 58/90 improved). Symmetric surface error was effectively unchanged: 9.492 to 9.493 %IOD (change +0.001, CI [-0.0015, +0.0035]). Both results retain the earlier surface improvement over raw Face Studio (raw surface 9.822, candidate 9.493 %IOD; paired change -0.329, CI [-0.384, -0.273]). Against raw Face Studio, nose-tip error was 11.660 versus 11.688 %IOD (change -0.028, CI [-0.419, +0.358]), so this is not a significant improvement over baseline; it removes the prior correction's measured regression instead. No triangle degeneracies, orientation flips, or extreme area-ratio changes occurred in any of the 90 exported meshes.

This is promising as a localized correction within the 3DWF Kinect sensor-reference setting. It is not a high-quality Faro scan result, does not establish cross-dataset transfer, and cannot validate alar-width/IOD ratio accuracy because 3DWF lacks scan-defined alar labels. The selected support and amplitude vary by outer fold, so the correction still needs more stable independent confirmation. All 90 PLYs and per-subject values are in `research-data/3dwf-nested-local-nose-tip-correction.json` and `research-data/3dwf-nested-local-nose-tip-meshes/`; reproduce with `python research/evaluate_3dwf_nested_local_nose_tip_correction.py`.

## Shape-conditioned surface plus local tip correction (26 Dec 2026)

To continue the same nested subject-held-out study, I combined the shape-conditioned surface residual with a fold-trained Gaussian nose-tip residual. Ridge strength, surface amplitude, tip support, and tip amplitude were selected only inside each outer fold's inner validation split. The five outer folds cover 90 identities. Outer scores use exact triangle-distance surface metrics and the existing sensor-derived 3D landmark errors. The aligned source mesh plus correction was evaluated against the 2K Kinect cloud; this reference is not the cohort's high-resolution Faro scan.

The tip-weight sensitivity grid (0.5, 1, 2, 4) produced symmetric surface means 9.592, 9.595, 9.593, and 9.628 %IOD, respectively, versus 9.822 raw. The paired 95% intervals were [-0.285, -0.176], [-0.282, -0.173], [-0.283, -0.177], and [-0.239, -0.150]. All four settings improved surface error over raw Face Studio on this cohort. Their nose-tip means were 11.557, 11.602, 11.598, and 11.584 versus 11.688 raw, but all paired intervals crossed zero; only the weight-4 setting had a bare majority of subjects improve (49/90). Weight 0.5 had the best mean surface score, while the modest tip changes remain unresolved. For weight 1, opposite-mouth-corner error decreased 0.136 %IOD (CI [-0.217, -0.053]); mesh-to-scan decreased 0.141 (CI [-0.193, -0.090]) and scan-to-mesh decreased 0.312 (CI [-0.373, -0.253]). The result improves measured sensor-reference surface distance over raw Face Studio, but does not demonstrate a nose-tip gain over baseline. It is not a paired competitor-model result, does not validate a scan-derived nose ratio, and does not establish high-quality scan or photo-only accuracy. No production model change was made.

Full per-subject and fold selections: `research-data/3dwf-shape-conditioned-with-tip-correction.json`. Reproduce with `python research/evaluate_3dwf_shape_conditioned_with_tip_correction.py`.

## Full-cohort competitor inference attempt (26 Dec 2026)

The staged three-view 3DWF RGB captures and preprocessed UVFaceFusion/VGGTFace inputs were inspected for a larger matched comparison. The existing full-cohort UVFaceFusion inference had zero output PLYs; its logs show LLVM memory allocation failure and failed one-subject retries. A fresh one-subject attempt with the dedicated `research-data/uvff-venv` and the inference autocast option also failed in CUDA allocation during UV point-map canonicalization. The ordinary system Python attempt separately lacked `nvdiffrast`. VGGTFace full-cohort logs report CUDA out-of-memory with only 1.41 GiB free during inference and no output meshes. Therefore no full-cohort comparison is available and no scores were inferred from these incomplete runs. Existing successful five-person UVFaceFusion/VGGTFace results remain the only matched 3DWF competitor pilot. This is a local GPU-memory/runtime limitation; it is not evidence that either competitor is inaccurate. Resume full inference on a machine/runtime with sufficient GPU memory or use the separately reported 3dMDLab scan cohort, keeping its n=4 limitation explicit.

## Input-mesh-only shape-conditioned correction audit (26 Dec 2026)

The earlier shape-conditioned tip model used the held-out subject's 3D eye and mouth sensor landmarks to align and normalize its test feature. Although the nose-tip label itself was not provided to that model, this is not photo-only inference. I replaced its test feature path with a canonical frame computed only from the input Face Studio mesh's own eye and mouth vertices. Scan clouds and landmarks remain training targets; they are not read by the correction at held-out inference. The evaluator still uses the documented sparse sensor anchors to align predictions for scoring.

Under the same five-fold subject-held-out protocol, the input-mesh-only candidate reduced symmetric 2K-cloud distance from 9.822 to 9.584 %IOD (paired subject-bootstrap 95% CI −0.282 to −0.193; 80/90 identities improved). Nose-tip error changed from 11.688 to 11.540 %IOD (−0.148; CI −0.469 to +0.168), so this experiment does not demonstrate a nose-tip accuracy gain. Opposite-mouth-corner error improved from 12.772 to 12.607 %IOD (CI −0.235 to −0.097). All 90 meshes passed both topology gates: zero orientation flips and degeneracies; accepted triangle-area ratios ranged from 0.200 to 2.118.

This is the more realistic candidate for applying a learned correction to Face Studio meshes, but it remains trained and tested within 3DWF's capture domain against coarse Kinect point clouds. It is not Faro-scan validation, and the score still benefits from scan-derived alignment landmarks. Reproduce with `research/evaluate_3dwf_input_mesh_only_shape_conditioned_correction.py`; result: `research-data/3dwf-input-mesh-only-shape-conditioned-correction.json`.

## Input-mesh-only 3DWF model transferred to 3dMDLab (26 Dec 2026)

I transferred the nested input-mesh-only correction to 3dMDLab using five fold models trained on 3DWF alone. Each fold's ridge, surface strength, tip support, and amplitude came from its held-out 3DWF selection; no 3dMDLab scan influenced the correction, settings, or prediction. The correction canonicalizes each external mesh from its own eye and mouth landmarks. Only after producing and averaging the five candidate meshes did the scorer use registered LSFM scan landmarks for the same seven-point non-nasal alignment as the baseline and UVFaceFusion comparison.

Across eight expression scans from four people, ratio MAPE was 5.726% for the candidate, 6.824% for raw Face Studio, and 9.202% for UVFaceFusion. Candidate minus UV ratio error averaged -3.476 percentage points; all four subject averages favored the candidate, bootstrap CI [-6.360, -1.539], exact two-sided sign-flip p=0.125. Compared with Face Studio, candidate-minus-baseline ratio error averaged -1.098 points (subject-bootstrap CI [-1.972, +0.389], 3/4 subjects lower; exact sign-flip p=0.25). The four-person result is exploratory and does not establish universal superiority.

The geometry trade-off persists. Nose-surface error averaged 8.110 %IWD, versus 8.146 for Face Studio and about 7.476 for UVFaceFusion; candidate minus UV was +0.634 %IWD (CI [+0.192, +0.967], one of four subjects lower). Central-face error was 21.150 %IWD, versus 21.010 for Face Studio and about 18.018 for UVFaceFusion; candidate minus UV was +3.132 (CI [+1.842, +4.276], zero of four lower). Thus this model repeats the lower ratio error but still loses on geometry versus UVFaceFusion. All four exported candidate meshes passed the topology gate with zero flips and degeneracies, and their ensemble safety scale was 1.0.

This is the strongest current cross-dataset scan-backed evidence for the 3DWF input-mesh-only method, but it remains a four-person exploratory cohort and a mixed metric result. It is not a joint reconstruction win or a paper-ready general SOTA claim. Per-scan values and configurations are in `research-data/3dwf-input-mesh-only-3dmdlab-transfer.json`; candidate PLYs are in `research-data/3dwf-input-mesh-only-3dmdlab-meshes/`. Reproduce with `python research/transfer_3dwf_input_mesh_only_to_3dmdlab.py`. No production model change was made.

## 3DWF input-mesh support gate on 3dMDLab (26 Dec 2026)

I froze one 3DWF-trained input-mesh-only residual model and evaluated its transfer to the four iBUG 3dMDLab subjects. The predictor uses only each Face Studio mesh at inference; registered scans and scan landmarks enter evaluation alignment and scoring only. Nose-region surface change was +0.113 %IWD (subject-bootstrap 95% CI [-0.395, +0.622]; two subjects improved, two worsened). Central-face change was +0.273 %IWD (CI [+0.072, +0.474]; three of four worsened). This single-model transfer is distinct from the previously reported five-fold ensemble that lowered ratio MAPE but had mixed geometry.

I added an input-only support heuristic based on RMS distance between canonicalized meshes. Its cutoff is the 95th percentile of 3DWF leave-one-identity-out nearest-neighbor distances (0.02667 IOD), with no 3dMDLab data used to select it. It accepted 83/90 nested held-out 3DWF identities and rejected all four 3dMDLab identities. On 3dMDLab it therefore returns raw Face Studio and prevents the observed central-face regression, but offers no external improvement. The heuristic does not predict individual correction benefit: the seven rejected 3DWF identities still had better surface scores after correction (mean -0.292 %IOD, 7/7 improved). It is a capture-support warning, not an accuracy estimate or validated confidence score. Keep research-only; require more external cohorts before production use.

Reproduce with `python research/transfer_3dwf_mesh_correction_3dmdlab.py`; output: `research-data/3dwf-input-mesh-only-correction-3dmdlab-transfer.json`.

## 3DWF ratio estimate on native UVFaceFusion geometry (26 Dec 2026)

The preceding transfer showed better ratio point estimates but worse UVFaceFusion geometry. I therefore passed the frozen 3DWF input-mesh-only ratio estimate into a local alar-width warp on the native UVFaceFusion mesh. Only the ratio estimate comes from the new 3DWF model; the warp radius (0.04 eye-width) was selected using RealDenseFace training data under the existing native UV ratio-warp protocol. No 3dMDLab scan labels are used in the predictor or warp. The output retains native UVFaceFusion topology. Scoring uses the same registered LSFM scans, scan-derived ground-truth ratios, seven-point non-nasal alignment, and sampled surface metrics as the existing matched UVFaceFusion comparison.

Across eight scans from four independent subjects, ratio MAPE was 5.726% versus 9.202% for raw UVFaceFusion. The paired subject-mean difference was -3.476 percentage points (95% subject-bootstrap interval [-6.360, -1.539]); all four subject means favored the hybrid, but the exact two-sided sign-flip p-value was 0.125. The prior UV native ratio-warp method scored 7.920%; the new candidate's point difference was -2.194 points (CI [-4.884, +0.473], p=0.375), so superiority to that prior correction is unresolved.

Geometry was nearly preserved relative to raw UVFaceFusion. Nose surface error changed by +0.00393 %IWD (CI [+0.00082, +0.00815], exact p=0.25), and central-face error changed by -0.00358 %IWD (CI [-0.01389, +0.00242], exact p=1.0). These magnitudes are tiny; the slight nose-surface increase is measurable in the bootstrap but not significant by the exact subject sign-flip test. The local edits caused zero degenerate triangles, orientation flips, or extreme area ratios in all four subjects. The 3DWF correction was trained on three-view Face Studio meshes and transferred to two-view 3dMDLab inputs, so this result also crosses view-count and capture-domain conditions. The ratio point estimate is promising, but n=4 and exact p=0.125 prevent a broad superiority claim.

The four native-resolution candidate PLYs and per-scan scores are in `research-data/3dwf-ratio-native-uvfacefusion-3dmdlab-transfer.json` and `research-data/3dwf-ratio-native-uvfacefusion-3dmdlab-meshes/`. Reproduce with `python research/transfer_3dwf_ratio_to_native_uvfacefusion_3dmdlab.py`. No production model change was made.

## Held-out 3DWF Faro scan pilot for input-mesh-only correction (24 Dec 2026)

I exported the subject-1 out-of-fold prediction from the nested 3DWF input-mesh-only experiment. The corrector was trained without the held-out subject's Kinect fold. The Faro crop and registration remain the existing single-scan manual pilot: each mesh is aligned from two eye centers and one mouth corner to the subject's 2K labels, then receives the same 2K-to-Faro transform. The metric scan is used only for scoring and that common registration, not to train or tune the correction. Surface distance is bidirectional: exact point-to-triangle distance from 10,869 Faro samples and nearest Faro-point distance for 12,000 mesh samples.

The correction reduced symmetric mean surface distance from 12.472 mm to 12.332 mm (-0.140 mm, -1.12%). Scan-to-mesh mean changed from 12.250 to 12.053 mm; mesh-to-scan mean changed from 12.693 to 12.611 mm. Held-out mouth-corner error improved from 6.700 to 6.470 mm, while held-out nose-tip error worsened from 0.926 to 1.961 mm (+1.035 mm). UVFaceFusion remains better on symmetric surface distance at 11.436 mm; Pixel3DMM UV consensus is 12.435 mm. This is a mixed result on one manually cropped and registered person, not population evidence or a confirmed general improvement. The Faro comparison does not overturn the larger 3dMDLab result where this correction lost on surface geometry versus UVFaceFusion.

The exact scores and registration metadata are in `research-data/3dwf-faro-scan1-pilot.json`; reproduce with `python research/score_3dwf_faro_scan1_pilot.py`. The point-to-triangle scorer uses a centroid-tree candidate search with a conservative radius certificate to avoid the all-face temporary memory allocation. No production model change was made.

## RealDenseFace training-only calibration and validation (26 Dec 2026)

I checked whether the 3DWF ratio predictor's 3dMDLab gain transferred to the larger, already staged RealDenseFace-Ava256 scan-ratio holdout. The direct uncalibrated predictor failed this transfer: on the 11 validation identities with matched Face Studio meshes, MAPE was 14.184% versus 7.823% for raw five-view UVFaceFusion and 12.643% for Face Studio. The other two RealDenseFace validation identities have no complete Face Studio replay mesh and are not included in the matched candidate score.

To address the measured cross-domain bias, I compared identity, median multiplicative, and log-affine calibration on only the 232-subject RealDenseFace training split, with five-fold subject-disjoint OOF predictions. OOF MAPE was 11.329% for the uncalibrated 3DWF ratio, 6.973% for multiplicative scaling, 6.968% for log-affine calibration, and 5.696% for raw UVFaceFusion. I then selected a log-space blend weight between UVFaceFusion's ratio and the log-affine 3DWF ratio by the same OOF folds; the minimum was alpha 0.35 with 5.126% OOF MAPE. The final calibration and blend were refit using all 232 training people; no validation ratio selected them.

On the untouched 11-subject validation set, the calibrated 3DWF ratio alone scored 8.985% MAPE. The selected 0.35 blend, realized on native UVFaceFusion meshes by the RealDenseFace-training-selected local alar warp, scored 7.123% MAPE versus 7.823% for UVFaceFusion. Candidate-minus-UV was -0.699 pp (paired subject bootstrap 95% CI [-3.032, +1.502], exact two-sided sign-flip p=0.572; six of 11 subject errors were lower). Against Face Studio, the candidate was -5.519 pp by point estimate (CI [-12.043, +0.026], exact p=0.138). Full-mesh symmetric Chamfer to the registered scan surface was 43.713 mm for the candidate versus 43.624 mm for UVFaceFusion; candidate-minus-UV was +0.089 mm (subject-bootstrap 95% CI [-0.005, +0.193]). This offers no evidence of better full-face surface geometry. Alignment used the same scan-derived alar and inner-eye points, so the surface comparison is not independent of nasal placement; the scan reference is a registered FLAME fit rather than raw scanner geometry. These results do not establish superiority. The model was trained from three-view 3DWF and tested on five-view RealDenseFace; the RealDenseFace calibration was train-only. Ratio labels are registered-scan atlas endpoints with projection-order checks, not manual clinical landmarks.

Because the surface alignment above used alar points that also define the target ratio, I added a corresponding-vertex geometry score with seven non-nasal stable anchors (outer eye region, mouth corners, and chin) and a fixed UVFaceFusion-to-468 projection. On 11 validation people, the ratio-warp candidate versus UVFaceFusion had whole-face mean vertex error 9.8631 versus 9.8637 mm (delta -0.00060 mm; bootstrap CI [-0.00138, -0.00003], exact sign-flip p=0.102); error on the 12 predefined nose vertices was 6.2037 versus 6.2261 mm (delta -0.0225 mm; CI [-0.0511, -0.0010], p=0.102). Both methods remained worse than raw Face Studio on these projected targets (whole 8.167 mm, nose12 4.618 mm). The small candidate differences do not establish a mesh win. Scan targets are closest-point projections into the observed Face Studio frame, not manually labeled anatomical correspondences. Reproduce with `research/score_realdenseface_calibrated_ratio_hybrid_correspondence.py`; JSON: `research-data/3dwf-ratio-realdenseface-train-calibrated-correspondence-score.json`.

All 11 candidate meshes use native UVFaceFusion topology and passed the recorded degeneracy/flip/area checks. Full OOF/calibration and per-subject validation data are in `research-data/3dwf-ratio-realdenseface-train-calibrated-validation.json`; PLYs are in `research-data/3dwf-ratio-realdenseface-train-calibrated-validation-meshes/`. Reproduce with `python research/calibrate_3dwf_ratio_transfer_on_realdenseface_train.py`. No production change was made.

### Fold-model disagreement gate ablation

Hypothesis: when the five frozen 3DWF fold models disagree on the transferred alar-width/IOD ratio, the correction may be less reliable; a training-selected gate could omit it on those subjects. I used sample standard deviation of the five log-ratio predictions as the disagreement feature. Calibration, blend weight, and threshold were nested within subject-disjoint RealDenseFace training folds; the validation scans remained outside model and gate selection.

Nested training OOF MAPE was 5.191% for the fixed blend and 5.210% for the gate, versus 5.696% for UVFaceFusion. The final train-selected threshold was 0.0148578 log-ratio standard deviation. All 11 matched validation identities were below it, so the gate applied the correction to everyone and matched the fixed hybrid's 7.123% validation MAPE exactly (UVFaceFusion 7.823%). This rejects the tested disagreement gate as a helpful refinement in this setup; it does not invalidate the prior fixed-blend result or establish performance on a new cohort. PLY and score output: `research-data/3dwf-ratio-disagreement-gate-validation.json`; reproduce with `python research/experiment_realdenseface_ratio_disagreement_gate.py`.

## Two-view low-rank nasal residual transfer (26 Dec 2026)

I reran the nested low-rank nasal residual selection on RealDenseFace's fixed two-view training targets (232 training identities, 11 validation identities), then transferred the selected model without 3dMDLab adaptation. The RealDenseFace-only search selected sigma 0.4 cm, rank 20, ridge 10, and residual scale 0.5 from 324 candidates. The four external subjects and scans were not used for training or selection.

On four iBUG 3dMDLab subjects/eight scans, the full candidate regressed against raw Face Studio on the ratio (10.34% vs 6.82%, +3.52 percentage points; subject-bootstrap 95% CI [+0.16, +6.87]), nose surface (+2.53 %IWD, CI [+1.65, +3.41]; all four worse), and central-face surface (+5.91 %IWD, CI [+3.08, +8.90]; all four worse). Nose-length error improved by 2.28 %IWD (CI [-3.54, -1.03], all four improved); nasal-height error worsened by 18.87 %IWD (CI [+12.83, +24.91], all four worse). Tip-protrusion change was -1.82 %IWD with an interval crossing zero. This is a dimension trade-off, not a joint reconstruction improvement.

The stage decomposition shows the global correction caused most of the surface and ratio regression. Scoring the frozen local residual alone on the uncorrected mesh changed ratio MAPE by +0.36 percentage points (6.82% to 7.19%, CI [+0.04, +0.70]; all four worse), while nose and face surface changes were effectively zero (+0.0023 and -0.0004 %IWD, respectively, with intervals spanning zero). It also did not demonstrate a reliable metric improvement: nose-length change was -0.007 %IWD (CI [-0.145, +0.136]) and nasal-height change -0.163 %IWD (CI [-0.375, +0.052]). Adding it after the global correction left nose surface effectively unchanged (CI [-0.016, +0.009]) and worsened length by +0.217 %IWD (CI [+0.033, +0.419]). Thus matching the number of source views did not fix transfer, and the local residual alone did not improve this external pilot. Keep the method rejected for joint external accuracy; do not tune on these four subjects.

Reproduce the RealDenseFace two-view selection with `python research/score_realdenseface_learned_local_nasal_residual.py --targets research-data/realdenseface-two-view-shape-targets.json --output research-data/realdenseface-two-view-learned-local-nasal-residual-predictions.json`; transfer and score with `python research/transfer_realdenseface_learned_local_nasal_residual_3dmdlab.py --targets research-data/realdenseface-two-view-shape-targets.json --training-predictions research-data/realdenseface-two-view-learned-local-nasal-residual-predictions.json --output research-data/realdenseface-two-view-learned-local-nasal-residual-3dmdlab-transfer.json`.

## Nasal-tip correspondence sensitivity on 3dMDLab

Before another nose-shape sweep, I audited the 468-to-iBUG 68 image-point mapping used by the custom nasal measurement diagnostics. Across eight paired 3dMDLab images, the current Face Studio vertex 4 was a mean 38.09 px from official iBUG point 30. In four leave-one-subject-out folds using image annotations only, vertex 420 was selected in every fold and reduced held-out image distance to 25.28 px. A visual overlay on one view also places 420 closer to point 30; this is correspondence evidence, not an independent 3D validation.

I then applied that image-only mapping choice to the frozen Face Studio meshes and the eight registered LSFM scan references, with the existing seven non-nasal stable-anchor alignment. The same raw meshes score 46.13% IWD nose-length error with the current 168-to-4 endpoint and 10.88% with 168-to-420; all four subject means decreased (paired change -35.25 %IWD, subject-bootstrap 95% CI [-37.07,-32.64], exact sign-flip p=0.125). Tip-protrusion error changed from 22.00% to 6.51% IWD (paired change -15.49, CI [-21.15,-10.45], p=0.125). Nasal-height scores are unchanged because the tip endpoint is not used. This changes only the scoring correspondence, not a vertex or reconstruction output. The four-person sample and the unvalidated 468-to-68 anatomy mapping mean vertex 420 is a promising candidate, not yet an approved replacement. Surface-distance and scan-derived alar-width/IWD results are unaffected.

This weakens interpretation of earlier nose-length and tip-projection rankings, including the large errors reported for the current 168-to-4 mapping. Keep those dimensions marked exploratory until the endpoint is validated against a larger scan cohort or a documented topology correspondence. Reproduce the image-only fold selection with `python research/audit_3dmdlab_face_studio_2d_correspondence.py` and the scan-space sensitivity with `python research/audit_3dmdlab_nasal_correspondence_3d.py`. Artifacts: `research-data/3dmdlab-face-studio-2d-correspondence-audit.json` and `research-data/3dmdlab-nasal-correspondence-3d-validation.json`.

## RealDenseFace correction retrained with the image-audited tip endpoint

I reran the two-view low-rank nasal correction with endpoint 420 for nose length/depth and for the local nasal mask, keeping the same 232 training and 11 validation identities and nested train-fold selection. The selected residual scale changed from 0.5 (vertex 4 experiment) to 1.0. On the 11-person validation artifact, the frozen candidate reduced whole 468-point scan-projected error from 8.19 to 4.16 mm (paired subject bootstrap 95% CI [-5.03,-3.03]; exact sign-flip p=0.00098). Using endpoint 420, nose-length MAE changed 1.149 to 0.705 mm (CI [-0.897,-0.031], p=0.075); alar-width MAE worsened by 0.588 mm (CI [-0.063,+1.251]), and ratio MAPE changed 7.04% to 6.61% with an interval crossing zero. The 11 validation identities have already been reused in earlier project development, so this is not a fresh confirmatory result.

Frozen transfer to the four-person 3dMDLab pilot did not produce an overall gain. With the same endpoint-420 metric, ratio MAPE was 10.66% versus 6.82% raw; nose surface error was 10.67 versus 8.15 %IWD; central-face surface was 26.91 versus 21.01 %IWD. Nose-length error worsened from 10.88 to 20.52 %IWD, nasal height from 12.03 to 29.92 %IWD, while tip-protrusion change was -0.64 %IWD with an interval crossing zero. This is a better-selected in-domain correction under the alternative endpoint definition but still a negative cross-capture transfer. Do not adopt it as a general accuracy improvement or change the production landmark definition from this pilot.

Reproduce selection and export with `python research/score_realdenseface_learned_local_nasal_residual.py --targets research-data/realdenseface-two-view-shape-targets.json --output research-data/realdenseface-two-view-learned-local-nasal-residual-tip420-predictions.json --tip-index 420`; score the held-out split with `python research/compare_realdenseface_tip420_validation.py`; transfer with `python research/transfer_realdenseface_learned_local_nasal_residual_3dmdlab.py --targets research-data/realdenseface-two-view-shape-targets.json --training-predictions research-data/realdenseface-two-view-learned-local-nasal-residual-tip420-predictions.json --output research-data/realdenseface-two-view-learned-local-nasal-residual-tip420-3dmdlab-transfer.json`. Artifacts: `research-data/realdenseface-two-view-learned-local-nasal-residual-tip420-predictions.json`, `research-data/realdenseface-two-view-tip420-validation-comparison.json`, and `research-data/realdenseface-two-view-learned-local-nasal-residual-tip420-3dmdlab-transfer.json`.

## Raw-mesh local-only branch check

The earlier four-person 3dMDLab local-only nasal residual result applied a second-stage predictor directly to raw Face Studio, although that predictor's residual targets had been defined after a global correction. I made this a distinct candidate branch and separately selected it using five-fold subject-held-out RealDenseFace training predictions (324 local-only candidates; sigma 0.20 cm, rank 5, ridge 0.1, scale 1.0). On the reused 11-person validation split, whole-vertex MAE was effectively unchanged (8.1667 to 8.1665 mm; paired 95% CI [-0.0008, +0.0004]). Nasal-height MAE fell by 0.121 mm (2.802 to 2.682; CI [-0.223, -0.007]), while nose-length MAE rose by 0.015 mm (1.094 to 1.109; CI [-0.004, +0.033]) and tip-projection MAE was unchanged (+0.002 mm; CI [-0.014, +0.019]). Thus the prior external nose-length/height gains do not replicate on this held-out cohort; this branch is not a general reconstruction accuracy improvement. The 11 identities were used in earlier project development, so this remains exploratory. No production change was made.

Reproduce the nested selection and validation comparison with `research/score_realdenseface_learned_local_nasal_residual.py --tip-index 420 --tip-metric tipProjection --output research-data/realdenseface-two-view-tip420-projection-localonly-predictions.json` and `research/compare_realdenseface_tip420_validation.py --input research-data/realdenseface-two-view-tip420-projection-localonly-predictions.json --output research-data/realdenseface-two-view-tip420-projection-localonly-validation-comparison.json --candidate-key localOnlySelectedPositionsCm`.

## AST-Face frozen ratio transfer and VGGTFace coverage limitation (24 Dec 2026)

The frozen RealDenseFace-calibrated 3DWF ratio predictor plus local alar-width warp was transferred to 96 AST-Face registered meshes. AST inputs are five controlled renders per registered scan. The candidate reduced width/IOD MAPE from 6.565% to 3.896% against raw UVFaceFusion (paired subject bootstrap delta -2.669 percentage points, 95% CI [-3.043, -2.276], 89/96 favored). Against UVFaceFusion calibrated on the same RealDenseFace training split, it reduced MAPE from 4.230% to 3.896% (delta -0.333 pp, CI [-0.511, -0.159], 61/96 favored). This is a ratio-specific transfer signal, not a broad model win.

Whole 468-point mapped surface MAE was 4.12396 mm for UVFaceFusion and 4.12281 mm for the candidate (paired delta -0.00115 mm, CI [-0.00132, -0.00098]); calibrated UVFaceFusion was 4.12290 mm. Nose-12 MAE was 3.8040 mm for UVFaceFusion, 3.7644 mm for calibrated UVFaceFusion, and 3.7611 mm for the candidate, versus 2.8374 mm for Face Studio. The candidate's direct alar-width MAE was 2.083 mm versus 2.169 mm for calibrated UVFaceFusion, 3.349 mm for raw UVFaceFusion, and 1.646 mm for Face Studio. Nose length, height, and depth are exactly unchanged from UVFaceFusion because the warp changes alar width only.

At this point in the AST experiment, the VGGTFace run had only 14/232 target-matched training meshes because of GPU and host-memory OOM failures. The raw VGGTFace ratio MAPE (27.343%) was uncalibrated and was not a fair model comparison. This was later superseded after all 232 target-matched training predictions completed: RealDenseFace-training-only VGGTFace calibration reached 14.633% MAPE on AST, versus 3.896% for the frozen candidate (paired candidate-minus-VGG delta -10.736 pp, 95% subject bootstrap CI [-13.783,-8.244], 92/96 lower candidate error). This is a ratio-only result; VGGTFace geometry was not scored on AST. See `research-data/dense-benchmark/3dwf-realdenseface-ratio-hybrid-ast-transfer.json` and the updated AST section in `docs/RESEARCH_SCORECARD.md`.

The AST result is not a pristine final test: AST has appeared in prior project research, and its five inputs are renders from its own registered geometry rather than fresh natural photos. The tiny mapped-surface difference is likely of little practical consequence; the stronger finding is a modest scan-trained ratio improvement on this controlled transfer cohort, while Face Studio retains lower nasal surface and direct alar-width errors. No production model change was made. Full row-level results and meshes are listed in `docs/RESEARCH_SCORECARD.md` under the AST transfer heading and in `research-data/dense-benchmark/3dwf-realdenseface-ratio-hybrid-ast-transfer.json`.

## Nested local nasal dense-correction ablation on AST-Face (24 Dec 2026)

To address the global RealDenseFace corrector's AST whole-surface regression, I tested a Gaussian spatial gate around its 12 nasal vertices. Per-vertex correction weight is `alpha * exp(-0.5 * (d/(sigma*IOD))^2)`. Nested five-fold outer and four-fold inner subject-held-out RealDenseFace training selected model mode/ridge inside each outer fold; the local gate was chosen from only the resulting outer OOF predictions. A whole-error guard excluded candidates more than 0.02 mm worse than mapped UVFaceFusion, and the selection objective averaged normalized nose-12 error, width/IOD ratio MAPE, alar-width MAE, nose-length MAE, nasal-height MAE, and nose-depth MAE. Selected alpha was 1.0 and sigma 0.12 IOD.

Frozen transfer to the 96 AST controlled-render subjects yielded whole 468-point error 4.376 mm, nose-12 error 3.649 mm, and width/IOD ratio MAPE 3.971%. Against UVFaceFusion (4.443 mm, 4.340 mm, 7.385%), paired differences were -0.067 mm whole error (95% CI [-0.095,-0.040]), -0.691 mm nose-12 ([-0.849,-0.538]), and -3.414 ratio percentage points ([-4.204,-2.583]). Against the global RealDenseFace corrector it reduced whole error by 2.308 mm and nose-12 error by 0.306 mm, but ratio MAPE was 0.398 pp worse. Against Face Studio it improved whole error, ratio and nasal-height MAE, while nose-12 and nose-length MAE were worse. The local gate restores broader geometry while retaining much of the ratio and height gains, but it is not uniformly better on all nasal outcomes.

The 0.12-IOD Gaussian region is broad enough that endpoint measurements are essentially unchanged from the global corrector: nose length remains 5.313 mm MAE, worse than raw UVFaceFusion's 4.276 mm and Face Studio's 4.458 mm. Nasal height is 1.655 mm MAE versus 5.406 and 5.340 mm. This discrepancy identifies nose length as the next failure mode; future experiments should model tip/subnasale endpoint displacement separately from alar width and nasal height, with a geometry guard and scan-defined endpoint review.

Mesh verification found all 96 outputs have 468 finite vertices and 898 canonical triangles. Relative to mapped UVFaceFusion, there are zero degenerate triangles, seven orientation reversals, and 101 triangles whose area ratio lies outside [0.05, 20]. This checks topology and local area change only; it is not a self-intersection guarantee. `research/audit_local_nasal_dense_mesh_quality.py` regenerates the per-subject fields in the transfer JSON.

## Three-view UV geometry correction with a topology guard (24 Dec 2026)

To test whether sparse multi-view geometry can improve the app mesh without the
unreleased UVFaceFusion training code, I cached canonicalized per-view UV
point maps from its official inference path for the symmetric 0/2/4 subset.
All 243 staged train subjects and 13 staged validation subjects produced
512x512 caches; the matched scan-target table contains 232 training rows and
11 validation rows. The cache uses a low-memory approximation: VGGT aggregator
weights were cast to BF16 while camera/depth heads remained FP32. It does not
have a full-precision parity result. The per-view mask arrays required a
nearest-neighbor resize from 518 to 512 to match UV-map dimensions. Since
`nvdiffrast` is unavailable in the local environment, the inference patch also
skips UV-template raster-mask construction; the image parser masks and
per-view UV support still filter samples, and the 468 sample coordinates are
interpolated from points on the canonical template surface. Average validation
support was 2.13 valid views per Face Studio vertex.

For each Face Studio canonical vertex, I projected its template position onto
the UVFaceFusion canonical surface, interpolated that point's UV coordinate,
sampled each cached per-view geometry map there, and aligned each view to the
input mesh using seven non-nasal semantic anchors. A per-vertex ridge model
predicts a scan-supervised residual from the input shape and three view
residuals/support values. All five outer folds selected ridge alpha 100 using
four-fold inner subject-held-out selection on training identities only.
Validation scans did not select the ridge strength.

On the 11 matched validation subjects, unconstrained output reduced the
anchor-aligned 468-point mean error from 5.727 to 2.804 mm and the 12-point
nose error from 3.337 to 1.351 mm, while width/IOD ratio MAPE changed from
14.950% to 9.162%. However, this output reversed 201 triangle orientations
across the 11 meshes, so it is not a usable candidate as-is.

I added an input-only line search that scales each subject's predicted update
down to the largest tested value that preserves triangle orientation and
keeps every nondegenerate face area ratio within [0.05, 20]. The guard does
not use scan labels. Its validation scales had median 0.499 and range
[0.259, 0.671]; every guarded mesh had zero orientation reversals, zero
degenerate faces and zero area-ratio outliers. The guarded candidate scored
3.813 mm whole-face error, 2.184 mm nose error, and 10.982% ratio MAPE.
Against raw Face Studio, paired changes were −1.914 mm whole face (95%
subject-bootstrap CI [−2.283, −1.558]), −1.153 mm on the nose
([−1.356, −0.941]), and −3.969 percentage points ratio MAPE
([−5.237, −2.352]); 11/11 subjects improved on whole and nose errors and
10/11 improved on ratio MAPE.

Against the mapped five-view UVFaceFusion replay on the same subjects, the
guarded candidate improved whole error by 2.634 mm (CI [−3.118, −2.146],
11/11 subjects) and nose error by 1.564 mm (CI [−2.048, −1.033], 10/11),
but its ratio MAPE was 2.918 percentage points higher (CI [−2.157, +9.075],
5/11 subjects better). A training-only sweep of blends with five-view
UVFaceFusion, using equal normalized weights on whole geometry, nose geometry
and ratio error, selected zero blend weight; it did not improve the joint
objective. This is a meaningful scan-correspondence geometry
signal, not a joint accuracy win or a state-of-the-art claim. The comparator
is a project replay mapped to 468 vertices and does not match the published
UVFaceFusion paper's Chamfer benchmark protocol. The 11 validation identities
have also been reused in prior project experiments, and source labels are
registered-scan projected correspondences rather than raw scan surfaces.

I also ran one validation identity through three-view FP32 VGGT on the CPU,
because three-view FP32 still ran out of memory on the RTX 5050. Applying the
same frozen corrector changed the subject's raw corrected mesh by 0.585 mm
mean vertex displacement (1.743 mm p95; maximum 11.695 mm). Both precision
paths improved that one subject's scan-correspondence whole/nose errors, but
the output difference is not negligible and n=1 cannot establish cohort
parity. The BF16/FP32 valid-UV mask IoU was 0.574. The single-subject report is
`research-data/uvfacefusion-bf16-fp32-validation-pilot.json`.

Reproduce with `research/cache_uvfacefusion_sparse_inputs.py --split train
--views 0 2 4`, the same command with `--split validation`, then
`research/experiment_uvfacefusion_three_view_vertex_corrector.py`. CPU FP32
pilot: `research/cache_uvfacefusion_sparse_inputs.py --split validation
--subjects 1 --views 0 2 4 --aggregator-precision fp32 --device cpu`, followed
by `research/compare_uvfacefusion_bf16_fp32_pilot.py`. The full model,
per-subject metrics, alignment, guard scales and validation predictions are
in `research-data/uvfacefusion-three-view-vertex-corrector.json`. This is
research-only; no app/runtime path was changed. A full-precision cohort run
and a truly unused external scan cohort remain necessary before considering
integration or broad accuracy claims.

AST uses controlled renders from its registered scan meshes and has prior project use; this is one cross-dataset rendered transfer, not a natural-photo or pristine final test. The method is a research-only spatial blend, not a novel architecture or state-of-the-art claim. Literature context: M3DFB finds metric/alignment choices can change rankings ([DOI](https://doi.org/10.1109/FG61629.2025.11099357)); MOCHI is a CVPR 2026 dense-semantic multiview reconstruction system with a test-time optimization stage ([paper](https://arxiv.org/abs/2605.01450), [code](https://github.com/filby89/mochi)). No production change was made.

Reproduce with `python research/experiment_local_nasal_dense_corrector_ast.py`; regenerate quality and visualization with `research/audit_local_nasal_dense_mesh_quality.py` and `research/visualize_local_nasal_dense_ast.py`. Artifact: `research-data/dense-benchmark/local-nasal-dense-corrector-ast-transfer.json`, corresponding mesh folder, and [subject-18 ground-truth/error-map figure](../outputs/composed-nasal-corrector-ast-median-subject.png).

## Frozen composition: local nose geometry plus calibrated tip length

A fixed composition was evaluated after both components had been independently selected on RealDenseFace training identities: apply the local dense nasal corrector, then use a five-fold OOF affine nose-length calibrator and smooth tip displacement (alpha 1.0, sigma 0.02 IOD). No composition parameter was tuned on AST.

On 96 AST registered meshes with controlled five-view renders, candidate means were 4.376 mm whole 468-vertex error, 3.659 mm nose-12 error, 3.971% width/IOD MAPE, 2.740 mm nose-length MAE, and 1.655 mm nasal-height MAE. Compared with UVFaceFusion, paired 95% subject-bootstrap differences were -0.067 mm whole [-0.095,-0.040], -0.681 mm nose-12 [-0.839,-0.527], -3.414 pp ratio [-4.213,-2.580], -1.536 mm length [-2.050,-1.022], and -3.750 mm height [-4.221,-3.272]. The controlled-transfer result is favorable across all five measures, but AST has been reused by earlier project work and is not a fresh natural-photo test. Face Studio remains better on the 12-point nose error, 2.646 mm versus 3.659 mm.

The same frozen components were checked on the 11 RealDenseFace registered-scan validation identities. Versus UVFaceFusion the composition improved whole error by 0.556 mm (95% CI [-0.643,-0.468]), nose-12 by 1.988 mm ([-2.493,-1.517]), length MAE by 7.502 mm ([-9.109,-5.682]), and height MAE by 3.464 mm ([-5.164,-1.891]); width/IOD ratio changed by -0.103 pp with CI crossing zero ([-3.133,+3.047]). Whole error was 8.222 mm for the composition versus 7.598 mm for Face Studio, so it did not beat Face Studio on whole-surface accuracy. This internal validation split is identity-disjoint from training but heavily reused in the larger project, limiting its evidential independence.

All 96 AST candidate meshes have finite 468-point coordinates. The tip edit introduced no degenerate triangles and no area-ratio outliers beyond [0.05,20] relative to the local-only mesh, but introduced 15 orientation reversals. This does not establish self-intersection safety. A new real-photo/metric-scan cohort remains needed before broad superiority or paper-grade final-test claims. At the time of this AST report, VGGTFace comparison coverage was 14/232 and incomplete due to repeated local GPU/host OOM. This was later superseded: all 232 target-matched training predictions were completed and the frozen training-only ratio calibration was rerun; see `VGGTFace training-only ratio calibration completed` below. That later result establishes a ratio-only validation advantage, not superior mesh or nose geometry.

Artifacts: `research/experiment_scan_calibrated_nose_length_ast.py`, `research/experiment_composed_nasal_measurement_correction_ast.py`, `research-data/dense-benchmark/composed-nasal-measurement-correction-ast-transfer.json`, exported mesh folder, and [four-panel AST error map](../outputs/composed-nasal-corrector-ast-median-subject.png). No production change was made.

## Fresh rerun: two-view joint nasal correction on 3dMDLab

I reran the two-view joint nasal measurement experiment end-to-end from its staged RealDenseFace training inputs. Fold selection chose rank 75 and ridge 10, followed by a full-strength local alar gate with sigma 0.60 IOD. On the frozen four-person external 3dMDLab pilot, ratio MAPE was 8.357% for the candidate, 9.410% for mapped UVFaceFusion, and 6.824% for Face Studio. Candidate minus mapped UV was -1.053 percentage points, but its subject-bootstrap interval was [-4.713,+2.607] and only two of four people improved. Candidate minus Face Studio was +1.532 pp with interval [-2.615,+6.526].

The candidate was worse than mapped UVFaceFusion on nose surface: 7.773 versus 7.658% IWD, paired delta +0.115 [ +0.009,+0.221 ], with three of four people worse. Central-face surface was 18.974 versus 18.921% IWD (delta +0.053, CI [-0.014,+0.100]). Scan-referenced nose-length APE was 55.95% versus 56.22%; nasal-height APE 27.72% versus 28.02%; tip-protrusion APE 30.86% versus 30.82%. These tiny differences do not offset the surface regression. Raw Face Studio remained better on ratio, height and tip protrusion. The previous localized nasal-patch model had lower nose surface error (7.937% IWD) and much lower length APE (34.32%), but its ratio was 9.178%; neither candidate dominates all outcomes.

This rerun is a documented negative result: training-fold joint selection does not guarantee joint generalization to this small capture domain, and the ratio gain over UV is uncertain. Keep both as separate points on the geometry/measurement Pareto frontier; do not select a “winner” from ratio MAPE alone. Reproduction command: `python research/experiment_two_view_uvfacefusion_joint_nasal_measurement_3dmdlab.py`. Authoritative per-person values and meshes: `research-data/two-view-uvfacefusion-joint-nasal-measurement-3dmdlab-results.json` and `research-data/two-view-uvfacefusion-joint-nasal-measurement-meshes/`.

## Cross-fitted width adjustment on the localized two-view candidate

To retain the local-patch model's scan-length gain while attempting a width-ratio improvement, I trained a scale calibration on its RealDenseFace out-of-fold width/IOD values, cross-fitting that calibrator by identity. A smooth alar width displacement was selected under a guard that kept whole-face and nose-12 OOF vertex error within 0.10 mm of the unwarped local patch. The selected radius was 0.08 IOD at full strength.

Frozen transfer to the same four 3dMDLab people changed ratio MAPE from 9.178% to 8.941% (-0.237 pp; paired subject-bootstrap 95% CI [-2.674,+2.199], 2/4 improved). This remains worse than Face Studio at 6.824%. Nose-surface error changed by +0.0014% IWD (95% CI [-0.0036,+0.0063]) and central-face error by +0.0035% IWD: effectively unchanged. Nose-length error remained 34.32% IWD, lower than mapped UVFaceFusion at 56.22% and Face Studio at 46.13%; nasal-height and tip-protrusion stayed 22.50% and 28.48%. The mesh topology audit found zero degenerate triangles, orientation flips, or area-ratio outliers under the recorded thresholds.

This adjustment preserves the local candidate's geometry/length operating point but does not establish a ratio gain. The confidence interval is wide, the four-person cohort has prior use, and the development OOF data also selected the calibration and warp. Keep this as a research-only Pareto point. Reproduction: `python research/experiment_two_view_local_patch_width_calibration_3dmdlab.py`; results and meshes: `research-data/two-view-local-patch-width-calibration-3dmdlab-results.json` and `research-data/two-view-local-patch-width-calibration-meshes/`.

## Endpoint-constrained alar RBF warp on RealDenseFace (24 Dec 2026)

To prevent a scan-trained alar-width correction from changing nose length or nasal height, I implemented a Gaussian radial-basis deformation with fixed zero-displacement constraints at both inner canthi, subnasale, nose tip, and the nasal-height endpoint. Five-fold subject-held-out training selection over 232 identities chose sigma 0.50 IOD, correction fraction 0.75, and a 0.10 normal-ratio / 0.90 same-input UVFaceFusion ratio blend. The selected training OOF ratio MAPE was 4.998%; no validation scan labels were used for selection.

On the reused 11-person RealDenseFace validation cohort, ratio MAPE was 7.331%, versus 12.160% for the normal-guided input mesh and 7.823% for UVFaceFusion. Candidate-minus-UV was -0.492 percentage points (subject-bootstrap 95% CI [-3.068,+1.961], exact sign-flip p=0.729; 6/11 identities favored the candidate), so the difference from UVFaceFusion is unresolved. Against the normal-guided input, alar-width MAE changed from 3.675 to 2.513 mm (delta -1.162, CI [-3.088,+0.589]). Nose-length MAE stayed exactly 5.020 mm and nasal-height MAE 3.476 mm because their defining endpoints were pinned (maximum endpoint displacement 1.4e-10 mm). Tip-projection MAE was effectively unchanged (9.082 vs 9.080 mm).

Whole-surface error changed -0.021 mm (45.201 to 45.180; CI [-0.040,-0.004]) and face-region error -0.024 mm (15.259 to 15.235; CI [-0.039,-0.010]) against the normal-guided input. Against UVFaceFusion, face-region error changed -0.497 mm (15.732 to 15.235; CI [-1.103,+0.121], exact p=0.162). Mesh checks found zero degenerate triangles, orientation flips, and extreme area-ratio outliers. The constraints are verified, but this does not establish a win over UVFaceFusion. The validation identities have prior project use. Reproduce with `python research/experiment_realdenseface_endpoint_constrained_alar_warp.py`; full results and PLY paths: `research-data/skullptor-normal-estimator/endpoint-constrained-alar-warp.json`.

## Endpoint-constrained warp scale tie audit and AST transfer (24 Dec 2026)

The RealDenseFace OOF ratio MAPE differed by only about 1e-11 percentage points across RBF scales; raw floating-point ordering had selected sigma 0.50 IOD despite a much larger displacement. I added a predeclared 1e-6-percentage-point tie tolerance and selected the least-displacing scale, 0.15 IOD, using training data only. Re-running the 11-person validation kept the candidate ratio MAPE at 7.331%; whole-surface change versus its normal-guided input became -0.009 mm (CI [-0.019,+0.001]), and face-region change -0.003 mm (CI [-0.006,-0.001]). Pinned length/height endpoints remained unchanged.

I then applied this frozen setting to the 96 AST-Face five-view meshes and compared it with the earlier Gaussian warp using the same five input images and the same-input UVFaceFusion ratio target. Endpoint-constrained RBF error was 4.574 mm whole and 2.937 mm on the 12 nose vertices, versus 4.577 and 2.963 mm for the previous warp. Paired RBF-minus-previous differences were -0.00248 mm whole (95% CI [-0.00368,-0.00128], 63/96 improved) and -0.02574 mm nose-12 ([-0.03060,-0.02099], 81/96 improved). Ratio MAPE was identical to the UVFaceFusion target at 7.385% by construction; nose length and height MAEs were unchanged to numerical precision. The RBF still scored 0.00489 mm worse than Face Studio on whole error and 0.29098 mm worse on nose-12 error. It scored 0.13114 mm worse than UVFaceFusion on whole error and 1.40310 mm better on nose-12 error. Thus the tie correction produced a small, statistically resolved gain over the prior warp, but not an overall win over Face Studio or UVFaceFusion. All 96 PLYs passed topology checks, and the maximum displacement of pinned landmarks was below 1e-14 in stored coordinates. Reproduce with `research/experiment_ast_endpoint_constrained_alar_warp.py`; the per-subject results and meshes are in `research-data/dense-benchmark/ast-endpoint-constrained-alar-warp.json` and its mesh folder. The median-subject error map is `outputs/ast-endpoint-constrained-alar-warp-comparison.png`.

### Follow-up: localized ratio warp and view-matched training

The RealDenseFace local alar-width displacement was selected using training
outer-fold predictions only. It uses the five-view UVFaceFusion width/IOD
cue, beta 0.25, and Gaussian radius 0.18 IOD, followed by the input-only
topology guard. On the reused 11-subject validation subset, the three-view
candidate scores 3.895 mm whole-468, 2.210 mm nose-12, and 8.508% width/IOD
MAPE. Face Studio scores 5.727, 3.337, and 14.950%; mapped five-view
UVFaceFusion scores 6.447, 3.748, and 8.064%. Against Face Studio the paired
bootstrap intervals favor the candidate on all three metrics. Against
UVFaceFusion, geometry improves, but ratio MAPE is 0.445 pp higher and its
paired interval crosses zero. All 11 validation outputs pass orientation and
area checks at full correction strength.

A separate view-count-matched model was trained from front/profile
RealDenseFace cues (indices 0 and 4), with the same training-only local warp.
Its training OOF scores 2.812 mm whole-468, 1.440 mm nose-12, and 7.171% ratio
MAPE. On the reused validation split it scores 3.670 mm whole-468, 2.107 mm
nose-12, and 8.538% ratio MAPE. This is a modest geometric improvement over
the three-view candidate on this validation split, but ratio is slightly
worse and this is not independent confirmation. Reproduce with
`python research/experiment_uvfacefusion_three_view_vertex_corrector.py
--views 0 4`; model and metrics:
`research-data/uvfacefusion-2-view-vertex-corrector-0-4.json`.

As a domain-diversity ablation, I added the existing RealDenseFace+3DWF
multi-domain endpoint correction to the frozen RealDenseFace-only dense
residual. Under the same four-person, two-IWD nasal crop protocol, the
multi-domain endpoint model alone scored 16.083% IWD surface error and 5.113%
ratio MAPE. The additive composition scored 22.653% and 7.586%, worse than
Face Studio (14.575%, 6.824%) and either component alone. The endpoint model
does improve its previously reported broader face-surface metric, but that
gain does not carry into this stricter nasal crop; direct composition is
rejected. The summary and per-scan metrics are in the same transfer JSON.

### Three-view transfer to the 3DWF sensor cohort

To test the current RealDenseFace-only model beyond the four-person 3dMDLab
set, I cached matched views 0/1/2 for the 232 RealDenseFace training subjects,
11 reused validation subjects, and 92 staged 3DWF capture folders. The frozen
three-view model was trained on RealDenseFace only and evaluated on the 90
identities with paired 2K point clouds and five 3D landmarks. Under three-point
alignment (both eyes and left mouth), the symmetric point-cloud surface error
was 9.823% IOD for Face Studio and 9.840% for the learned residual; paired
change +0.017 pp, subject-bootstrap 95% CI [-0.055,+0.090], 44/90 improved.
Held-out nose-tip error fell from 11.688% to 11.349% IOD (change -0.339 pp,
CI [-0.601,-0.068], 55/90 improved), and right-mouth error fell from 12.772%
to 11.543% (change -1.230 pp, CI [-1.637,-0.830], 74/90 improved). The model
therefore transfers endpoint detail on this low-resolution sensor cohort,
without improving the aggregate surface score. The topology guard limited
correction scale to 0.078–0.695; 87/90 subjects were below half strength. The
training-only smoothing sweep selected zero smoothing, so smoothing was not
forced to help the 3DWF cohort. This is useful cross-domain evidence for nose
and mouth landmarks, not proof of whole-mesh or high-resolution scan accuracy.
The 3DWF corpus has also appeared in earlier project experiments, although
this candidate was trained only on RealDenseFace. Reproduce with
`python research/evaluate_uvfacefusion_vertex_corrector_3dwf.py`; report:
`research-data/dense-benchmark/uvfacefusion-realdenseface-corrector-3dwf-transfer.json`.

### Nested composition with the 3DWF-trained surface model

I exported held-out predictions from the existing five-fold nested 3DWF
shape-conditioned corrector, then composed each with the frozen
RealDenseFace-only three-view residual. For each outer fold, the residual
weight was selected from 0, 0.25, 0.5, 0.75, and 1 using only the other four
folds and an equal relative objective over symmetric surface distance, nose
tip, and opposite-mouth error. All five folds selected weight 1.0.

On the 90 outer-fold-held-out identities, the composition reduced symmetric
2K-cloud surface error from 9.822% to 9.655% IOD (paired change -0.167 pp,
subject-bootstrap 95% CI [-0.241,-0.092], 62/90 improved). Scan-to-mesh
distance fell 0.175 pp (CI [-0.265,-0.085]); mesh-to-scan fell 0.160 pp (CI
[-0.227,-0.094]). Opposite-mouth error fell 1.000 pp (CI [-1.311,-0.691],
75/90 improved). Nose-tip error changed -0.155 pp, with a CI crossing zero
[-0.549,+0.245]. The 3DWF-specific model alone had lower symmetric surface
error (9.584% IOD), so the composition trades 0.070 pp of that surface gain
for a 0.835 pp improvement in opposite-mouth error; nose-tip error is
effectively unchanged. All 90 compositions passed the topology gate; accepted
scales ranged 0.45–1.0. This supports a multi-domain surface model plus
RealDenseFace residual on the 3DWF sensor cohort, but it is still low-resolution
sensor evidence and does not erase the negative four-person 3dMDLab nasal
transfer. Reproduce with
`python research/export_3dwf_nested_oof_meshes.py` and
`python research/evaluate_3dwf_oof_plus_realdense_vertex_correction.py`;
artifacts are `research-data/3dwf-input-mesh-only-shape-conditioned-oof-meshes.json`
and `research-data/3dwf-oof-plus-realdense-vertex-correction-composition.json`.

### Mouth-local residual search on nested 3DWF predictions

Because the global RealDenseFace residual improves the opposite-mouth
landmark but gives up a small amount of the 3DWF model's surface gain, I
tested whether concentrating that residual around Face Studio vertex 291
could retain both outcomes. I built Gaussian masks from shortest-path
distances on the Face Studio triangle graph and selected residual strength
and radius by nested five-fold subject-held-out validation. The search
included zero residual, radii from 0.05 to 1.0 IOD, and an exact global field.
Every outer fold selected full residual strength with the exact global field;
no local radius or partial strength improved the equal-normalized objective
over Face Studio. The held-out result reproduces the prior composition:
symmetric surface error 9.655% IOD versus 9.584% for the 3DWF-only model
(delta +0.070 pp, 95% paired subject-bootstrap CI [+0.020,+0.120]); opposite-
mouth error 11.772% versus 12.607% (delta -0.835 pp, CI [-1.118,-0.551]);
nose-tip error is effectively tied (delta -0.007 pp, CI [-0.159,+0.143]).
All candidate outputs passed the topology gate. This rules out the tested
mouth-local residual as a way to improve the surface/endpoint trade-off; the
global composition remains the best-supported joint candidate on this
low-resolution, previously used 3DWF cohort. Reproduce with
`python research/evaluate_3dwf_oof_mouth_local_residual.py`; output:
`research-data/3dwf-oof-mouth-local-realdense-residual.json`.

### Frozen 3DWF model transfer to the Pixel-Face public scan example

I applied the five fold-specific 3DWF input-mesh-only models as a frozen
ensemble to the existing three-view Pixel-Face Face Studio mesh. Each model
was trained without one 3DWF fold; the Pixel-Face scan was not used for
inference or model selection. I then composed the ensemble output with the
already frozen RealDenseFace composed nasal residual and scored both outputs
with the existing one-subject Pixel-Face surface protocol. The 3DWF ensemble
reduced nose-crop symmetric ARMSE-style distance versus raw Face Studio from
0.14593 to 0.13282 IWD at radius 0.6, but its near-alar ratio APE was 23.78%
versus 25.68% and tip error was 0.2683 versus 0.2542 IWD. The combined output
was 0.08953 IWD surface distance / 14.17% ratio APE / 0.1210 IWD tip error;
the matched RealDenseFace-only composed candidate was better at 0.06696 IWD /
7.97% / 0.1053 IWD. UVFaceFusion remained best on surface and ratio among
these rows (0.05586 IWD and 2.86% ratio APE). The composed correction passed
the topology gate with scale 0.55, zero flips, and zero degenerate triangles.
This is an exploratory single-subject cross-domain diagnostic, not a
population result. It provides no evidence that the 3DWF residual improves
the stronger RealDenseFace transfer on an independent scan, and the selected
3DWF configurations vary across folds. Reproduce with
`python research/transfer_3dwf_realdense_composition_to_pixelface.py` then
`python research/score_pixelface_armse_style_sample.py`; artifacts:
`research-data/pixelface-public/3dwf-realdense-composition-transfer.json` and
`research-data/pixelface-public/armse-style-comparison.json`.

### Pixel-Face non-nasal alignment sensitivity

The existing Pixel-Face ARMSE-style score aligns with both alae and both
inner canthi, so I added a separately reported sensitivity using the two
inner canthi and chin only (Face Studio vertices 133/362/152 to scan landmarks
55/58/16). No alar landmark enters this similarity transform. On the same
single scan, nose-crop symmetric ARMSE-style errors at radii 0.6/0.8/1.0 IWD
were 0.05619/0.05301/0.04992 for VGGTFace and 0.08341/0.07494/0.06924 for
UVFaceFusion. The alar-anchored protocol had favored UVFaceFusion over VGGTFace
(0.05586/0.05211/0.05046 versus 0.05819/0.05385/0.05526). Therefore the
surface ranking is alignment-sensitive in this one-subject sample. The
RealDenseFace thin-profile composed correction scored 0.08031/0.08197/0.08002
under non-nasal alignment, and the 3DWF-plus-RealDenseFace composition scored
0.08759/0.08440/0.07987; neither beat VGGTFace. These are two sensitivity
protocols on one capture, not population evidence. The new alignment uses
three manually checked non-nasal landmarks, so annotation and three-point
pose/scale uncertainty remain. Reproduce with
`python research/score_pixelface_non_nasal_alignment_sensitivity.py`; result:
`research-data/pixelface-public/non-nasal-alignment-sensitivity.json`.

### Joint-objective ridge-strength selection ablation

The three-view RealDenseFace corrector previously selected ridge strength by
whole-face correspondence error, while later model choices considered nose
error and alar-width/IOD ratio. I added an optional nested-CV objective that
equally averages the topology-guarded whole-face, nose-12, and ratio errors,
each normalized by the corresponding Face Studio baseline. Selection uses
training identities only. The five outer folds selected ridge strengths
100, 100, 0.01, 0.1, and 100; their median remains 100, the same as the
whole-face-selected model. Consequently the frozen validation candidate is
effectively unchanged: before the separate ratio warp, topology-guarded
whole-face error is 3.716 mm versus 3.716 mm for the baseline selection,
nose error is 2.117 mm for both, and ratio MAPE is 11.387% for both. After
the independently training-selected local ratio warp, the joint-alpha variant
is 3.806 mm whole / 2.142 mm nose / 8.483% ratio, also effectively matching
the baseline-alpha result. Training OOF topology-guarded scores are worse for
the joint selection (4.147 mm / 2.269 mm / 9.024%) than for whole-error alpha
selection (3.983 mm / 2.173 mm / 8.815%). This does not improve accuracy and
shows that the extra objective yields unstable fold choices without changing
the final full-training model. Keep the original selection as the simpler
baseline. Reproduce with
`python research/experiment_uvfacefusion_three_view_vertex_corrector.py --views 0 1 2 --alpha-objective joint`;
output: `research-data/uvfacefusion-3-view-vertex-corrector-0-1-2-joint-alpha.json`.

The frozen two-view candidate was then transferred to the four-person iBUG
3dMDLab set, using two-view UVFaceFusion cues and no scan input during
prediction. Under the four-anchor scan alignment and two-IWD nasal crop
diagnostic, Face Studio scored 14.575% IWD symmetric nearest-vertex error and
6.824% ratio MAPE. Two-view UVFaceFusion scored 17.860% and 9.410%. The
learned residual alone scored 19.179% and 4.636%; the complete residual plus
local ratio warp scored 19.232% and 5.191%. Thus the in-domain geometric gain
did not transfer: both corrected variants worsen scan surface error compared
with Face Studio, although ratio error improves. The local warp adds a small
surface penalty and is less accurate on ratio than the residual-only output
on these four subjects. This transfer was not used for tuning and is a
negative result for cross-domain geometry; the cohort is still too small for
a broad population claim. The nearest-vertex metric is not the official
3dMDLab metric and its four-anchor alignment conditions placement on scan
landmarks. Reproduce with
`python research/evaluate_uvfacefusion_vertex_corrector_3dmdlab.py`; report:
`research-data/dense-benchmark/uvfacefusion-two-view-corrector-3dmdlab-transfer.json`.
To separate the stages, a ratio-warp-only control was also scored with the
same frozen beta and radius applied to raw Face Studio. It measured 14.581%
IWD surface error and 6.639% ratio MAPE, essentially unchanged from baseline
(paired surface delta +0.0054 pp IWD, bootstrap CI [-0.0238,+0.0565]; ratio
delta -0.185 pp, CI [-1.908,+1.233]). With n=4, neither difference is
resolved; the exact sign-flip p-values are 1.0 and 0.875. This control is a
more conservative ratio adjustment than the learned full-mesh residual, but
it does not demonstrate a measurable improvement.

### Rejected calibration follow-up: per-vertex correction gains

I fit a scalar [0,1] gain for each template vertex from the RealDenseFace
subject-held-out outer-fold residual predictions, minimizing scan-target
residual error while preserving each predicted displacement direction. The
gains were then frozen into the final model. This is a train-only calibration;
the validation split did not choose gains. On the reused 11-person validation
set, the final two-view result remained 3.670 mm whole-468, 2.107 mm nose-12,
and 8.538% ratio MAPE, effectively unchanged from the prior frozen result.
On the already inspected four-person 3dMDLab transfer, learned-residual
surface error changed only from 19.179% to 19.179% IWD after rounding, while
the full candidate remained at 19.232% versus 14.575% for Face Studio. The
per-vertex gain did not address the observed domain shift and is not a useful
transfer fix. The updated weights and selection diagnostics are stored in
`research-data/uvfacefusion-2-view-vertex-corrector-0-4.json`.
Texas 3DFRD is excluded per the user's direction.

## Joint metric scale selection: negative AST transfer (26 Dec 2026)

A six-term equal-weight normalized training objective selected the endpoint-constrained alar RBF scale using scan correspondence over 468 points, nose correspondence over 12 points, width/IOD MAPE, nose-length MAE, nasal-height MAE and tip-projection MAE. Five-fold subject-held-out ratio calibration supplied the ratio term. It selected sigma 0.50 IOD, correction fraction 0.75, and a 0.10 normal-calibrator / 0.90 same-input UVFaceFusion blend. AST and RealDenseFace validation labels were excluded from selection, though the normal-guided base model had been trained on RealDenseFace training scans; treat this as development selection, not an unbiased evaluation of the base model.

On 96 AST controlled-render subjects, the joint-selected warp scored 4.6200 mm whole-face and 3.0513 mm nose-12, versus 4.5766 and 2.9627 mm for the prior Gaussian warp. Paired candidate-minus-prior deltas were +0.04336 mm whole (95% CI [+0.03153,+0.05526], 72/96 worse) and +0.08860 mm nose-12 ([+0.06449,+0.11189], 75/96 worse). Ratio MAPE was 7.3849% by construction. The ratio-only sigma 0.15 RBF was better by 0.04584 mm whole and 0.11434 mm nose-12. Nose length and height remained pinned; all 96 meshes passed implemented triangle checks. This is negative cross-dataset transfer for the joint objective, not evidence of model superiority. AST is previously used and controlled-rendered, so it is not a pristine real-photo test.

Reproduce with `research/experiment_realdenseface_endpoint_constrained_alar_warp.py`, `research/experiment_ast_endpoint_constrained_alar_warp.py`, and `research/visualize_ast_endpoint_constrained_alar_warp.py`. Results: `research-data/dense-benchmark/ast-endpoint-constrained-alar-warp-sigma-050.json`; figure: `outputs/ast-endpoint-constrained-alar-warp-sigma-050-comparison.png`.



## GLVD-inspired dynamic-anchor corrector: AST domain-transfer failure

A five-view vertex corrector with predicted 3D anchor displacements and per-vertex conditioning was trained on RealDenseFace. On the reused 11-subject RealDenseFace validation split it reduced whole-surface error 42.676 to 28.982 mm (paired -13.694 mm, 95% CI [-15.902,-11.485]) and face-region error 16.919 to 12.443 mm (-4.476 mm, CI [-5.070,-3.898]). The frozen model regressed on 96 AST-Face subjects: 7.365 mm whole and 5.410 mm nose-12, compared with Face Studio at 4.569/2.646 mm and UVFaceFusion at 4.443/4.340 mm. Width/IOD ratio MAPE was 14.719%, compared with 14.214% and 7.385%. The ratio-matched hybrid retained 7.385% ratio error but increased whole/nose error to 7.384/5.689 mm. This is a strong domain-shift failure of unrestricted learned residuals, not an exact GLVD reproduction. The experiment does not explicitly separate identity and expression. Reproduce with `research/experiment_glvd_dynamic_anchor_corrector.py`; results are in `research-data/glvd-dynamic-anchor-ablation/`.

## Pixel-Face public scan surface diagnostic

The three-view UVFaceFusion and VGGTFace meshes were compared against the accessible single-subject structured-light scan. Input image hashes were verified against the frozen capture manifest. A global similarity alignment used two alar and two inner-canthal scan landmarks, without ICP. With 40,000 area-weighted samples per mesh, normalized symmetric mean error was 0.06162 IWD versus 0.06341 IWD for the 2-IWD midface crop, and 0.03628 versus 0.03950 IWD for the 0.75-IWD nose crop. Median ordering is mixed: VGGTFace has lower midface median; UVFaceFusion has lower nose median. This is a one-person diagnostic with no inferential statistics; alignment includes both alae and conditions nasal geometry. It is not official Pixel-Face ARMSE and does not rank methods. No Face Studio mesh exists for this capture. The 2D frontal/profile distance visualization is `outputs/pixelface-public-nose-surface-error.png`; the reproducible scorer is `research/score_pixelface_surface_sample.py`, with raw output in `research-data/pixelface-public/surface-comparison.json`.

### Pixel-Face paper-inspired nose-centered surface metric

I implemented a second one-subject scan diagnostic following Pixel-Face's nose-centered bidirectional closest-surface comparison structure. The scan intercanthal distance is set to one IWD; the crop is centered at verified scan point 46, and radii 0.6, 0.8 and 1.0 are reported. With a shared four-point similarity alignment and 80,000 area-weighted samples, UVFaceFusion symmetric RMS distances were 0.05586, 0.05211 and 0.05046 IWD; VGGTFace was 0.05819, 0.05385 and 0.05526 IWD. UVFaceFusion's mapped tip was 0.04989 IWD from scan point 46 versus 0.09574 for VGGTFace. This ranking agrees with the previous custom sampled-mean diagnostic on the same subject. It remains an ARMSE-style exploratory metric, not a reproduction of the official Pixel-Face score: normalization uses inner-canthal distance, surface integrals use area-weighted query sampling; K=16 and K=32 triangle candidate results agree, n=1, and the shared alignment uses the alae. Results and code: `research-data/pixelface-public/armse-style-comparison.json`, `research/score_pixelface_armse_style_sample.py`. A matched three-view Face Studio run and cross-model comparison were added in the later Face Studio Pixel-Face section.

### Face Studio three-view transfer on Pixel-Face public scan

Face Studio FaceLandmarker detections and `fuseShape` were run on the same three verified RGB inputs as UVFaceFusion/VGGTFace, with scan data excluded during reconstruction. The photo-source thin-profile variant measured width/IWD 1.2251, versus scan references 0.9750 (25.65% APE) and 1.0358 (18.27%). Its nose-tip point error was 0.2215 IWD, and nose-centered symmetric RMS surface errors at crop radii 0.6/0.8/1.0 IWD were 0.13715/0.14081/0.13873. Generic and matrix-distance perspective-aware research variants had ratios 1.2254/1.2116 and surface errors 0.14593/0.14609/0.14234 and 0.12775/0.13121/0.13173. The perspective-aware variant reduced Face Studio surface error and tip offset on this one sample but remained worse than UVFaceFusion and VGGTFace across the reported nasal geometry metrics; its width ratio barely moved. This is a negative external diagnostic for current Face Studio, not population evidence. Input capture count is three, not the normal five-photo workflow. Alar points participate in the shared alignment. Full per-model rows and hashes: `research-data/pixelface-public/armse-style-comparison.json`; inference mesh, detector/code hashes and per-view yaw: `research-data/pixelface-public/facestudio-meshes.json`; browser runner: `research/pixelface-face-studio-runner.html`.

### RealDenseFace-trained correction transfer to Pixel-Face

The frozen 232-subject RealDenseFace-trained local nasal mesh corrector transferred to the same three Pixel-Face images without scan access at inference. On the Face Studio photo-source thin-profile mesh, ratio APE changed from 25.65% to 7.20% against the released near-alar reference and from 18.27% to 0.90% against the separately marked lateral-alar reference. Nose-tip error changed from 0.2215 to 0.0894 IWD. Nose-centered symmetric RMS at radii 0.6/0.8/1.0 IWD changed from 0.13715/0.14081/0.13873 to 0.06667/0.07726/0.08353. The corrected result remains worse than UVFaceFusion on the released near-alar ratio (2.86%) and all three surface radii (0.05586/0.05211/0.05046). The scan is one person and the input has three rig views, so this is positive transfer evidence over raw Face Studio only, not broad superiority evidence. A separately calibrated tip-length stage slightly worsened tip error and made negligible surface differences on this transfer.

Reproduce with `research/transfer_realdenseface_corrector_to_pixelface.py`, then `research/score_pixelface_armse_style_sample.py`. Corrected meshes and inference provenance: `research-data/pixelface-public/realdenseface-corrector-transfer.json`; shared comparison: `research-data/pixelface-public/armse-style-comparison.json`.

### Surface-aware DINO corrector Pixel-Face transfer

Follow-up PnP sampling used the Face Studio mesh, detected points and the documented 63-degree default vertical FOV; PnP reprojection RMS was 2.36–2.39 px with 440–450 inliers. Surface RMS was 0.10898/0.10798/0.10486 IWD and tip error 0.1543 IWD, nearly unchanged from direct-landmark sampling (0.10880/0.10810/0.10566 and 0.1540). The PnP+UV-ratio variant scored 0.11815/0.11598/0.11125 IWD, also close to the landmark+UV-ratio result. Using mesh projections did not close the observed transfer gap on this one sample. The score JSON additionally contains all four DINO candidates and exact weight hashes.

The frozen RealDenseFace five-view area-guard5 corrector was also run with three Pixel-Face views and no scan at inference. Because the three-view sample lacks the training pipeline's PnP camera estimates and parser masks, the adapter used square face crops, FaceLandmarker sampling points, a convex-hull support mask, and estimated yaw. It reduced raw Face Studio nose RMS from 0.13715/0.14081/0.13873 to 0.10880/0.10810/0.10566 IWD at radii 0.6/0.8/1.0, but remained worse than both the simpler RealDenseFace local nasal correction (0.06667/0.07726/0.08353) and UVFaceFusion (0.05586/0.05211/0.05046). Width/IWD ratio APE was 12.38%/5.77%, tip error 0.1540 IWD. A UVFaceFusion-ratio hybrid restored the exact baseline ratio but worsened surface RMS to 0.11800/0.11648/0.11224 IWD. The changed input preparation and 3-versus-5 view count make this a stress-transfer failure, not an evaluation of the model under its intended calibrated five-view conditions. Both outputs passed local triangle orientation/degeneracy checks. Reproduction: `research/transfer_surface_aware_corrector_to_pixelface.py` and `research/score_pixelface_armse_style_sample.py`; full results: `research-data/pixelface-public/surface-aware-corrector-transfer.json` and `research-data/pixelface-public/armse-style-comparison.json`.

## RealDenseFace non-nasal alignment sensitivity for the three-view corrector

I rescored the frozen three-view corrector and matched Face Studio and mapped five-view UVFaceFusion meshes after a seven-point similarity alignment using eye, mouth, and chin vertices (Face Studio 33, 133, 263, 362, 61, 291, 152); the alar vertices were excluded from the transform. On the reused 11-subject RealDenseFace validation subset, Face Studio scored 8.102 mm whole-468 and 6.994 mm nose-12 error, with 14.950% width/IOD ratio APE. The topology-guarded corrector plus local ratio warp scored 5.767 mm, 4.854 mm, and 8.483%. Paired against Face Studio, changes were -2.335 mm whole (95% subject-bootstrap CI [-2.919, -1.771], 11/11 better), -2.140 mm nose ([-2.751, -1.559], 11/11 better), and -6.468 percentage points ratio ([-9.138, -3.600], 10/11 better). Mapped UVFaceFusion scored 8.887/7.958 mm and 8.064%; the corrector's whole and nose errors were lower by 3.120 and 3.104 mm (11/11 and 10/11 better), while UVFaceFusion had a 0.419 pp lower ratio APE point estimate. This shows the geometry gain is not solely an artifact of including alar vertices in the alignment, while ratio and surface metrics still favor different outputs. Targets are registered scan-derived FLAME fits, not raw scan surfaces, and the same 11-person development validation set has prior reuse; this is an alignment sensitivity, not independent final-test evidence. Reproduce with `research/score_uvfacefusion_corrector_nonnasal_alignment.py`; output: `research-data/uvfacefusion-3-view-nonnasal-alignment-sensitivity.json`.

## VGGTFace matched RealDenseFace validation: raw ratio and non-nasal geometry

I used the completed VGGTFace five-view outputs for the 11 identities with complete Face Studio, UVFaceFusion, and scan-derived registered FLAME targets. Similarity alignment used seven corresponding non-nasal vertices (33, 133, 263, 362, 61, 291, 152). VGGTFace's trimmed topology maps to 466 of the 468 Face Studio vertices, including all 12 predefined nose vertices; every method was scored on those same 466 correspondences. This is corresponding-vertex error against a registered scan-derived FLAME fit, not raw scan-surface distance.

Face Studio scored 8.033 mm whole mapped-point MAE and 6.994 mm nose-12 MAE. UVFaceFusion scored 8.828 and 7.958 mm. VGGTFace scored 9.016 and 8.306 mm. Against Face Studio, VGGTFace was worse by 0.983 mm whole (95% paired subject-bootstrap CI [+0.480, +1.476], 1/11 better) and 1.312 mm nose ([+0.634, +2.054], 1/11 better). Against UVFaceFusion, VGGTFace was +0.188 mm whole ([-0.123, +0.520], unresolved) and +0.348 mm nose ([+0.0008, +0.681], 3/11 better). The raw ratio MAPE was 14.950% for Face Studio, 7.823% for UVFaceFusion, and 12.932% for VGGTFace. VGGTFace's raw ratio difference versus Face Studio was -2.018 pp (CI [-10.185, +5.556], unresolved); versus UVFaceFusion it was +5.110 pp ([+0.135, +8.994], worse on 9/11). The ratio scalar calibrated on the 243-person training split is not included in this raw-only pass; it remains to be scored after training coverage completes. These 11 validation identities have prior project use, and raw VGGTFace is not the final calibrated comparison. Reproduce with `python research/score_realdenseface_dense_baseline_transfer.py --raw-only`; result: `research-data/dense-benchmark/realdenseface-dense-baseline-raw-only.json`.

### Matched three-view correction versus VGGTFace

I added the frozen topology-guarded three-view corrector plus local ratio warp to the same 466-point non-nasal alignment comparison. This correction uses three views (0/1/2); VGGTFace and UVFaceFusion use five. On the reused 11-subject RealDenseFace validation subset, the correction scored 5.733 mm whole mapped-point MAE, 4.854 mm nose-12 MAE, and 8.483% raw ratio MAPE. Against Face Studio, paired changes were -2.301 mm whole (95% CI [-2.881, -1.746], all 11 better), -2.140 mm nose ([-2.757, -1.555], all 11 better), and -6.468 percentage points ratio ([-9.139, -3.559], 10/11 better). Against VGGTFace, whole error improved by 3.095 mm (CI [-3.634, -2.547], all 11 better) and nose error by 3.104 mm ([-4.181, -2.033], 10/11 better). The raw ratio difference versus VGGTFace was +0.660 pp ([-3.462, +5.823], unresolved); UVFaceFusion had the lower raw ratio error point estimate by 0.419 pp. This is a substantial same-domain geometry gain under the declared registered-FLAME correspondence protocol, not independent raw-scan or population evidence. The corrector training and selection used the same dataset's separate 232-subject training split; the 11-person validation has prior project reuse. Reproduce with `python research/score_realdenseface_dense_baseline_transfer.py --raw-only`; updated output: `research-data/dense-benchmark/realdenseface-dense-baseline-raw-only.json`.

## VGGTFace training-only ratio calibration completed (26 Dec 2026)

The batch-one benchmark completed 229/232 labeled training meshes on its first
pass. Three missing identities (206, 207, 208) were rerun individually and
copied into the training output; the coverage audit then reported 232/232.
The calibrated scorer fit a median log-ratio multiplier on all 232 training
identities, froze it, and scored the same 11 previously reused RealDenseFace
validation identities. Mean results were Face Studio 8.033 mm whole mapped
point MAE / 6.994 mm nose-12 MAE / 8.654% calibrated ratio MAPE; UVFaceFusion
8.828 / 7.958 / 7.051%; VGGTFace 9.016 / 8.306 / 6.675%. VGGTFace therefore
has the best calibrated width/IOD ratio mean among these three, while retaining
worse aligned geometry and nose error than Face Studio. This is a ratio-only
advantage within the same registered-FLAME protocol, not evidence of superior
3D reconstruction on independent scans or natural phone photos. The 11-person
validation cohort was used earlier in this project. No production change was
made. Reproduce with `python research/score_realdenseface_dense_baseline_transfer.py`;
result: `research-data/dense-benchmark/realdenseface-dense-baseline-transfer.json`.

## Pixel3DMM dense-normal correction experiment

I ran the official Pixel3DMM UV and canonical-normal checkpoints on all 494 frozen two-view 512x512 crops: 232 RealDenseFace training subjects, 11 reused validation subjects, and four 3dMDLab subjects. The complete extraction manifest is `research-data/pixel3dmm-realdenseface-squarecrop-priors/manifest.json`; both predictors have 494 outputs. The checkpoint code is the authors' release and is used for research only.

The correction samples predicted canonical normals through predicted UV correspondence, then fits a rank-50 ridge map from the sampled two-view cues to registered scan vertex residuals. UV-distance bandwidth and ridge strength are selected using five-fold subject-held-out splits of the 232 training identities; validation identities are excluded from tuning. The selected settings are UV sigma 0.032 and ridge 10.

On the reused 11-subject validation set, this candidate reaches 5.066 mm whole-vertex MAE, 3.520 mm nose-12 MAE, and 9.163% ratio APE. It improves the raw Face Studio values (8.199 mm, 4.937 mm, and 11.490%) but loses to the earlier two-view dense-shape corrector (3.311 mm, 1.485 mm, and 5.516%). Paired subject bootstrap intervals for candidate minus dense-shape correction are +1.269 to +2.267 mm whole-vertex, +1.410 to +2.661 mm nose-12, and +1.889 to +5.587 percentage points ratio APE. The Pixel3DMM normal cue therefore does not improve the best in-domain method and is not integrated into production.

This is a development comparison on a validation cohort already reused in project research, so it is not an independent final estimate. The four 3dMDLab outputs are available for a transfer check, but this result alone is not evidence of cross-domain improvement. Reproduce using `python research/extract_pixel3dmm_dense_priors.py --kinds normals uv_map --splits train validation 3dmdlab` followed by `python research/score_pixel3dmm_normal_shape_correction.py`.

## Frozen Pixel3DMM normal cue transfer to 3dMDLab

I applied the RealDenseFace-only, CV-selected Pixel3DMM normal correction to two-view inputs for four independent 3dMDLab subjects, without tuning on 3dMDLab scans. The same outputs were compared to raw Face Studio and the existing two-view dense-shape correction. Each of eight registered scan captures was scored after seven non-nasal anchor alignment, with subject-level bootstrap intervals.

Pixel3DMM correction worsened mean nose-centered surface error versus raw Face Studio (9.526 vs 8.146 percent IWD; candidate-minus-baseline +1.380, subject-bootstrap 95% CI [+0.195,+2.138]) and face-region surface error (27.370 vs 20.977 percent IWD; +6.393, CI [+5.112,+7.233]). Mean ratio APE rose from 6.824% to 7.936% (delta +1.112 points; CI [-1.735,+4.526]). It also worsened face-region error versus the existing two-view dense-shape correction (27.370 vs 26.877; +0.493, CI [-0.953,+1.919]). It did slightly reduce nose error versus that correction (9.526 vs 10.201 percent IWD; -0.675, CI [-1.170,-0.039]), but remained worse than raw Face Studio on the absolute nose metric. The ratio comparison to the existing dense correction is inconclusive (7.936 vs 7.207%; delta +0.729 points, CI [-6.441,+5.922]).

This mixed four-subject result does not support deployment or a general accuracy claim: the correction regresses the raw baseline on the main surface metrics and is not consistently better than the established correction. The surface score is a custom sampled diagnostic rather than the official ITWMM ARMSE. Inputs, predictions, per-capture scores, and bootstrap evidence are in `research-data/3dmdlab-pixel3dmm-normal-correction-transfer.json`. Reproduce with `python research/transfer_pixel3dmm_normal_correction_3dmdlab.py`.

## Counterfactual utility predictability gate (24 December 2026)

The corrected five-photo replacement experiment was followed by an explicit
predictability audit, `research/evaluate_counterfactual_utility_predictability.py`.
It uses the 232/11 RealDenseFace identity split, five-fold grouped OOF training,
target-free candidate features, and a shuffled-label negative control. On the
locked validation fold, the full utility representation improved regional RMSE
by 0.152 mm (nose), 3.114 mm (mouth), and 2.122 mm (jaw), but worsened the eye
region by 1.712 mm. Candidate-level Spearman correlations were 0.672, 0.550,
0.709 and 0.645 for nose, eyes, mouth and jaw respectively. This supports
continuing regional utility learning for mouth/jaw while rejecting the current
representation for eye fusion; no regional head was enabled in production.
The complete report is `research-data/realdenseface-counterfactual-utility-predictability.json`.
An additional camera-pose/asymmetry feature control reduced, but did not remove,
the eye regression (−1.136 mm); it is also rejected for production use. A
target-free RGB eye-crop descriptor reduced it to −0.954 mm, while concatenating
camera and RGB features remained −0.992 mm. These are controlled negative
ablations, not production changes. Frozen DINOv2 ViT-B/14 eye crops were then
run over 2,387 unique views; the locked eye selection regressed by 1.386 mm,
while mouth/jaw improved by 1.056/1.213 mm. DINO is consequently rejected for
eye fusion and retained only as a reproducible analysis control. A direct
within-subject pairwise ranking objective using the same embeddings worsened
eye error by 1.592 mm (0/11 improved), so this loss change is rejected too.
## Latest regional visibility-blend experiment

The latest executable candidate uses target-free per-region visibility and
occlusion descriptors to rank the existing five-photo counterfactual meshes,
then blends the selected nose, mouth and jaw displacements with soft
anatomical masks. Eyes are held at the baseline after repeated failed eye
utility experiments. Radius and strength are selected on subject-disjoint OOF
training predictions only.

On the locked 11-subject RealDenseFace validation split, the detector-only
phone-ready candidate changed ratio MAPE from 7.1759% to 6.9601% (−0.2157 pp)
and whole corresponding-vertex error from 10.9373 to 9.7919 mm (−1.1454 mm).
Nose, eye, mouth and jaw regional errors changed 5.7144→5.3444,
2.5381→2.4788, 13.7850→11.1396 and 19.9139→17.1170 mm. The calibrated-rig
upper-bound version reaches 6.6747% ratio MAPE, but is not phone-ready. The
detector-only result passes the current in-domain joint-gain gate, but still
needs an independent phone-plus-scan cohort. Reproduction is
`python research/evaluate_regional_visibility_mesh_blend.py` and the complete
machine-readable artifact is
`research-data/realdenseface-regional-visibility-mesh-blend.json`.
### External Multiface transfer check

The detector-only utility models were trained on RealDenseFace and transferred
to Multiface with radius `0.5` IOD and strength `1.0` frozen. Ratio MAPE changed
8.947%→8.552% (−0.396 pp) on holdout, 10.060%→5.687% (−4.374 pp) on
expansion, 20.396%→21.978% (+1.582 pp) on fresh-v1, and 10.662%→9.054%
(−1.608 pp) on fresh-v2. Across all eight scored identities the paired mean
changed 12.516%→11.318% (−1.198 pp), with 5/8 improved. These are ratio-only
checks against input-exclusive triangulated landmark references, not registered
dense-scan surface validation; the small cohort and fresh-v1 regression prevent
a generalization claim. Reproduce with
`python research/evaluate_detector_regional_blend_multiface.py`; artifact:
`research-data/multiface-detector-regional-blend-transfer.json`.

### Uncertainty-aware selector control

An uncertainty-aware control replaced point-utility ranking with an ensemble
risk score (predicted error plus `k` times ExtraTrees member spread). `k=0.25`
was selected from RealDenseFace training-fold OOF predictions and then frozen.
It changed locked RealDenseFace validation ratio MAPE from 7.176% to 6.892%
(−0.284 pp) and whole error from 10.937 to 9.783 mm (−1.154 mm). On the same
eight Multiface identities, however, pooled ratio MAPE changed 12.516% to
12.004% (−0.512 pp), which is weaker than the point-ranking blend's −1.199 pp;
fresh-v1 still regressed (+3.216 pp). This is therefore a useful robustness
ablation, not a replacement or production change. Artifact:
`research-data/realdenseface-uncertainty-aware-visibility-blend.json`.
The cohort comparison is plotted in
`research-data/multiface-visibility-transfer-comparison.png`.

### Target-free OOD gate control

I also tested a global feature-cloud gate that falls back to the baseline when
a selected candidate is far from the RealDenseFace detector-feature cloud. The
threshold was selected from training-fold rows only. It gated both fresh-v1
identities, preventing their regression, but also gated all holdout and
expansion identities. External results were therefore 0.000 pp on holdout and
expansion, 0.000 pp on fresh-v1, and −1.608 pp on fresh-v2; it is inferior to
the point-ranking blend for overall accuracy and is rejected. Artifact:
`research-data/realdenseface-ood-gated-visibility-blend.json`.

### Direct ratio-error selector ablation

Because the product objective is ratio accuracy, I tested a selector trained
directly on each candidate's absolute ratio error rather than regional mesh
RMSE. It used the candidate's own reconstructed ratio plus target-free detector
features and grouped OOF training. The locked validation result regressed from
7.176% to 7.799% ratio MAPE. External transfer was also negative on holdout
(8.947%→9.892%), expansion (10.060%→11.202%) and fresh-v1
(20.396%→20.566%); fresh-v2 improved only 0.460 pp. This metric-aligned
formulation is rejected. Artifact:
`research-data/realdenseface-ratio-aware-counterfactual-selector.json`.

### Frozen ratio calibration after regional blending

The selected regional blend was followed by a single log-ratio offset fitted
only on the 232 RealDenseFace training identities (offset −0.014107). This is
a measurement-bias correction, not a new geometric model. It improved locked
RealDenseFace validation from 6.960% to 6.735% MAPE (−0.225 pp versus the
uncalibrated blend). Across the eight Multiface identities, pooled MAPE changed
11.317% to 10.458% (−0.859 pp); fresh-v1 still regressed, 21.978%→23.071%.
The calibration is therefore useful as a ratio readout component, but the novel
research contribution remains the regional counterfactual view utility and the
calibration must be reported separately. Artifact:
`research-data/realdenseface-calibrated-visibility-blend.json`.
An affine log-ratio calibration was tested in the same run; it was slightly
worse than the constant offset on validation (6.756% versus 6.735%) and on all
four external cohorts, so the constant offset is the only retained calibration.
