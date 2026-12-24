# Face reconstruction evaluation protocol

**Status:** research protocol for future evaluation. This document does not
claim that the current Face Studio model reconstructs the entire face or that
the metrics below have already been run across every region.

**Purpose:** measure whether a reconstructed face matches accessible 3D
reference geometry, with enough regional detail to expose errors such as a
poorly reconstructed nose. Ratios remain useful diagnostics, but they are not
the primary measure of whole-face shape.

**Evidence checked:** current Face Studio research files and the NoW, REALY,
and M3DFB evaluation literature. Dataset availability statements refer to the
current local research worktree and its audit, not to permanent public access.

## Scope and rules

1. Use a dataset for accuracy only when the subject has accessible 3D
   reference geometry paired with the exact image or images being evaluated.
2. Record what the reference actually is: physical scan, registered scan mesh,
   tracked reconstruction, or depth-derived surface. Do not call these
   interchangeable.
3. Compare the same subjects and input images for all methods. Split by
   subject, never by view.
4. Use neutral or expression-matched pairs for identity-shape evaluation.
   Expression mismatch is a separate experiment, not reconstruction error.
5. Freeze camera, crop, alignment, masking, landmark definitions, units, and
   aggregation before comparing methods.
6. Do not use aesthetic or population-average proportions as ground truth.
   Compare each prediction with that subject's own reference.
7. Keep the current ratio task distinct from a future whole-face
   reconstruction task. The current paper method predicts one
   alar-width/inner-eye-distance ratio from five photos and supervises four
   endpoints; a whole-face claim requires whole-face reference geometry and
   region-level scoring.

## Dataset eligibility

### Eligible 3D reference data already present

| Dataset | Reference type and local evidence | Use and limitation |
|---|---|---|
| **AST-Face** | 98 registered neutral reference meshes are staged locally. The frozen five-render detector cache has complete inputs for 97 subjects; subject 90 lacks a usable detection at +60°. Separate controlled RGB covers a smaller subset. | Main controlled registered-mesh cohort. Label the 98 reference count and 97 five-view usable count separately. It is not an independent scanner or ordinary-phone cohort. The local research release is marked CC BY-NC-ND 4.0; do not redistribute its assets or derived checkpoints. |
| **RealDenseFace-Ava256** | Registered FLAME 3D face meshes and camera metadata are available in the local train/validation assets. | Keep its validation split disjoint from training. Current exact-frame validation overlap is small (11 subjects); report it as a small registered-mesh validation cohort, not a large independent scan study. |
| **3dMDLab_real** | Local package has 3D scan/reference OBJ meshes, paired images, and annotations for four people (eight image/scan conditions). | Independent external geometry check; too small to establish population generalization. Preserve expression pairing. |
| **4DMaja** | Local package has a neutral DI4D scan OBJ and paired frames. | Independent-scan case study for one identity. Report separately; it is not a population benchmark, and the phone/video frames include expression and capture differences. |
| **Stirling public example** | Local package includes a Di3D scan and images. | Independent-scan case study for one identity. Two image sets share the same scan and person, so count one subject, not two independent people. The scan landmarks are approximate and have a wide sensitivity interval. |
| **Pixel-Face public sample** | Local public sample has a structured-light scan reference and three synchronized real RGB views. | One-subject sanity check only; not enough for a general accuracy claim. |

### Separate 3D-reference cohort

| Dataset | Reference type | Rule |
|---|---|---|
| **Multiface** | Locally available tracked 3D meshes and calibrated cameras. The current ratio pilot also triangulates annotations from held-out cameras; it has no separate hardware scan or second-rater scan annotation. | It qualifies as a tracked 3D reference experiment, not an independent scan cohort. Report its results separately from physical-scan cohorts and disclose the reference construction. |

### Exclude from primary scan-ground-truth accuracy

- **Pan Shot:** paired phone photographs and Kinect RGB/range references are
  locally available, but the documented reference uses nominal Kinect
  intrinsics and approximate marks with material uncertainty. Keep it out of
  the primary 3D scan-ground-truth table. It may be reported separately as a
  depth-reference stress test, explicitly labeled approximate.
- **NoW validation, FaceScape, H3DS, UEA, and other agreement/token-gated
  candidates:** do not include until the required archives and use permission
  are available locally. A public project page is not proof that the data are
  accessible for this run.
- **Photo-only references and rendered categories:** do not score geometric
  accuracy from photos, nose/eye type labels, or qualitative examples alone.

The dataset audit is in
[`EXTERNAL_DATASET_AUDIT.md`](EXTERNAL_DATASET_AUDIT.md); current ratio and
scan-reference experiments are in
[`EXTERNAL_RATIO_VALIDATION.md`](EXTERNAL_RATIO_VALIDATION.md).

## Metrics to report

## Frozen protocol choices for the next evaluation

The following choices are the recommended primary protocol, selected after
checking NoW, REALY, and M3DFB. Freeze them before producing model-comparison
tables. If a dataset cannot support a choice, mark that metric unavailable for
that dataset; do not quietly substitute a different rule. Any change after
looking at model results must be documented and shown as a sensitivity analysis.

| Protocol item | Primary choice | Sensitivity / limitation |
|---|---|---|
| Main cohort | AST-Face, 97 subjects with registered neutral reference meshes, using the already paired five-view render inputs where those are the evaluated inputs | This is a controlled registered-mesh cohort, not an independent physical-scan or ordinary-phone cohort. Keep all scan case studies separate. |
| Scan coordinate frame | Use the dataset's provided camera-to-reference registration only when its transform and units are documented and available for every compared method | Otherwise use the landmark-only rigid alignment below. Do not estimate each method's own scale in the metric track. |
| Landmark alignment | One global rigid Kabsch alignment, using the NoW seven-point convention: inner and outer corners of both eyes, one point below the nose, and both mouth corners; publish the point-to-point semantic mapping | NoW's subsequent scan-to-mesh refinement is a separate sensitivity result, not the primary, because M3DFB shows ICP choices can alter method rankings. Alignment landmarks are reported separately from held-out landmark errors. |
| Scale | Preserve scale for a metric-mm track only when prediction and reference share calibrated metric units. Otherwise evaluate a separately named one-global-similarity-aligned shape track | Never mix mm and scale-normalized rows or use per-region scale. |
| Face crop | Score the visible facial skin surface from the anatomical hairline to the soft-tissue menton, including nose, eyes, cheeks, and mouth; exclude hair, ears, neck, shoulders, eyeballs, and oral/nasal cavity interiors | For datasets lacking compatible semantic masks, two annotators mark boundaries on reference scans before predictions are scored; resolve disagreements by consensus and retain both original masks. Record the excluded area. |
| Surface comparison | Area-uniform sampling of 100,000 points per surface, deterministic published seed, exact nearest point on the other triangle mesh; compute both directions | Check 25k/50k/100k on a fixed pilot subset. If the symmetric mean changes by more than 1% between 50k and 100k, increase the frozen count to 200k for every subject and method. |
| Region masks | Primary cross-dataset regions: nose, mouth, forehead, and cheeks using REALY-compatible semantic definitions. Keep left/right cheek separate if the source mask permits | Periocular, jaw/chin, bridge, tip, and alar subregions are secondary until written boundaries are consistently annotated across the cohort. No region-specific alignment. |
| Landmark score | Shared 3D semantic subset: inner/outer eye corners, bilateral alare, bilateral mouth corners, nasion, pronasale, subnasale, and menton; report mm and NME | Use the 68-point set only when the dataset truly supplies matching 3D semantics; do not imply all 68 points were directly scanned when they were model-fitted. NME denominator is reference face-mask 3D bounding-box diagonal. |
| Nose dimensions | Report width (alare–alare), length (nasion–pronasale), height (nasion–subnasale), and tip projection (pronasale to a prespecified facial plane through nasion and bilateral alare) separately | Publish exact 3D point construction and a diagram. Nose length is not interchangeable with nasal height or projection. |
| Ratios | Supporting diagnostics: alar width / inner-canthal distance (legacy Face Studio ratio), alar width / nasal height, and tip projection / nose length; add face ratios only where shared landmarks exist | Report ratio-unit MAE, signed bias, and MAPE; do not use ratios as a substitute for surface error. The projection plane and landmarks must be frozen before annotation. |
| Annotation uncertainty | Two blinded raters independently annotate manual landmarks/masks; repeat a random 20% after at least one week. Report per-point disagreement, ICC(2,1) absolute-agreement for dimensions, and Bland–Altman bias/limits for dimensions | Keep rater marks and consensus rule. Do not score a point as exact ground truth when its location is ambiguous on the scan. |

The seven-point set follows the NoW alignment convention. The M3DFB results
motivate using landmark-only rigid alignment as the primary and treating ICP
as a sensitivity track: their analysis reports that ICP-based estimation can
change the ordering of leading methods. REALY supports fixed semantic region
masks and regional nose/mouth/forehead/cheek reporting. These choices are a
reproducible project protocol, not a universal standard mandated by the field.

For manual face-mask boundaries, annotators work on the reference scan without
seeing predictions. Mark the facial perimeter at the visible hairline, both
preauricular cheek edges, and the soft-tissue menton; remove ears, hair, neck,
eyeballs, and internal mouth/nose surfaces. Mark nose as the external nose
surface from nasion/root to subnasale and alar outer edges; mouth as the
perioral skin/lip surface, excluding the oral cavity; forehead from hairline
to brow; cheeks from the lateral nose/mouth boundary to the preauricular edge
and from infraorbital boundary to jaw boundary. Store masks on the reference
mesh, the written boundary rules, both raters' versions, and the consensus
mask. Where a dataset already supplies a compatible mask (REALY), preserve
that official mask and do not redraw it to improve a result.

### Paper-level hierarchy

Use a metric panel rather than collapsing detailed geometry into one ratio:

1. **Primary geometry endpoint:** full-face surface distance, with the exact
   alignment and scale track stated below.
2. **Required local endpoints:** the same surface metric by facial region,
   especially the nose, plus the 3D landmark and direct-dimension errors.
3. **Supporting endpoints:** ratios and multi-view reprojection consistency.
4. **Optional appearance endpoint:** only if the paper claims texture or
   rendered appearance quality.

The main hypothesis and statistical comparison must name one primary endpoint
before scoring. Do not choose the primary metric after seeing which metric
makes a preferred model look best.

### 1. Primary: 3D surface error

Given a predicted mesh \(P\) and reference surface \(G\), sample each surface
uniformly by area and compute point-to-surface distances in millimeters:

\[
d_{G\to P}(g)=\min_{p\in P}\|g-p\|_2,\qquad
d_{P\to G}(p)=\min_{g\in G}\|p-g\|_2.
\]

Report both directions and their mean as the symmetric surface error. This
reduces the risk that a prediction with missing geometry or excess geometry
looks good in only one direction. For each direction and their symmetric
summary, report:

- mean distance in mm;
- median distance in mm;
- 90th-percentile distance in mm;
- valid surface coverage and any excluded regions/vertices.

Use a consistent facial mask to remove hair, shoulders, background, and invalid
scan regions. If meshes have compatible topology or dense semantic
correspondence, report corresponding-vertex error as an additional metric.
Do not silently mix correspondence-based error with nearest-surface error.

**Recommended subject-level primary value:** the arithmetic mean of the two
area-weighted directed mean point-to-surface distances. Compute one value per
person, then macro-average across people so a person with more frames or a
denser scan does not receive more weight. Also report the two directed means,
the subject-level median, and subject-level P90. The primary endpoint is the
macro-mean in millimeters only when both the reference and prediction retain a
valid metric scale. Otherwise use a separately named scale-normalized shape
track and do not label it millimeters.

**Alignment and scale are fixed as in the protocol table above.** The primary
transform is one global rigid transform from the NoW seven-point convention,
unless documented dataset calibration supplies a shared transform. Rotation
and translation only are allowed for metric scores. The separate shape-only
track allows one global similarity scale. Keep the same face region and
transform for every method; never align regions independently. Any
scan-to-mesh refinement or non-rigid correspondence method is a separate
sensitivity column and must preserve the raw prediction.

Why: NoW reports scan-to-mesh distance after landmark initialization and rigid
alignment. REALY adds region-aware alignment and bidirectional correspondence
for local shape evaluation. M3DFB shows that choices of ICP, correspondence,
and alignment can change estimated error and even method ranking; therefore
the full protocol must accompany every number.

### 2. Regional 3D surface error

Use the same aligned prediction and reference as the whole-face score, then
apply fixed semantic masks. Report the same mean, median, and P90 distances
for:

- nose bridge/root;
- nose tip and alar region (separately where the scan mask supports it);
- left and right eye/periorbital regions;
- mouth/perioral region;
- left and right cheek;
- forehead/brow region;
- jaw/chin/face contour.

REALY's established core regions are nose, mouth, forehead, and cheek. Add
eyes and jaw for this project because the user's failure examples include
eye shapes and overall contour. If region annotations are not available,
create and freeze them on the reference scan before scoring predictions.

For a defensible cross-dataset table, use REALY-style masks for nose, mouth,
forehead, and cheek where the dataset supplies compatible masks. Add separate
periocular and jaw/chin masks only after a scan annotator freezes a written
boundary definition and checks it on every included dataset. Keep nose bridge,
tip, and alar subregions as exploratory sub-scores unless their boundaries can
be annotated consistently. Never draw region boundaries by looking at a
method's predicted mesh.

### 3. 3D landmark position error

Define a documented semantic landmark set on the reference and prediction.
At minimum include bilateral inner/outer eye corners, alare, mouth corners,
nasion, pronasale, subnasale, chin, and selected face-contour points. Do not
substitute a detector's convenient point for a different anatomical definition
(for example, alar crest is not automatically the same as alare).

For each subject and landmark, report Euclidean 3D error in mm. Summarize mean,
median, P90, signed coordinate bias, and per-region values. Also report a
normalized mean error (NME) for cross-size comparisons:

\[
\mathrm{NME}=\frac{1}{K}\sum_{k=1}^{K}
\frac{\|\hat{x}_k-x_k\|_2}{s},
\]

where \(s\) is a prespecified facial scale, preferably face diagonal for
multi-pose evaluation. For frontal-only comparisons, inter-ocular distance
may be shown as a secondary normalization; it becomes unstable in profile.
Always report mm error alongside NME when the reference is metric.

Use two independent blinded annotators for manually marked landmarks where
possible. Report inter-rater disagreement or a reference interval; do not
pretend uncertain scan marks are exact truth.

For cross-dataset reporting, use the shared semantic subset fixed in the
protocol table and include only points with the same anatomical definition in
every row. Keep a larger dataset-specific landmark set in an appendix. Use
the NoW seven-point convention for primary rigid alignment. Report alignment
landmark errors separately and provide the held-out landmark summary so the
alignment anchors do not stand in for independent evaluation.

Use the 3D facial-mask bounding-box diagonal as the primary NME denominator
for pose-varied data. Report millimeters as well. Do not use interocular
distance as the only normalization because it collapses in profile views.
Add a cumulative error distribution (CED) or accuracy-at-threshold curve for
the landmark errors; report AUC over a prespecified NME range and a failure
rate at a prespecified threshold only if that threshold is declared before
scoring.

### 4. Direct anatomical dimension error

Compare each predicted distance with the corresponding distance on the 3D
reference, in mm. Report signed bias, MAE, and RMSE by dimension. Keep each
component separate so an apparently good ratio cannot result from two errors
cancelling each other.

Core dimensions:

- nose width (bilateral alare);
- nasal height (nasion to subnasale);
- nose length (nasion to pronasale; document the chosen definition);
- nasal tip projection (define the profile reference plane and tip endpoint);
- intercanthal distance;
- each eye fissure width;
- mouth width;
- bizygomatic face width and morphological face height.

Only report metric-mm claims for datasets with trustworthy units and scale.
For scale-unknown outputs, use a stated normalized dimension and keep it
separate from metric measures.

For manual reference dimensions, use two blinded raters and repeat a subset
after a washout. Record their individual marks, consensus rule, and
within-/between-rater error. Report each predicted component's signed bias,
MAE, and RMSE; keep nose width and eye spacing separate even when their ratio
is the headline legacy task.

### 5. Ratio error (supporting measure)

Freeze anatomical endpoints before running predictions. For each ratio,
report reference and prediction distributions, signed ratio bias, MAE in ratio
units, and MAPE when the reference denominator is safely away from zero.
Report subject-level confidence intervals. Ratios describe proportions, not
whole-surface fidelity.

Candidate ratios when the reference supports all required points:

**Whole face**

- bizygomatic face width / morphological face height (nasion to menton);
- intercanthal distance / face width;
- eye fissure width / intercanthal distance;
- mouth width / face width.

**Nose**

- alar width / intercanthal distance (current Face Studio target family);
- alar width / nasal height (nasal index);
- nasal tip projection / nose length (Goode-style projection ratio).

Nose length / midface height may be reported as an additional descriptive
proportion, but keep it outside the core list unless the dataset protocol
defines the midface endpoints. These are candidate measurements, not universal
ideal values.

For the current Face Studio target, keep the pre-existing reference
definition unchanged when reproducing prior results. If adding a new ratio,
create its reference labels independently and freeze the endpoints before
evaluating predictions. Report MAPE together with ratio-unit MAE and signed
bias; MAPE alone hides systematic over/underestimation and can be unstable for
small denominators.

### 6. Multi-view projection consistency (secondary)

When camera calibration is available, project the predicted 3D landmarks or
surface into each original input view. Report landmark reprojection error in
pixels and a face-size-normalized version, plus silhouette/contour distance
where reference contours are available. This tests whether one 3D result
explains the input views consistently. It is not a replacement for comparison
with an independent 3D reference: a wrong shape can still reproject well after
camera or pose adjustment.

Freeze cameras from calibration or the dataset metadata. Do not optimize
camera pose separately for each prediction unless that is an explicitly
separate reconstruction track. Report per-view and per-subject errors, with
the five-view mean and P90; do not count each view as an independent person.
For silhouettes, state the mask source and report both intersection-over-union
and a boundary-distance measure, since IoU can overlook local contour defects.

### 7. Surface-normal error (local shape detail)

Where reliable surface correspondences exist, compare unit normals at the
matched surface points and report the mean and median angular difference in
degrees, by region. Use this only as a secondary geometry metric: normal error
can detect a wrong local direction or curvature even when point distances are
small, but it depends on mesh resolution, smoothing, and correspondence. Freeze
the normal-estimation neighborhood and smoothing settings. Do not compare
normals across unregistered or differently smoothed meshes without stating
those differences.

### 8. Appearance (separate from geometry)

If texture or rendered appearance matters, score it separately after a frozen
rendering and color protocol. Do not use image similarity alone to claim 3D
shape accuracy. Lighting, albedo, camera, and expression can change image
metrics without changing geometry.

## Statistical and comparison protocol

- Keep all images and views from one person in a single split.
- Compare methods on identical subjects, frames, scan references, masks, and
  endpoint definitions. Report completion/failure coverage with scores.
- Bootstrap subjects, not views. For repeated frames or scans from one person,
  resample the person as the cluster.
- Report per-dataset results separately; do not pool studio, rendered, Kinect,
  and independent-scan cohorts into one headline number.
- Provide subject-level paired differences and 95% bootstrap intervals for
  model comparisons.
- Report reference uncertainty (annotator disagreement, scan resolution,
  registration uncertainty, and view/expression mismatch) beside the metric.
- Keep a color error map and representative overlays for the worst and median
  subjects, selected using the frozen metric rather than visual preference.
- Preserve the raw prediction and the aligned copy. Alignment must never
  overwrite model output.

Use a paired subject bootstrap for method differences. For datasets with fewer
than about 20 independent people, present subject-level results and annotation
sensitivity ranges as pilot evidence; do not imply that a narrow bootstrap
interval establishes population-level generalization. Multiple views, frames,
expressions, or two photo sets of one identity stay clustered under that one
person.

## Recommended dataset roles under current access

No currently accessible dataset in the local audit is both a large cohort of
ordinary phone photographs and a paired, independent high-resolution 3D scan
cohort. Therefore the paper must name its scope precisely:

- **Controlled registered-mesh benchmark:** AST-Face has 98 registered neutral
  reference meshes, with 97 complete cached five-view detector inputs (subject
  90 is missing a usable +60° detection). Its five-view inputs are rendered
  from registered meshes. Use it for controlled method development and
  registered-mesh evaluation, not as proof of generalization to casual phone
  photos or as an independent scanner benchmark.
- **Small registered-mesh validation:** RealDenseFace-Ava256 has a small exact
  validation intersection (11 subjects); report separately.
- **Independent physical-scan cases:** 3dMDLab_real (four people), 4DMaja
  (one), Stirling (one person across two photo sets), and Pixel-Face (one
  public sample) are valuable checks but too small to be pooled into a claim
  of broad population accuracy. Report each dataset separately and count
  unique people, not image sets.
- **Tracked-reference cohort:** Multiface is useful as a separately labeled
  tracked-mesh/held-out-camera evaluation, not as independent hardware-scan
  evidence.
- **Pan Shot:** keep out of the primary scan-ground-truth table because the
  current reference uses approximate Kinect calibration and uncertain marks.
  Its depth-based sensitivity results may be shown only in a clearly labeled
  secondary stress-test section.

For a paper claiming whole-face reconstruction accuracy beyond controlled
meshes, collect or obtain a larger, subject-disjoint cohort of paired images
and independent 3D scans, with matched neutral expression and blinded scan
annotations. If access stays unchanged, restrict the claim to the controlled
registered-mesh benchmark plus explicitly exploratory scan case studies.

## Recommended reporting table

| Dataset/reference type | Unique subjects | Metric scale? | Full-face symmetric mean (mm or normalized units) | Subject median / P90 | Nose region mean / P90 | Eye region mean / P90 | Landmark NME / MAE (mm) | Nose-width MAE / eye-spacing MAE (mm) | Ratio MAE / MAPE | Complete coverage |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fill after scoring | | | | | | | | | | |

Add one row per dataset and one method column or method-specific table. Label
registered-mesh, tracked-mesh, and physical-scan results separately.

Put normal-angle and multi-view reprojection scores in a companion table to
avoid an unreadable headline table. Publish per-subject results and error-map
examples as supplementary material.

## What current Face Studio results do and do not establish

The current research benchmark's headline comparison is a scalar
alar-width/inner-eye-distance ratio read from four endpoints. It establishes
accuracy only for that ratio and reference protocol. The local dense-model
experiments also include surface diagnostics, but some are explicitly small
or exploratory and must not be presented as a validated whole-face result.
Use this protocol to design a new whole-face evaluation; do not retroactively
rename existing MAPE results as full-face accuracy.

Existing project evidence:

- [`PAPER_METHOD.md`](PAPER_METHOD.md) — current four-endpoint ratio task and
  its experimental protocol;
- [`DENSE_FACE_BENCHMARK.md`](DENSE_FACE_BENCHMARK.md) — mesh baselines,
  ratio readout, and exploratory surface diagnostics;
- [`EXTERNAL_DATASET_AUDIT.md`](EXTERNAL_DATASET_AUDIT.md) — dataset access and
  3D-reference audit;
- [`EXTERNAL_RATIO_VALIDATION.md`](EXTERNAL_RATIO_VALIDATION.md) — current
  external reference types and uncertainty.

## Literature

- NoW Challenge: single-image 3D face reconstruction, landmark-initialized
  rigid alignment, and scan-to-mesh evaluation. <https://now.is.tue.mpg.de/>
- Chai et al., **REALY: Rethinking the Evaluation of 3D Face Reconstruction**,
  ECCV 2022: region-aware, bidirectional geometry evaluation over nose, mouth,
  forehead, and cheek. <https://arxiv.org/abs/2203.09729>
- Sariyanidi et al., **3D Face Reconstruction Error Decomposed: A Modular
  Benchmark for Fair and Fast Method Evaluation**, 2025: evaluates alignment
  and correspondence choices and their effect on geometric error.
  <https://arxiv.org/abs/2505.18025>
- Sariyanidi et al., **Meta-evaluation for 3D Face Reconstruction via
  Synthetic Data**, 2023: tests whether estimated geometric metrics reflect
  known true errors. <https://pmc.ncbi.nlm.nih.gov/articles/PMC11086654/>
