# Face Studio mesh and measurement research plan

## Research question

Can Face Studio reconstruct a 3D facial mesh from the available views and report facial measurements from that same mesh, with better nose geometry and ratio accuracy than matched reconstruction baselines?

The output is explicitly two things:

1. A 3D mesh (vertex positions and triangle connectivity, with texture/UV data in the application model).
2. Ratios and dimensions calculated from that mesh, with the measurement definitions and units recorded.

The ratio is one targeted diagnostic. It is not a substitute for 3D surface or component accuracy. A model can match nose width divided by inner-eye distance while reconstructing nose length, nasal projection, cheeks, jaw, or the rest of the face poorly.

## Primary evaluation design

Use only datasets with accessible registered 3D scan ground truth for external geometry claims. Keep each person in only one split. Feed every method the exact same source images, preserve hashes, and keep scan meshes out of reconstruction and fitting. Report dataset identity, accessible-file provenance, exclusions, alignment, scale normalization, region masks, and independent-subject counts.

Report image-derived and scan-derived measures separately. Do not select a correction on an external test set. Any learned calibration or geometric correction must be selected using subject-held-out training folds, then frozen for validation/test transfer.

## Metric set

### Mesh geometry (primary)

- Whole-face symmetric surface distance: sample equal numbers of points uniformly from prediction and scan triangles, then report symmetric mean, median, and 90th percentile point-to-surface distance. State whether the alignment preserves scale and whether any ICP is used.
- Region surface distances: report nose, midface, and lower face separately with masks fixed before test evaluation. The current 3dMDLab 2-IWD nasal mask is a custom diagnostic, not the official ITWMM evaluator.
- Corresponding-vertex error: use only where mesh topology and vertex correspondence are valid, as with registered 468-point AST-Face data. Normalize in physical units and keep this separate from scan surface metrics.

### Nose construction and dimensions (secondary, predeclared)

- Alar width: 3D distance between left and right alar landmarks.
- Nose length: 3D distance from nasion/bridge root to pronasale.
- Nasal height: 3D distance from nasion to subnasale.
- Tip projection: signed distance of pronasale from a fixed eye-plane reference. Define eye plane from scan eye landmarks and use the same convention for all predictions.
- Nose-width ratio: alar width / inner-canthal distance. Report absolute ratio error and percentage error (MAPE); provide the raw ratio alongside the error.

For each dimension, report MAE and median absolute error in millimeters where scan units are calibrated, plus normalized error as percent of inner-canthal distance. Report subject-level paired differences and confidence intervals. Avoid aggregating several ratios into one opaque score.

### Reliability and coverage

- Detection/reconstruction success rate and exact reasons for failures.
- Per-view pose and image-quality coverage; report missing-view behavior.
- Subject-level confidence intervals, with the person (not each photo or expression) as the independent resampling unit.

## Current evidence snapshot

### RealDenseFace-Ava256

The dataset has registered meshes and is accessible locally for the current research run. It supports controlled identity-held-out comparisons but does not by itself establish generalization to casual phone images or independent physical scanners.

- Five-view ratio calibration selected on the training subjects reached 6.62% training CV MAPE but 8.70% on the held-out validation intersection. It did not beat UVFaceFusion (7.82%). This is evidence against assuming that lower cross-validation error transfers.
- The best existing AST-Face mesh correction reduced Face Studio's held-out nose-group error, but ratio-specific model selection did not beat UVFaceFusion ratio accuracy. Do not label the correction a general state-of-the-art model.

### Robust aggregation of overlapping photo subsets

I checked whether fusing the median of five reconstructions that each omit one
photo could reduce sensitivity to a bad view. On AST-Face, this reduced raw
ratio MAPE only from 14.214% to 14.040% (paired change -0.174 pp, 95% CI
[-0.239, -0.113]). After fold-local calibration, the four-subset median was
3.736% versus 3.701% for calibrated five-view fusion (change +0.035 pp, CI
[-0.040, +0.110]). On the Pan Shot cohort, the uncalibrated median was
15.160% versus 15.147% for five-view fusion (change +0.013 pp, CI
[-0.025, +0.053]); on low-resolution MultiFace it changed 4.426% to 4.488%
(+0.062 pp, CI [-0.223, +0.390]). The small AST-only gain does not transfer.
Do not replace five-view fusion with this median as an accuracy improvement.
The full cohort table and view-subset rows are in
`research-data/view-subset-study.json`; runner `research/score_view_subsets.py`.

### iBUG 3dMDLab real scan pilot

Four independent subjects, eight expression-specific scan references. The scan is not used to reconstruct Face Studio or fit corrections. All methods use the same frozen image inputs where available.

- Scan-defined alar-width / inner-canthal-width ratio MAPE: Face Studio 6.82%, frozen RealDenseFace component-ratio transfer 5.63%, UVFaceFusion 9.20%, VGGTFace 71.74%. The four-subject intervals are wide; this is a pilot point-estimate improvement, not a confirmed win.
- Custom nose-region symmetric sampled surface error (% IWD): Face Studio 8.15%, component-warped Face Studio 8.15%, UVFaceFusion 7.48%, VGGTFace 26.07%. Face Studio is worse than UVFaceFusion here. A ratio warp did not measurably improve surface error.
- New scan-masked central-face symmetric surface diagnostic (% IWD): Face Studio 21.01%, component-warped Face Studio 21.01%, UVFaceFusion 18.02%, VGGTFace 44.99%. Face Studio minus UVFaceFusion is +2.99 %IWD (subject-bootstrap 95% interval [+1.83, +4.17]). This is a custom convex-hull face mask and scale-normalized shape result, not an official score or metric-mm result; it favors UVFaceFusion in this four-subject pilot.
- A whole-shape correction trained only on 96 AST-Face subjects reduced the 3dMDLab ratio MAPE to 3.66% (3.20% with the AST-selected nasal blend), but made the nose surface error 12.99% IWD and central-face error 28.06% IWD, both worse than raw Face Studio (8.15%, 21.01%) and UVFaceFusion (7.48%, 18.02%). This is a clear negative transfer result: ratio gain without mesh gain. The correction must not be selected by the ratio alone.
- Added sparse nasal diagnostics use Face Studio indices 168 (bridge root), 4 (anterior/pronasale tip), and 2 (subnasale), compared to LSFM 68-point scan marks 27, 30, and 33. Face Studio's internal nose-length definition also uses 168 to 4. This is a defensible semantic mapping to investigate, but the scan-to-mesh mapping is not yet validated against dense ground-truth correspondence or an established nose landmark protocol. Treat all three diagnostic results as exploratory, not paper-grade conclusions.
- Current exploratory mean absolute errors (% IWD): Face Studio nose length 46.13, nasal height 12.03, tip projection 22.00; UVFaceFusion 56.22, 28.02, and 30.82, respectively; VGGTFace 34.30, 29.30, and 18.06. These surprising magnitudes and the four-subject sample make correspondence/protocol validation a prerequisite to interpreting rankings.

The machine-readable experiment writes both predicted meshes in the Face Studio mesh output artifact and their measurement values/ratios alongside the comparison results. Main artifacts: `research-data/3dmdlab-face-studio-meshes.json`, `research-data/3dmdlab-face-studio-landmarks.json`, and `research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json` (local research data may be ignored by Git).

The production app also exposes both user outputs from the same reconstructed model: `faceMeshPly` exports vertex positions and triangles as a PLY file, and `faceMeasurementsJson` exports the measurements/ratios and units as JSON. The Studio presents these as two download actions, so the mesh and the ratios are both available but are not packaged as one combined file. The metrics currently include alar width / inner-eye distance, mouth width / nose width, eye width / inner-eye distance, facial thirds, lower-face split, profile angles, and Goode ratio; mesh-derived absolute measurements are listed separately where defined.

### Nasal-weighted multi-view reprojection ablation (23 Dec 2026)

I tested whether giving nasal vertices greater weight in calibrated dense multi-view reprojection improves the reconstructed nose. A fixed 12-vertex nasal seed set was expanded by four topology rings to define a smooth nasal mask. The training-only sweep evaluated 48 combinations of prior strength, mesh smoothness, and nasal observation weight using 232 registered RealDenseFace-Ava256 training subjects. It selected one setting by an equal-weight geometric mean of five errors: whole-face vertex error, 12-point nose error, width/IWD ratio APE, nose-length APE, and nasal-height APE. The 11 official validation subjects were not used for selection.

The selected setting used **zero extra nasal weight** (prior strength 100, smoothness 0). Thus the nasal-weighting hypothesis was rejected by this sweep. The selected general multi-view fit scored 5.601 mm whole-face and 3.115 mm 12-point nose error, versus raw Face Studio at 5.679 mm and 3.250 mm. Paired 95% subject-bootstrap intervals were [−0.125, −0.027] mm and [−0.235, −0.039] mm, respectively. Width/IWD MAPE fell from 7.18% to 5.94%, but its paired interval crossed zero (−1.24 pp, [−4.27, +1.77]). Nose-length APE worsened by 0.69 pp ([+0.18, +1.17]); nasal-height APE improved by 0.61 pp ([−1.19, −0.08]). It is therefore a mixed geometry/measurement result, not a joint win. Against mapped UVFaceFusion, the selected fit was better on whole and 12-point nose vertex error and width ratio in this cohort; nose-length error was also lower, while the nasal-height interval crossed zero. These are corresponding-vertex, fixed-anchor results and must not be compared numerically with the earlier local-frame error table.

The inference-time fit uses five calibrated views and image-derived UV correspondences; scan geometry is used only for training-split hyperparameter selection and evaluation. This does not establish performance on casual phone capture or a larger independent scan cohort. Reproduce with `research/experiment_realdenseface_nasal_weighted_reprojection.py`; all 48 training summaries, per-subject validation metrics, bootstrap intervals, and PLY outputs are in `research-data/realdenseface-nasal-weighted-reprojection.json` and `research-data/realdenseface-nasal-weighted-reprojection-meshes/`.

## Improvement plan

1. **Validate nose correspondences.** On all accessible annotated scan images, freeze and audit the 2D projection of candidate mesh landmarks against scan landmark marks. Confirm definitions for nasion, pronasale, subnasale, alar points, and eye plane from dataset documentation or an established protocol. Prefer dense scan-surface distances over sparse landmark-transfer assumptions. Keep labels fixed before comparing methods.
2. **Broaden eligible scan data.** Confirm download and use terms and actual archive access for NoW, UEA 3D Faces, and Florence. Record gate/DUA status; do not call a dataset accessible until the scan files are acquired and checked. Do not use datasets without 3D scan ground truth for external geometry accuracy claims.
3. **Run matched multi-view comparisons.** Use same images for Face Studio, UVFaceFusion, VGGTFace, and other reproducible metric-mesh methods. Evaluate scan alignment with a predeclared landmark set and preserve scale for physical dimensions when the dataset coordinate frame supports it. Report failures for all methods.
4. **Improve multi-view evidence use.** Test view-quality weighting, robust outlier rejection, and explicit nasal-region shape correction. Select settings only in subject-disjoint training folds. Keep ratio-only calibration separate from mesh-changing corrections.
5. **Require multi-objective wins.** A proposed method should lower scan surface error and improve the nose construction measures without creating a large regression elsewhere. Report all metrics even if only a subset improves. Compare paired subject deltas and uncertainty, not only a point estimate.
6. **Paper readiness gate.** Lock primary dataset, splits, alignment, mask boundaries, point definitions, normalization, missing-data policy, and statistical analysis before final test evaluation. Include a matched baseline table and limitations. Do not claim universal superiority from a small pilot or an incompatible published metric.

## Research status

Current results establish that Face Studio can output a mesh and measurements together. They do not establish that its nose or whole-face mesh beats the strongest matched baseline. The next decisive work is correspondence validation and a larger scan-ground-truth test cohort, followed by training-only multi-view/region-aware improvement experiments.

## Literature update and improvement findings (2026-12-22)

### Recent methods checked for a stronger matched baseline

- **MOCHI (CVPR 2026)** is a relevant dense multi-view face-mesh method. Its official implementation and pretrained checkpoints are published. The local audit found no FLAME 2023 asset, no checkpoint-compatible data bundle, and no verified calibrated camera parameters for the current rendered views; the project pipeline is built around its own dataset loaders rather than a ready standalone inference command. Its FaMoS data are gated by registration and license terms. So MOCHI is not currently a reproducible matched baseline here; claiming a score would be unsupported. Revisit only if the required licensed model, weights, and camera calibration become available. [Paper](https://arxiv.org/abs/2605.01450) · [official code and checkpoint instructions](https://github.com/filby89/mochi).
- **SHELLS (SIGGRAPH 2026)** reports dense 18k-vertex mesh reconstruction from time-synchronized calibrated camera views, using a coarse mesh to guide layered surface sampling. The project page reports 0.08-second inference and improved registration errors against its stated baselines. The public GitHub repository found in this search is only the project website source; no runnable implementation or checkpoint was located. Its calibrated multi-camera capture setup is also unlike the current five independent rendered/phone-style views. Treat the paper as a method lead, not an evaluated competitor. [Project and reported setup](https://syntec-research.github.io/SHELLS/) · [paper](https://arxiv.org/abs/2605.31283) · [public repository scope](https://github.com/syntec-research/SHELLS).
- **NoW** remains a useful single-image benchmark reference: it reports scan-to-mesh distance after landmark-initialized rigid alignment and subsequent scan-to-mesh alignment, with separate scale-invariant and metric leaderboards. NoW test scans are not public, and this protocol is not interchangeable with our custom 3dMDLab surface masks or AST-Face corresponding-vertex score. [Official benchmark protocol](https://now.is.tue.mpg.de/).
- **REALY** provides a real-scan, region-aware protocol and scan set, but local availability/license/access must be confirmed before treating it as a usable test cohort. Its regionwise shape evaluation is relevant to the nose complaint. [Official REALY site](https://realy3dface.com/).
- **M3DFB (2025)** shows why the evaluation pipeline itself needs an ablation: mesh crop, alignment, correspondence and correction choices can change rankings; the authors report that a commonly used ICP estimator correlated poorly with known error in their experiments. Use its modular evaluator as a methods reference and disclose multiple predeclared alignment variants. Do not align away nose shape when the claim is nose accuracy. [Paper and open toolkit](https://arxiv.org/abs/2505.18025) · [code](https://github.com/sariyanidi/M3DFB).

### What the project experiments currently say

The strongest direct geometry evidence available here is the 96-subject, subject-held-out AST-Face correspondence test, but it is registered-mesh data rather than independent scanner ground truth. It shows that a learned whole-shape correction can improve corresponding-vertex error from 4.569 mm to 1.767 mm and nose-group error from 2.646 mm to 1.776 mm. The resulting nose-width/inner-eye ratio MAPE is 4.202%, still worse than fold-calibrated UVFaceFusion at 3.211%. This is promising in-domain evidence, not proof of real-scan or phone superiority.

The independent 3dMDLab pilot (four people) is the transfer check. Face Studio central-face surface error is 21.01% IWD versus UVFaceFusion at 18.02%; nasal surface error is 8.15% versus 7.48%. AST-trained shape correction improves the scan-defined ratio point estimate but degrades both nasal and central-face surface error. This falsifies “ratio gain means better reconstruction” and rejects transferring the correction as a general geometry improvement.

The next improvement hypothesis is **view- and region-aware fusion with a geometry constraint**, rather than a global shape warp: (1) estimate per-view reliability from landmark reprojection/residual consistency and visibility; (2) robustly fuse each canonical vertex using confidence and view angle; (3) add a local nose correction trained on subject-disjoint registered 3D data; (4) regularize deformation with mesh edges/normals and limit edits outside the nose; (5) select all settings using a joint objective that includes nose surface error, alar width, nose length, nasal height, tip projection, and whole-face surface error. Test each stage as an ablation and transfer the frozen model to scan subjects. Any weights selected on 3dMDLab must be treated as exploratory and cannot be reported as held-out performance.

### New matched 3DWF multi-view pilot (2026-12-22)

The public 3DWF release supplies synchronized clean RGB views, a same-capture 2K RGB-D point cloud, and a separate public archive of 88 high-resolution neutral Faro scans. The RGB-D cohort has 92 numeric subject IDs; Faro filenames span IDs 1–92 with 20, 21, 62, and 84 missing. The local E57 is byte-identical to archive member `3DWFScansHD/1.e57`, and the paper describes comparison of the Faro cloud with each subject's Marker1 cloud. This supports the numeric subject pairing used for the scan-1 pilot. The 2K point cloud remains a coarse sensor reference: the paper reports 16–23 mm average minimum distance against Faro clouds, so it cannot by itself support precise nose-surface claims. Dataset archive descriptions say Faro scans were captured in neutral position at the start of the experiment. [Dataset files and descriptions](https://edatos.consorciomadrono.es/dataset.xhtml%3Bjsessionid%3Ddee3e9bb3a7cceb7055627e7705c?fileAccess=Public&fileSortField=type&fileTypeGroupFacet=%22Archivo%22&persistentId=doi%3A10.21950%2FUBTZOR&q=&tagPresort=false&version=) · [3DWF paper](https://www.mdpi.com/1424-8220/19/5/1103).

Three methods were run on the exact same three raw Marker1 camera images for subjects 1–5: the production Face Studio fusion, UVFaceFusion, and VGGTFace. Raw image SHA-256 hashes were checked against the capture manifest. The scan/cloud alignment used two eye centers and one mouth corner; the opposite mouth corner and nose tip were held out. No ICP was used. Mesh surface samples were scored symmetrically against the same-capture 2K point cloud, then normalized by eye-center distance because the cloud's metric scale was not independently calibrated in this run.

| Method | Symmetric mean surface distance (% IOD) | Held-out mouth corner (% IOD) | Held-out nose tip (% IOD) |
|---|---:|---:|---:|
| Face Studio | 9.17 | 12.06 | **11.61** |
| UVFaceFusion | **7.94** | 8.67 | 21.48 |
| VGGTFace | 9.38 | **8.04** | 17.86 |

Paired subject bootstrap (20,000 resamples, five people; descriptive only) estimated UVFaceFusion minus Face Studio at -1.23 %IOD for surface mean (95% interval [-1.86, -0.59]) and +9.86 %IOD for held-out nose-tip error ([+3.74, +14.45]). For VGGTFace minus Face Studio, surface mean was +0.21 %IOD ([-1.52, +2.61]) and nose-tip error was +6.25 %IOD ([-1.06, +12.46]); these intervals include zero. The bootstrap intervals are conditional on this small, selected pilot and do not fix its coarse-ground-truth limitation or establish population-level significance. This five-person pilot therefore does not establish an overall winner: UVFaceFusion is lower on the coarse symmetric surface measure, Face Studio is lower on the sparse held-out nose tip, and VGGTFace is lower on the held-out mouth corner. Point labels are sparse, and the 2K cloud is not the Faro scan; the ranking is exploratory. The result reinforces that the mesh, nose dimensions, and ratios must all be reported separately. Machine-readable details are in `research-data/3dwf-dense-pilot-results.json`; generated mesh outputs and source hashes are in `research-data/3dwf-dense-pilot-meshes.json`. The scorer is `research/score_3dwf_dense_pilot.py`.

### First 3DWF Faro scan pilot (2026-12-22)

The public Faro archive downloaded as 656,025,838 bytes and passed its published MD5 checksum (`31c450acd240643051612d8985eba193`). Its 88 E57 files are named with the 3DWF subject IDs; the local scan 1 is byte-identical to `3DWFScansHD/1.e57`. Subject 1's clean three-camera RGB images and Marker1 point cloud use that same numeric ID. Four absent scan IDs are excluded. A metadata-only pass over all 88 files found 266,222–1,315,779 points per scan (median 515,979) and substantially different coordinate bounds, so the hand-set crop for scan 1 cannot be reused directly across the cohort. The full inventory is in `research-data/3dwf-faro-inventory.json`; regenerate with `research/audit_3dwf_faro_inventory.py`.

For this scan-space pilot, scan 1 was manually cropped once to 10,869 facial points. The Marker1 2K cloud was matched by trying proper axis permutations, initializing scale once from cloud extents, then using trimmed rigid ICP with scale held fixed. The registration residual was 5.63 mm median and 19.31 mm p90; the transformed eye-center distance was 55.27 mm. Each model was then fit to the same two eye centers and one mouth corner in the 2K cloud, followed by the same common RGB-D-to-Faro transform. No per-model ICP was used. Symmetric distance is the mean of scan-point-to-mesh and uniform mesh-sample-to-scan-point-cloud distances.

The crop-to-landmark check confirms that all five transformed Kinect labels
fall inside its axis-aligned bounds. However, the nearest Faro point to the
transformed Kinect nose tip is 20.0 mm away. The Faro cloud surface score
therefore does not provide a precise nose-tip ground-truth error, and the
held-out 0.93 mm Face Studio result is specifically error to the noisy
Kinect-derived label. Treat the scan-1 symmetric distance as a sparse-surface
pilot, not as a validated nasal-surface score.

| Method | Mesh-derived width ratio | Symmetric distance (mm) | Symmetric distance (% IOD) | Held-out Kinect nose-tip label error (mm) |
|---|---:|---:|---:|---:|
| Face Studio | 1.137 | 12.47 | 22.56 | 0.93 |
| Face Studio + Pixel3DMM UV consensus (selected on 68 other identities) | 1.134 | 12.44 | 22.50 | 0.51 |
| Face Studio + mixed scan-supervised correction | 1.120 | 13.70 | 24.78 | 5.00 |
| UVFaceFusion | 0.975 | **11.44** | **20.69** | 8.97 |
| VGGTFace | 0.907 | 13.46 | 24.36 | 8.09 |

This is one subject and one manually selected scan crop, so it validates the scoring pipeline only and does not show a general model winner. Surface distances use the Faro scan points, but the scan-1 manual crop is a sparse-surface pilot: the nearest Faro point to the transformed Kinect nose label is 20.0 mm away. The held-out nose point remains a Kinect-derived label transformed into scan coordinates, not an expert annotation on the Faro scan. The width-ratio values are predictions from each mesh, not accuracy scores: no Faro alar or inner-canthal marks are provided to score the ratio. Nose length also lacks Faro point annotations. The first unconstrained scale-ICP attempt is rejected: its scale collapsed and its accumulated transform omitted the initial transform. Only the corrected fixed-scale rigid registration above is retained. Reproduce with `research/score_3dwf_faro_scan1_pilot.py`; results are in `research-data/3dwf-faro-scan1-pilot.json`.

The frozen mixed-domain correction was evaluated on the same exact three-view Face Studio mesh. It increased symmetric Faro point-cloud distance by 1.22 mm and held-out Kinect nose-tip label error by 4.08 mm. This is only an n=1 descriptive check with the same crop and alignment limitations above; the mesh-derived ratio is not an accuracy score. It adds cautionary evidence consistent with the four-subject 3DMDLab negative transfer, not a population estimate. The application remains unchanged; this experiment does not justify integrating the correction into production.

The Pixel3DMM UV-consensus mesh from subject 1 (which is in the 22-subject 3DWF holdout) gave a small favorable change against the same Faro pilot: symmetric distance 12.472→12.435 mm, held-out Kinect nose-tip label error 0.926→0.513 mm, and held-out mouth-corner label error 6.700→6.280 mm. The ratio changed only as a mesh-derived prediction (1.137→1.134), not as a scored accuracy value. This n=1 surface check is consistent with the small held-out mouth-corner result but is too weak to establish a benefit; keep the correction experimental. The same-scan crop and alignment limitations still apply. The Faro scorer and Pixel runner now record the full mesh from the held-out UV setting.

#### Whole-scan registration negative control

To test whether the manual crop could be eliminated, the same RGB-D-to-Faro
registration was run against all 372,124 subject-1 Faro points. The optimizer
returned a 36.29 mm median and 154.40 mm p90 nearest-neighbour residual, which
looks superficially usable, but mapped the Kinect inter-eye distance to
302.94 mm (the face-scale sanity range was predeclared as 40–90 mm). This is
an invalid body-scale/local-minimum alignment and is rejected. The result
demonstrates that a low whole-scan residual cannot validate face registration.
Reproduce with `research/audit_3dwf_full_scan_registration.py`; output is
`research-data/3dwf-full-scan-registration-audit.json`.

An exploratory top-y crop check also found that the highest 0.5% of points
vary from roughly 0.10 m to over 1.0 m in horizontal span across subjects
1–5, and scan 1 has an isolated high-y outlier. A simple “take the top band”
rule therefore does not yet define a trustworthy face mask. The next scalable
attempt needs a face-localized initializer (for example, robustly matching the
RGB-D face subset, then verifying eye-distance and crop coverage), with
automatic rejection when the mapping fails those checks.

I quantified one top-seeded crop rule on scans 1–5: take points within 0.20 m
below the scan's y 99.9th percentile, then keep points within 0.35 m in XZ of
the median XZ position of the top 0.5%. On scan 1 this included 99.85% of the
manual crop, but only 8.89% of its 122,024 selected points belonged to that
manual face crop. The same rule selected 100,948–174,333 points on scans 2–5,
with no independent face masks available to measure precision there. High
recall on scan 1 is not enough: torso/neck contamination is too large for
surface scoring. The exact rule and counts are reproducible in
`research/audit_3dwf_top_seed_crop.py` and
`research-data/3dwf-top-seed-crop-audit.json`. This crop hypothesis is rejected
for model evaluation; a semantic face-localization or robust local point-cloud
registration step is still required.

### Research directions checked against public work

- **Region-aware evaluation is evidence-backed, but REALY data are not currently open-download.** REALY evaluates separate nose, mouth, forehead, and cheek regions and shows model rankings differ by region. The official evaluator README says the scans are distributed through the Headspace dataset after signing its agreement, so REALY is not counted as an accessible local ground-truth cohort until that access is actually granted. [REALY paper](https://arxiv.org/abs/2203.09729) · [official evaluator and access instructions](https://github.com/czh-98/REALY).
- **Registration should start from facial landmarks and fixed crop definitions.** The M3DFB authors report that ICP-based evaluators can reorder method rankings; their code exposes cropping, rigid alignment, nonrigid alignment, correspondence, and distance as separate components. Its default rigid landmark alignment uses eye and nose landmarks. For Face Studio, preserve scale and use the same non-nasal semantic anchors for each baseline, then report a predeclared facial/nose mask and surface distances. The 3DWF whole-scan ICP and top-seed crop controls above empirically show why low residual or high crop recall alone is not sufficient. [M3DFB paper](https://arxiv.org/abs/2505.18025) · [official evaluator](https://github.com/sariyanidi/M3DFB).
- **Calibrated multi-view fusion is a promising architectural lead.** TEMPEH directly reconstructs dense-correspondence head meshes from calibrated multi-view images and describes surface-aware feature fusion to account for self-occlusion. It reports a median 0.26 mm on its own capture protocol and provides code/model/data, but its capture setup is materially different from the independent three-view 3DWF photos. Its reported number is not comparable to our result. The transferable hypothesis is confidence- and visibility-aware fusion, which can be ablated inside Face Studio without claiming TEMPEH-equivalent performance. [TEMPEH project](https://tempeh.is.tuebingen.mpg.de/) · [paper](https://download.is.tue.mpg.de/tempeh/tempeh_CVPR2023_Multiview_Face_Capture.pdf).
- **High-detail image cues do not guarantee better geometry.** HiFace reports that image-supervised detail modeling can even deteriorate geometry accuracy in some prior methods, while REALY reports different regional winners. Therefore, prioritize scan-based surface error and nose dimensions over texture sharpness or apparent realism. [HiFace paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Chai_HiFace_High-Fidelity_3D_Face_Reconstruction_by_Learning_Static_and_Dynamic_ICCV_2023_paper.pdf).

### Immediate reproducible next steps

1. Develop and validate a face-localized, automatically rejected Faro crop/registration. The whole-scan ICP negative control fails its 40–90 mm eye-distance check, and top-y thresholding is not reliable enough. Only after a face-scale registration passes known-landmark and crop-coverage checks should the scorer be extended to the other 87 scans and matched three-view baselines.
2. Validate scan-to-mesh nose correspondences and metric scale using scan annotation documentation. Report both fixed-landmark rigid error and region-aware surface metrics; keep ratios as separate component outcomes.
3. Implement and nested-cross-validate view reliability weighting and a localized nasal geometry head on AST-Face. Report fold-wise results against raw Face Studio, current shape correction, UVFaceFusion, and VGGTFace. Use the 3DWF five-person pilot only for protocol debugging, not tuning/final claims.
4. Freeze the method before scan transfer. Evaluate against a sufficiently sized accessible scan cohort and report paired subject deltas, confidence intervals, failure coverage, and all predeclared mesh/nose/ratio metrics.

Claims of outperforming other models remain unsupported until these matched experiments show improved mesh geometry and nose dimensions on a sufficiently sized independent scan cohort. A better ratio alone is not a mesh-accuracy win.

### Nested photo-crop plus UVFaceFusion ratio blend (2026-12-22)

To test whether the photo-patch correction and official UVFaceFusion ratio
contain complementary signal, I added the UV-to-Face-Studio log-ratio offset
to the 640 captured-photo crop features. The experiment used the same 94
AST-Face subjects, five fixed outer subject folds, and four inner folds for
ridge-penalty selection. Each outer test subject was excluded from both ridge
fitting and UV multiplier calibration. On this exact intersection, the photo
crop model scored 3.805% MAPE, raw UVFaceFusion 6.560%, outer-fold-calibrated
UVFaceFusion 3.177%, and the nested photo-plus-UV blend 4.069%. The blend minus
photo-crop difference was +0.264 percentage points (paired subject bootstrap
95% interval [-0.090, +0.646]); versus fold-calibrated UV it was +0.892 pp
([+0.320, +1.480]). The blend is rejected: the second ratio signal did not
improve the better single correction and was significantly worse than the
fold-calibrated UV ratio in this cohort. This is ratio-only evidence, not a
mesh result or external-domain claim. Reproduce with
`research/score_uv_crop_ratio_blend.py`; outputs are in
`research-data/uv-crop-ratio-blend.json`.

The ratio ensembling hypothesis is now less promising than geometry-focused
work. Prioritize better 3D evidence, local nasal geometry refinement with
smooth mesh constraints, and regional scan scores instead of assuming that
another scalar prediction will improve the reconstructed face.

### Learned nasal patch predictor ablation (2026-12-22)

A fold-trained ridge head now predicts a coherent nasal patch from the full
observed mesh and blends it smoothly into the global AST-Face shape correction.
Local ridge strength, Gaussian radius, and blend strength are selected within
the training folds using nasal surface error plus alar-width, nose-length, and
nasal-height errors. On the 96 held-out subjects it changed whole-mesh error
from 1.7669 to 1.7666 mm and nose-region error from 1.7765 to 1.7652 mm; both
paired confidence intervals include zero. Width MAE changed 1.7353→1.7168 mm,
length MAE 1.0520→1.0814 mm, height MAE 1.0764→1.0749 mm, and ratio MAPE
4.2019→4.1416%. Those differences are also uncertain. The candidate is a
small point-estimate gain, not demonstrated superiority. The expanded radius
grid `{0.15, 0.20, 0.30, 0.45, 0.65, 0.90} cm` selected its 0.15 cm lower
boundary on all subjects, so this setting remains sensitive to local-scale
choices. Validate on an independent dense-scan cohort before claiming a gain.

### Joint nasal surface-and-measurement blend ablation (2026-12-22)

I extended the 96-subject nested AST-Face mesh benchmark to jointly choose a
Gaussian nose-region radius (0.25, 0.45, 0.65, or 0.90 cm) and blend strength
(0, 0.25, 0.5, 0.75, or 1). Inner subject folds minimized the sum, in mm, of
nose-region corresponding-vertex error, alar-width error, nose-length error,
and nasal-height error. All 96 outer folds selected full retention of the
global shape correction (`alpha=1`, `sigma=0.25 cm`), so the resulting mesh
and every reported metric were exactly unchanged from that global correction.
The previous local blend's small ratio gain came with worse length and height;
adding all nasal outcomes to tuning correctly rejected it. Next test a
learned, spatially coherent nasal residual predictor rather than a hand blend.
The runnable benchmark is `src/research/fiveViewMeshBenchmark.run.test.ts`,
and per-subject selections are saved in
`research-data/five-view-mesh-benchmark.json`.

### Learned patch external transfer (2026-12-22)

I transferred the AST-trained patch (no 3dMDLab fitting) to the existing
four-subject 3dMDLab scan pilot. Relative to AST global correction, nasal
surface error was effectively unchanged (12.991→12.987% IWD; paired 95% CI
[-0.032,+0.026]), while nose length, nasal height, and tip-projection
landmark errors improved by 2.049, 1.360, and 0.613 percentage points of
IWD, respectively (their four-subject bootstrap intervals excluded zero).
Ratio MAPE worsened from 3.657% to 4.586%; the interval crossed zero. The
patch also remains worse than raw Face Studio on nasal surface distance
(12.987% vs 8.146% IWD), because the global AST correction transfers poorly.
This supports a narrow measurement improvement against AST global correction,
but does not validate surface improvement or superiority to competing meshes.
Compared with raw Face Studio, the patch has worse nose length, height,
tip-projection, and nose-surface errors; its lower ratio-MAPE point estimate
does not have a four-subject paired interval excluding zero. The transfer is
therefore not an improvement over the production baseline.
The accessible small-sample result and protocol are documented in
`docs/3DMDLAB_EXTERNAL_SCAN_RESULTS.md`; reproducible transfer/scoring uses
`research/run_3dmdlab_nasal_patch_transfer.mjs` and
`research/score_3dmdlab_face_studio_surface.py`.

### AST correction displacement gate (2026-12-22)

I used the 95th percentile (**6.513 mm**) of AST outer-fold global-correction
RMS vertex displacement as a label-free abstention threshold. It kept the
correction on 91/96 held-out AST faces; gated whole-mesh error was 1.947 mm
(always-correct 1.767, raw 4.569) and ratio MAPE 4.689% (always-correct
4.202%, raw 14.214%). On the independent 3dMDLab pilot, all four transferred
corrections exceeded the threshold (9.96–19.18 mm), so the gate reverted to
raw Face Studio. This avoided the scan-surface degradation from the global
AST correction but sacrificed its better ratio point estimate. The criterion
is a useful geometry-safety signal in this pilot, not a validated universal
domain detector or proof of phone generalization. Reproduce with
`research/audit_ast_correction_displacement_gate.py` and
`research-data/ast-correction-displacement-gate-audit.json`.

### Current frontier implication and next reconstruction experiment (2026-12-22)

The latest relevant methods suggest moving correction into the image-to-geometry
stage instead of learning a post-hoc mesh warp from one capture family. Pixel3DMM
predicts per-pixel UV coordinates and surface normals with a DINOv2 encoder, then
fits FLAME to those dense cues. It reports over 1,000 registered identities and
976K images, and more than 15% geometric-accuracy improvement over its strongest
baseline on posed faces. Its official code is public, but it uses FLAME topology
and large checkpoints; it is a separate baseline and cannot be dropped directly
into the app's 468-vertex mesh. FaceLift (ICCV 2025) generates identity-preserving
novel views and reconstructs a 3D Gaussian head. Its view-completion design is
relevant to sparse-view capture, but a Gaussian representation is not directly
compatible with metric surface distances or Face Studio's canonical mesh.

The next high-value experiment is a mesh-compatible, multi-view geometric-prior
baseline: predict UV and normal cues per input view, transform those cues into one
canonical camera/face frame, and jointly fit a common FLAME identity with
per-view pose and expression. Transfer the fitted surface to the 468-vertex
Face Studio topology only after fitting, then compare against raw fusion and the
frozen correction on subject-disjoint AST-Face and the independent scan cohorts.
Report vertex/surface distance and each target dimension separately. This tests
whether image evidence can constrain the shared 3D identity before a learned
shape correction is applied, directly addressing the observed capture-domain
failure. The test must use one fixed alignment protocol; the 2025 M3DFB study
shows that common ICP scoring can alter method rankings. Pixel3DMM's FLAME
weights and checkpoints should be acquired only if this baseline is selected
for implementation; no large model assets are needed for the present audit.

### Fold-local correction-support gate (2026-12-22)

The earlier q95 audit used a threshold calculated from all AST held-out corrections, which is useful descriptively but is not the cleanest deployment simulation. The nested benchmark now learns a separate support threshold in each outer fold: the maximum correction RMS among that fold's training inputs. No held-out labels are used to set the threshold. A held-out prediction is corrected only when its requested displacement is within that training range; otherwise it falls back to the uncorrected fused mesh.

On the same 96 AST-Face subjects, the fold-local gate accepted 95 and rejected 1. It obtained 1.802 mm mean corresponding-vertex error, 1.780 mm nose-region error, 1.698 mm alar-width MAE, 1.098 mm nose-length MAE, 1.094 mm nasal-height MAE, and 4.263% nose-width/intercanthal-distance ratio MAPE. Always-on nested shape correction remained better on the primary mesh metric (1.767 mm) and ratio MAPE (4.202%), while the gated version slightly improved alar-width MAE (1.735 to 1.698 mm). This is a tested tradeoff, not an overall upgrade. The gate is a more honest fold-local rule to transfer, but its support threshold is still based on synthetic AST-Face input shapes and must not be treated as a universal out-of-domain detector. Full per-subject thresholds and outputs are in `research-data/five-view-mesh-benchmark.json`; reproduce with `src/research/fiveViewMeshBenchmark.run.test.ts`.

### Literature update: dense screen-space priors and metric protocol (2026-12-22)

A fresh primary-source check confirms two points that govern the next experiment.

1. Pixel3DMM predicts per-pixel FLAME UV coordinates and surface normals from a DINO ViT, then fits FLAME using those dense cues. Its abstract reports over 15% better geometric accuracy than its strongest baseline for posed facial expressions on its own benchmark. The reported number is not comparable to our AST-Face score: dataset, geometry state (posed vs neutral), topology, and evaluator differ. The public repo describes normal predictions in the FLAME coordinate system and warns that its UV predictor is weak around the eyes; these details matter for a faithful reproduction. The UV and normal checkpoints are now staged and smoke-tested locally, but the licensed FLAME2023 fitting asset is absent, so full official tracking cannot currently be reproduced. A matched local normal-map diagnostic is documented in `docs/PIXEL3DMM_NORMALS_PILOT.md`. Sources: [Pixel3DMM paper](https://arxiv.org/abs/2505.00615), [official project page](https://simongiebenhain.github.io/pixel3dmm/), [official code and inference notes](https://github.com/SimonGiebenhain/pixel3dmm).

2. M3DFB's 2025 meta-evaluation tested 16 error estimators and 10 methods and found the common ICP-based estimator could reorder the top five methods (reported correlation as low as 0.41); landmark-guided non-rigid alignment gave substantially more reliable ranking in their synthetic evaluation. This reinforces our use of fixed landmark rigid alignment for correspondence meshes and means the small custom nearest-surface pilot must remain separately labeled. Source: [M3DFB paper](https://arxiv.org/abs/2505.18025).

The next runnable, fair research step is not to compare Pixel3DMM's published percentage directly. First use the already downloaded RealDenseFace dense-prior checkpoint to evaluate a multi-view, image-conditioned correspondence/depth correction on the exact AST-Face frame set, training only on outer-fold identities and scoring both registered-mesh geometry and every target measurement. This would extend prior endpoint-only readouts to the full 468-point output while avoiding unavailable licensed FLAME fitting. Before interpreting any external result, validate that dense map coordinate conventions and cross-view correspondences are correct on known synthetic camera views. Then transfer the frozen method to the four-person 3dMDLab scan pilot strictly as exploratory evidence. If dense prior coordinate validation fails, do not fit a correction to the misleading cues; report that negative result and prioritize obtaining the official FLAME asset through an authorized source.

### Pixel3DMM UV-consensus landmark pilot (2026-12-23)

The official Pixel3DMM UV checkpoint was already staged locally (2,246,794,577
bytes; SHA-256 recorded in the result file), so I tested a lightweight use of
its per-pixel surface coordinates without FLAME fitting. On the three 3DWF
camera views, the model predicts a canonical UV map per image. For each
MediaPipe landmark, the proposed 2D point is the nearby pixel whose predicted
UV is closest to the cross-view median UV for that landmark. MediaPipe depth is
retained, and the modified 2D points are passed through the production
`fuseShape` implementation. A 5-radius by 5-mixture grid is selected on 68
identities; the exact existing complete-three-view hash split keeps 22 identities
held out. Inputs are
the same 3DWF images and sparse Kinect-derived landmark references as the
previous fusion benchmark. Crops use Face Studio landmark bounds and therefore
approximate, rather than reproduce, the official Pixel3DMM FaceBoxes/FACER
preprocessing.

The alpha-zero path exactly reproduces the existing three-view fusion score
on the same 22 held-out identities (12.956% IOD), confirming the paired
comparison uses the same subset and scoring protocol.

The training split selected a 32-pixel search radius and 0.50 correction
mixture. On held-out identities, mean mouth-corner error was 12.956% IOD for
raw fusion and 12.987% IOD for UV-consensus fusion: paired change +0.031
percentage points, 95% subject-bootstrap interval [−0.891, +0.984], with 12
subjects improved and 10 worse. Mouth-width relative error changed from 7.511%
to 7.252%. This does not demonstrate a mouth-corner improvement; the apparent
mouth-width reduction is exploratory and has no independent significance test.
The result is a sparse
landmark-consistency test, not dense surface accuracy, and the Kinect labels
are noisy. Do not integrate this 2D correction into production. A meaningful
Pixel3DMM comparison still requires the full FLAME fitting stage and independent
dense-scan scoring; the simple UV-based landmark adjustment tested here is
rejected as a demonstrated improvement. Reproduce with
`research/pixel3dmm_3dwf_uv_consensus.py`,
`research/run_3dwf_pixel3dmm_uv_consensus.mjs`, and
`research/score_3dwf_pixel3dmm_uv_consensus.py`; outputs are
`research-data/pixel3dmm-3dwf-uv-consensus.json`,
`research-data/3dwf-pixel3dmm-uv-consensus-predictions.json`, and
`research-data/3dwf-pixel3dmm-uv-consensus-score.json`.

### Matched dense-surface comparison against UVFaceFusion (2026-12-22)

To close the gap between the 468-correspondence benchmark and the existing dense-model surface diagnostic, I exported the fold-held-out Face Studio fusion and correction meshes and scored both against the same AST-Face standardized OBJ surfaces as official UVFaceFusion. All candidate and reference meshes were sampled uniformly by triangle area (12,000 points, three independent sampling seeds averaged per subject), isotropically scale-normalized, aligned with the same trimmed rigid ICP, then scored with symmetric Chamfer. This is a topology-independent diagnostic, not the primary fixed-alignment metric; ICP may absorb shape error and alter rankings.

Across the 96 identities with exact matched inputs and available UVFaceFusion outputs, mean Chamfer L1 was 0.2785 mm for raw Face Studio fusion, 0.2212 mm for nested held-out shape correction, and 0.2374 mm for UVFaceFusion. The correction minus UVFaceFusion paired subject-bootstrap mean difference was -0.0162 mm (95% CI -0.0290 to -0.0036). Mean Chamfer L2 was 0.3220 mm for correction and 0.3263 mm for UVFaceFusion; p90 Chamfer L1 was 0.2684 versus 0.2883 mm. The improvement is modest but its direction survived three independent triangle-sampling runs. It supports a controlled AST-Face geometry gain over the official UVFaceFusion mesh under this particular ICP diagnostic, not a universal or scan-backed superiority claim.

For the same correction, registered-468 primary error remains 1.767 mm; ratio MAPE is 4.202%. The latter is better than raw UVFaceFusion's 6.565%, but worse than its separately fold-calibrated 3.211%. Therefore the current candidate has not yet beaten the best comparable ratio readout while improving mesh geometry. Reproduce the surface comparison with `python research/score_face_studio_dense_surface_ast.py --repeats 3 --samples 12000`; prediction meshes are emitted by `src/research/fiveViewMeshBenchmark.run.test.ts` into ignored `research-data/five-view-mesh-predictions.json`, and results are in `research-data/dense-benchmark/face-studio-matched-surface-diagnostic.json`.

### Nested ratio-to-mesh fusion ablation (2026-12-22)

I tested whether the ratio gap could be closed without replacing the learned global shape correction. Within each outer identity fold, five-fold cross-fitting selects a blend between (a) the ratio measured from the held-out shape-correction prediction and (b) a UVFaceFusion ratio calibrated using only that inner-training subset. The selected blend is converted into a localized Gaussian alar deformation (sigma 0.15 cm), so the final ratio is measured from the returned mesh itself. Rank and ridge strength are reselected inside the inner blend folds; the outer test labels are not used for blend choice or UV calibration.

Across 96 held-out AST-Face identities, the mesh-adjusted candidate reached 1.7665 mm mean corresponding-vertex error, 1.7629 mm nose-group error, 1.4110 mm alar-width MAE, 1.0520 mm nose-length MAE, 1.0764 mm nasal-height MAE and 3.2953% ratio MAPE. Relative to global shape correction, ratio MAPE improved by 0.9065 percentage points (paired subject-bootstrap 95% CI [-1.4156, -0.3923]) and alar-width MAE improved by 0.3243 mm (95% CI [-0.5319, -0.1152]); whole-mesh error changed by -0.00035 mm. The blend selected alpha=0 for 41 identities and alpha=0.25 for 55, so the result relies mostly on calibrated UVFaceFusion ratio evidence to guide the local mesh.

Against the same seven-fold UV-calibrated ratio baseline, the mesh candidate's 3.2953% versus 3.2361% MAPE difference was +0.0592 percentage points (95% CI [-0.0661, +0.1809]); this is not a demonstrated ratio win. Its three-repeat dense-surface Chamfer L1 was 0.2211 mm versus 0.2369 mm for UVFaceFusion (paired difference -0.01585 mm, 95% CI [-0.02873, -0.00327]) under the same ICP diagnostic. This is a promising way to combine a stronger geometry mesh with a competitive ratio and improved alar-width measurement, but it remains a hybrid baseline-informed method, evaluated only on controlled AST-Face data. External scan validation and comparison against the strongest ratio predictors remain necessary. Results are in `research-data/five-view-mesh-benchmark.json` and `research-data/dense-benchmark/face-studio-matched-surface-diagnostic.json`.

### Cross-fitted log-ratio stacker follow-up (2026-12-23)

To test whether the mesh-plus-ratio candidate could improve the ratio without importing the UV ratio as a direct blend, I fitted a log-ratio stacker using only inner cross-fitted shape and calibrated UV predictions, then froze it for each outer identity fold. The stacker's output was realized by the local alar deformation and remeasured from the resulting mesh. Across 96 held-out identities, its ratio MAPE was 3.2676%, versus 3.2361% for seven-fold calibrated UVFaceFusion. The paired difference was +0.0315 percentage points (95% CI [-0.1779, +0.2421]); this is a statistical tie, not a ratio win. Mean corresponding-vertex error was 1.7665 mm and nose-region error 1.7622 mm. Alar-width MAE was 1.4187 mm; nose-length and nasal-height MAE were 1.0520 and 1.0764 mm.

The three-repeat dense-surface diagnostic was rerun with the stacker included: its Chamfer L1 was 0.2214 mm versus 0.2370 mm for UVFaceFusion, paired difference -0.01560 mm (95% CI [-0.02861, -0.00286]). This retains the observed ICP-aligned surface advantage, although the ratio-guided candidate without stacking is slightly better on both this geometry diagnostic (0.2211 mm) and alar-width MAE (1.4110 mm). These remain controlled AST-Face results with scale normalization and rigid ICP, not proof of broad superiority. Machine-readable scores are in `research-data/five-view-mesh-benchmark.json` and `research-data/dense-benchmark/face-studio-matched-surface-diagnostic.json`.

### Dense UV surface projected into the Face Studio topology (2026-12-23)

To test surface-level fusion instead of post-hoc ratio adjustment, I projected the 468-point Face Studio canonical template onto the UVFaceFusion canonical surface, reused the barycentric coordinates on each matched predicted UV mesh, and blended that projected surface with Face Studio fusion. The alpha grid was selected using only training identities in the existing seven-fold AST-Face split; all seven folds selected alpha 0.5. Whole corresponding-vertex error fell from 4.569 to 3.764 mm (paired delta -0.806 mm; 95% subject bootstrap interval [-0.847, -0.764]). Eye and lower-face regions improved; nasal-region error changed by +0.065 mm with an interval crossing zero; alar-width error changed by +0.202 mm with an interval crossing zero. Ratio MAPE was 3.999%, below raw Face Studio but above the fold-calibrated UVFaceFusion ratio.

The frozen blend transferred to the independent iBUG 3dMDLab pilot without scan-based selection. On four people/eight expression scans, the custom nose surface error changed from 8.146 to 7.602 %IWD (paired -0.545, 95% subject interval [-0.827, -0.319]) and central-face error from 21.010 to 19.445 %IWD (paired -1.566, interval [-2.385, -0.724]). Ratio MAPE changed from 6.824% to 6.974% (paired +0.150 percentage points, interval [-2.387, +2.633]). The candidate improves these surface metrics relative to Face Studio but remains slightly worse than UVFaceFusion's full surface (7.476 %IWD nose, 18.018 %IWD central face). A follow-up on six valid MultiFace replays found the frozen blend's whole-surface Chamfer 0.984 mm worse than Face Studio on average (95% interval [-0.064, +2.151]); four of six subjects worsened. The cross-cohort disagreement rejects this as a dependable transfer method, despite the 3dMDLab pilot signal. Do not enable it in production. Reproduce with `python research/benchmark_uv_surface_projection.py`, `node research/run_multiface_uv_surface_projection.mjs`, and `python research/score_multiface_uv_surface_projection.py`; reports are in `docs/UV_SURFACE_PROJECTION_BENCHMARK.md` and ignored `research-data/` JSON.

### Mesh displacement smoothing transfer (2026-12-23)

I ran a nine-value smoothing sweep on the exact five-view AST-Face replay and selected one value per subject fold using only the other six folds. Every fold selected smoothing 1.0. On 96 held-out subjects, this reduced whole-mesh error from 4.569 to 4.384 mm and ratio MAPE from 14.214% to 12.429%; the paired intervals excluded zero. Nose-region vertex error increased 0.052 mm (95% CI [0.016, 0.087]). I then froze 1.0 and replayed the same two exact photos for the four independent 3dMDLab subjects. The central-face surface diagnostic improved 0.108 %IWD, while nose length error worsened 0.588 %IWD and nasal-height error worsened 2.415 %IWD; ratio MAPE fell 0.580 pp with a four-subject interval crossing zero. This is a controlled AST gain with mixed external transfer, not a general accuracy upgrade. Keep the current 0.5 default. Full protocol and reproduction steps: [`AST_FUSION_SMOOTHING_ABLATION.md`](AST_FUSION_SMOOTHING_ABLATION.md).

I corrected the localized smoothing ablation after finding that its first version interpolated returned meshes before `fuseShape`'s final gauge alignment; that is not equivalent to running the per-vertex smoother and re-aligning each candidate. The corrected direct per-vertex implementation selected global alpha 1.0 plus alpha 0.75 on the 12 nose landmarks in six of seven AST folds (the other fold selected global 1.0). Nested AST-Face results versus default 0.5 were 4.392 mm whole-mesh error (-0.177 mm; 95% CI [-0.185, -0.170]), 2.691 mm nose-region error (+0.045 mm; [+0.020, +0.070]), and 13.047% ratio MAPE (-1.168 pp; [-1.241, -1.092]). On the independent four-person 3dMDLab pilot, ratio MAPE fell 0.364 pp (95% CI [-0.714, -0.078]) and central-face surface error fell 0.106 %IWD; nasal-height error worsened 1.070 %IWD, nose-surface change was uncertain, and nose-length change was uncertain. This remains a mixed four-person transfer result, not a general phone-domain accuracy upgrade. The earlier localized metrics are superseded; full corrected results and commands are in [`AST_FUSION_SMOOTHING_ABLATION.md`](AST_FUSION_SMOOTHING_ABLATION.md).

### Scan-supervised view-subset and robust aggregation (alignment-corrected result)

I replayed all 26 subsets containing at least two views from the same five calibrated photos. Each used the same detector landmarks, `fuseShape`, prior/depth settings, and front-view weight. Image hashes were checked against frozen train and validation manifests. Candidates were selected using 232 training scans; the 11 validation identities stayed out of selection. Each predicted mesh and scan-mapped target were independently aligned to the same four scan anchors before corresponding-vertex scoring. This corrects the first scoring pass, which compared candidate meshes in different coordinate frames; its earlier vertex-error numbers and joint-improvement claim are superseded.

| Method | Whole mapped-vertex error | 12-point nose error | Alar-ratio APE |
|---|---:|---:|---:|
| All five views | 5.727 mm | 3.337 mm | 14.950% |
| Median of all 26 subset meshes | 5.818 mm | 3.280 mm | 14.338% |
| Training-selected four views (0,1,3,4) | 5.731 mm | 3.378 mm | 15.034% |
| Training-selected two views (0,4) | 6.102 mm | 3.606 mm | 11.490% |

Median aggregation is a scan-free ratio improvement over raw five-view fusion: −0.612 percentage points (paired 95% subject-bootstrap interval [−1.030, −0.177]). Its whole-face change is +0.092 mm ([−0.000, +0.170]) and nose-group change is −0.057 mm ([−0.132, +0.017]), so geometric gains are not established. Nose-length MAE improves 0.187 mm and nose-depth MAE 0.441 mm; alar-width and nasal-height changes are uncertain. Choosing two views for ratio lowers ratio error 3.460 pp but worsens whole and nose errors by 0.375 and 0.269 mm. The geometry-selected four-view subset has no clear advantage and slightly worse ratio.

The median remains behind the existing five-view scan-supervised dense correction on this cohort: 5.818 / 3.280 mm whole/nose error and 14.338% ratio APE versus 2.085 / 0.900 mm and 4.761%. This is a baseline-level lead, not a state-of-the-art result or a production recommendation. PLY and mesh-derived measurement outputs for the candidate medians are under `research-data/realdenseface-view-subset-scan-meshes/`; the machine-readable subject scores are in `research-data/realdenseface-view-subset-scan-ablation-scores.json`. Reproduce with `node research/run_realdenseface_view_subset_scan_ablation.mjs` and `python research/score_realdenseface_view_subset_scan_ablation.py`.

## Median-subset consensus plus scan-supervised dense correction

The experiment took the coordinate-wise median of 26 Face Studio reconstructions formed from every two-or-more-view subset, then applied a rank-50 PCA/ridge shape correction with projected five-view UVFaceFusion geometry cues. Hyperparameters were selected by five-fold subject-held-out validation across 232 RealDenseFace training identities. The pipeline writes a mesh and derives its measurements from that same mesh for every held-out subject. The first comparison pass used an older coordinate-only correction; the figures below replace that weaker comparator with the actual strongest existing five-view dense-cue model.

On 11 held-out RealDenseFace identities, the full-head symmetric score was 42.654 mm with 4.945% alar-width/intercanthal ratio MAPE. That full-head number is a coverage diagnostic, not a valid face-only score: the registered FLAME reference contains head surface outside the Face Studio face mesh. Its scan-to-prediction direction was 82.747 mm, versus 2.562 mm prediction-to-scan. Using the registered scan asset’s 4,245-triangle key-region subset, the new pipeline scored 13.208 mm and the strongest existing five-view dense-cue corrector scored 13.158 mm. The paired difference was +0.050 mm (95% subject-bootstrap CI −0.042 to +0.136), so this does not establish a gain. Within that subset, prediction-to-scan was 2.492 mm and scan-to-prediction was 23.925 mm; the remaining asymmetry means the key-region score also needs further mask-boundary review. Ratio MAPE was 4.945% versus 4.761%, a paired +0.185 percentage points (CI −0.404 to +0.776), also inconclusive and slightly favoring the existing model.

The raw median-of-subsets did lower ratio error from 14.950% to 14.338% against raw all-five-view fusion, but its whole and 12-point nose vertex errors were 5.818 and 3.280 mm versus 5.727 and 3.337 mm. Those are small tradeoffs against raw fusion; they do not supersede the dense-cue corrector. The corrected mesh nose-length APE was 1.913% versus 1.917% for the strongest existing correction, with paired CI −0.252 to +0.243 percentage points, so nose length was effectively unchanged. Alar-width, nasal-height, and nose-depth comparisons are also inconclusive. The point estimates and paired intervals are in `research-data/realdenseface-median-dense-correction-nasal-metric-comparison.json`.

Do not claim state of the art or a general advantage. This 11-subject in-domain result is a careful negative/inconclusive comparison. Reproduce with `python research/experiment_realdenseface_subset_median_dense_correction.py`, `python research/score_realdenseface_shape_correction_surface.py research-data/realdenseface-median-dense-correction-predictions.json research-data/realdenseface-median-dense-correction-surface-score.json`, and `python research/score_realdenseface_median_dense_correction_nasal_metrics.py`. The 11 mesh PLYs and mesh-derived measurements are in `research-data/realdenseface-median-dense-correction-meshes/` and `research-data/realdenseface-median-dense-correction-predictions.json`.



### Primary matched-vertex comparison against the strongest five-view model

Because the scan-mesh symmetric score includes unmatched surface and the key-region mask still has boundary asymmetry, the main candidate comparison uses the existing 468-point scan-mapped target with a shared, fixed four-anchor alignment. Each prediction is independently aligned to the same scan anchors; both are then compared to the same target vertices. This metric directly covers the reconstructed face topology and avoids treating unseen back-of-head surface as reconstruction error.

The median-subset correction has 2.165 mm mean whole-vertex error versus 2.085 mm for the strongest five-view dense-cue corrector. Its paired difference is +0.080 mm (95% subject-bootstrap CI +0.048 to +0.121); it was worse for all 11 subjects. On the 12-point nose group it scored 0.884 mm versus 0.900 mm (difference −0.016 mm, CI −0.047 to +0.016); eight subjects improved and three worsened, but the interval includes zero. Ratio MAPE is 4.945% vs. 4.761% (difference +0.185 pp, CI −0.411 to +0.770). Mesh-derived direct-scan measurement MAE differences (candidate minus baseline) were −0.042 mm for alar width, −0.033 mm for nose length, +0.031 mm for nasal height and −0.036 mm for depth; all four intervals include zero. So the experiment does not improve the joint objective. The tiny nose-group point gain is not reliable enough to offset the whole-face regression.

This correspondence metric is still based on scan-mapped 468-point targets rather than dense manual correspondence. Full-head and key-region point-to-surface scores are retained as sensitivity/coverage diagnostics. Reproduce the primary comparison with `python research/score_realdenseface_median_correction_correspondence.py`; output is `research-data/realdenseface-median-correction-correspondence-score.json`.

## Updated literature finding and next model direction

The live source check confirmed two decision-relevant papers. M3DFB decomposes mesh comparison into crop, alignment, correspondence, and correction steps; its synthetic-truth study reports that ICP-based estimates can alter top-five method rankings, with correlation as low as 0.41, while a nonrigid estimator reached above 0.90. Our current fixed-anchor comparison avoids free ICP, but that literature supports sensitivity analysis before making a leaderboard claim. [M3DFB paper](https://arxiv.org/abs/2505.18025), [code](https://github.com/sariyanidi/M3DFB).

Skullptor (CVPR 2026) combines camera-aware cross-view normal prediction with differentiable inverse-rendering mesh refinement. Its supplementary results also show why normal-map error cannot be used as a stand-in for mesh accuracy: Sapiens 2B has a 7.91-degree normal error on NPHM yet 6.76 mm depth error, and the authors link oversmoothed normals to missing detail. The paper notes broken-nose artifacts in some Multiface photogrammetry ground truth. Its official repository says the trained multi-view model uses private data and cannot be redistributed; the public DAViD model is a weaker backbone and must be downloaded manually. A local camera-conditioned normal model trained from scratch and differentiable FaceStudio mesh refinement were scored on RealDenseFace. Face-region error improved by 1.67 mm on all 11 complete validation meshes, while whole-scan error was tied; nasal-ratio MAPE improved over FaceStudio but remained worse than UVFaceFusion. Applying the same normal loss to a UV-corrected initialization regressed it. The result is an in-domain research gain under fixed-anchor scan alignment, not a phone-photo or overall frontier win. [Skullptor paper](https://arxiv.org/abs/2602.21100), [official code and model instructions](https://github.com/ubisoft/ubisoft-laforge-Skullptor).

Pixel3DMM is another relevant screen-space prior approach: its per-pixel UV and normal predictions constrain FLAME fitting, and the paper reports over 15% improvement over its strongest baseline for posed geometry on its own benchmark. This is not a transferable Face Studio score; the full fitting route requires the licensed FLAME2023 asset that is absent locally. On the reused 11-person RealDenseFace development cohort, the current matched 128x128 normal diagnostic found 39.27° mean angular error for Pixel3DMM versus 11.75° for the scan-trained generic-DINO decoder (paired difference +27.52°, 95% CI +22.72° to +33.04°; Pixel3DMM worse on all 11). Since this scores normals rather than meshes and the training signals differ, it is a reason to test the local decoder in a frozen mesh-refinement ablation, not a claim that Pixel3DMM is generally inferior. Full protocol and caveats: `docs/PIXEL3DMM_NORMALS_PILOT.md`. [Pixel3DMM paper](https://arxiv.org/abs/2505.00615), [official code](https://github.com/SimonGiebenhain/pixel3dmm).

## Rank-100 dense-cue correction sweep (new in-domain improvement)

The previous dense-cue corrector fixed the PCA correction rank at 50. I expanded training-only selection to a 60-setting subject-held-out grid: three input modes, PCA ranks 25/50/75/100, and ridge penalties 0.1/1/10/100. Selection was done with five folds over 232 RealDenseFace train identities. The rank-100, ridge-100 coordinate-plus-dense-shape model was selected both by lowest whole-vertex training-CV error (2.877 mm) and by lowest 12-point nose error among settings within 0.10 mm of that best whole-face CV value (nose 1.315 mm); it also won the corresponding ratio-constrained secondary selection. The 11 validation identities were not used to select the model.

Compared with the existing five-view rank-50 dense-cue correction, evaluated on the same scan-mapped 468 vertices after identical four-anchor alignment, the rank-100 candidate reduced whole-face mean error from 2.085 to 2.005 mm (paired change −0.080 mm, 95% subject-bootstrap CI −0.133 to −0.021; improved 9/11 subjects). The 12-point nose error fell from 0.900 to 0.769 mm (−0.131 mm, CI −0.203 to −0.040; improved 10/11). Alar-width ratio MAPE fell from 4.761% to 4.225% (−0.536 pp), but its CI crossed zero (−2.055 to +1.070; improved 7/11). Thus geometry and nose-group gains are supported within this small in-domain holdout; ratio gain remains uncertain.

Against the matched five-view UVFaceFusion surface mapped to Face Studio topology and evaluated using the same targets, rank-100 scored 2.005 vs. 6.447 mm whole error, 0.769 vs. 3.748 mm nose-group error, and 4.225% vs. 8.064% ratio MAPE. Paired intervals favored rank-100 on all three metrics in this cohort. This is an apples-to-apples local validation comparison, not a claim of general superiority: the candidate is supervised on 232 scans from the same capture family, has not yet passed an independent scan-domain transfer test, and the target correspondence is scan-mapped rather than a clinical annotation.

The selected candidate exports both 468-point PLY meshes and measurements derived from those meshes for all 11 holdout subjects. Reproduce with `python research/experiment_realdenseface_dense_cue_multiobjective_sweep.py`. The training-CV grid, configurations, per-subject paired results, and mesh paths are in `research-data/realdenseface-dense-cue-multiobjective-sweep.json`; meshes are under `research-data/realdenseface-dense-cue-multiobjective-meshes/`. Keep this research-only until external transfer and independent annotation checks are complete.

## Matched two-view rank sweep and frozen 3dMDLab transfer

To test whether the rank-100 finding depends on the five-view condition, I ran the same 60-setting mode/rank/ridge sweep using the exact two-view RealDenseFace train and validation inputs. Training-only five-fold selection again chose `coordinates_plus_dense_shape`, rank 100, ridge 100. On the 11 held-out RealDenseFace scans, it reduced corresponding whole-vertex error from 2.385 to 2.304 mm (paired −0.081 mm, 95% CI −0.118 to −0.043) and 12-point nose error from 0.991 to 0.916 mm (−0.075 mm, CI −0.127 to −0.023) versus the earlier two-view dense corrector. Its ratio MAPE was slightly worse, 5.689% vs. 5.516% (paired +0.173 pp, CI −0.781 to +1.208). Against two-view UVFaceFusion mapped to the same Face Studio topology, rank 100 was lower on whole and nose vertex error; its ratio advantage was uncertain (CI crossed zero).

The frozen rank-100 model was then applied to the four-person 3dMDLab pilot using the same two photos supplied to the existing Face Studio/UVFaceFusion two-view comparison. No 3dMDLab scans were used for training or selection. Transfer failed geometrically: nose-region surface error was 10.604% IWD vs. 8.146% for raw Face Studio (+2.458, 95% CI +1.673 to +3.081), and central-face error was 27.223% vs. 21.010% (+6.213, CI +3.776 to +8.650). Ratio MAPE was 8.602% vs. 6.824% raw (+1.777 pp, CI −1.972 to +6.531). It also regressed against the prior frozen two-view correction on nose error by +0.372 %IWD (CI +0.177 to +0.569) and ratio MAPE by +1.394 pp (CI +0.194 to +3.223).

This is an independent scan-domain warning, not a reason to discard the held-out RealDenseFace result. It shows that increasing correction rank can improve in-domain mesh and nose geometry while worsening transfer to a different capture system. Do not deploy this model or describe it as broadly better. Full training-CV grid, validation PLYs, four external PLYs, and per-subject results are in `research-data/realdenseface-two-view-dense-cue-rank-sweep.json`; reproduce the rank sweep with `python research/experiment_realdenseface_two_view_dense_cue_rank_sweep.py` and the transfer score with `python research/score_3dmdlab_face_studio_surface.py`.

## Frozen five-view rank-100 transfer to Multiface

To check whether the five-view rank-100 correction transfers to a separate
capture system, I applied the already-selected RealDenseFace model
(`coordinates_plus_dense_shape`, rank 100, ridge 100) to the exact saved
five-view Face Studio replays for six eligible Multiface subjects. The model
was refit only on the 232 RealDenseFace training scans; no Multiface scan or
annotation was used for fitting or selection. The UVFaceFusion dense-shape
cue was formed from the corresponding saved five-view UVFaceFusion output.
All six corrected meshes were exported as PLY, with alar width, nose length,
nasal height, nose depth and ratios computed from each candidate mesh.

The external reference supports only alar width divided by inner-canthal
distance: its four endpoints were manually marked in separate calibrated
annotation views, not in the reconstruction input views. On these six
subjects, raw Face Studio ratio MAPE was 10.225%; the frozen rank-100
candidate was 10.808% (candidate minus raw +0.583 percentage points, paired
subject-bootstrap 95% interval −4.026 to +4.941; two improved and four
worsened). This small sample does not establish a reliable difference, and
the point estimate favors raw Face Studio. It is a negative transfer signal
for the candidate, not evidence that the candidate is broadly better.

This test does not score full mesh surface error: the available Multiface
fixed-frame scorer registers the UVFaceFusion/VGGTFace dense topology through
their saved dense UV correspondences, which the corrected 468-point Face
Studio topology does not share. Nor does this external cohort provide
ground-truth nose length, height or depth. Thus the new experiment verifies
that a mesh and its measurements travel together, but it does not satisfy the
joint external geometry-and-measurement success criterion. Keep the candidate
research-only. Reproduce with `node
research/run_realdenseface_rank100_multiface_transfer.mjs` and `python
research/score_realdenseface_rank100_multiface_transfer.py`; per-subject
scores are in `research-data/realdenseface-rank100-multiface-transfer-score.json`
and PLYs are in `research-data/realdenseface-rank100-multiface-meshes/`.

## Literature update after the external transfer result

The latest source check points away from another unrestricted shape
regressor. Skullptor's method predicts normals jointly across views and
weights frontal, directly observed surface regions more strongly than
grazing-angle predictions before optimizing a mesh. This provides a concrete
next hypothesis: improve capture-domain robustness by fitting one mesh to
view-conditioned geometric evidence with per-pixel visibility/confidence,
then calculate the measurements from that fitted mesh. The authors' evidence
comes primarily from a 10-view light-stage setting; it does not establish
performance for Face Studio's casual five images. The published method is
therefore an architectural lead, not a score to transfer. [Paper](https://arxiv.org/abs/2602.21100)
and [official implementation](https://github.com/ubisoft/ubisoft-laforge-Skullptor).

The supplementary analysis also reports that a strong normal predictor can
still produce poor geometric depth when its normals are oversmoothed. So a
normal loss alone must not be the success metric; the next experiment needs
held-out scan surface error and nasal distances from the resulting mesh.
The project describes the multi-view trained checkpoint as unavailable for
redistribution, so direct reproduction is gated on access to an authorized
checkpoint. The open DAViD backbone is an option only after its model access
and license are reviewed.

M3DFB's benchmark analysis reinforces another protocol requirement: ICP can
change relative method rankings, which is why the Face Studio comparison must
keep fixed-frame or explicitly fixed-anchor scoring as its primary geometry
result and report looser ICP metrics only as sensitivity analyses.
[M3DFB](https://arxiv.org/abs/2505.18025).

The selected next research direction is thus a camera/visibility-conditioned
mesh refinement with scan-supervised optimization on training identities,
followed by frozen external evaluation. Its falsification rule is unchanged:
it must reduce held-out scan geometry error and preserve or improve scan-
derived nose measurements, while avoiding alignment that can absorb the
errors being scored.

## UVFaceFusion-native correction experiment

I tested a more directly matched correction: train the scan-supervised shape
mapping on the UVFaceFusion surface mapped to Face Studio's 468-point
topology, then infer the corrected 468-point mesh and all measures from that
output. Five-fold subject-held-out CV on the 232 RealDenseFace training scans
selected PCA rank 100 and ridge 10 by whole-vertex error. No Multiface data
was used for model selection.

On the 11 RealDenseFace validation scans, the candidate scored 2.318 mm
whole-vertex error and 0.976 mm on the 12-point nasal group, against 6.447 mm
and 3.748 mm for mapped UVFaceFusion. Ratio MAPE was 5.395% against 8.064%;
the paired ratio interval narrowly crossed zero (−5.314 to +0.027 percentage
points), so the held-out geometry gain is supported but the local ratio gain
is not conclusive at this sample size.

On six independent Multiface subjects, the frozen candidate reduced the
manually marked nose-width/inner-eye ratio MAPE to 5.275%, from 8.500% for
UVFaceFusion and 9.901% for raw Face Studio. Against UVFaceFusion, the paired
difference was −3.225 percentage points (95% subject-bootstrap interval
−4.876 to −1.892); it improved all six subjects. Against raw Face Studio the
change was −4.625 points (interval −8.899 to +0.041), so this six-person
comparison remains uncertain.

The same model did not preserve UVFaceFusion's independent nasal surface
accuracy. For the four Multiface identities with locally staged neutral scan
meshes, a fixed four-landmark alignment and predeclared central nasal ROI
gave 2.635 mm symmetric surface error for the candidate versus 1.691 mm for
UVFaceFusion (candidate +0.944 mm, 95% paired interval +0.694 to +1.222;
worse on all four). Thus this is a mesh-plus-measurement output with better
external ratio accuracy, but it still fails the joint geometry-and-ratio
criterion. The ROI is a fixed-landmark diagnostic rather than a whole-face
leaderboard; two other Multiface subjects have landmark references but their
scan archives are not staged locally.

Two follow-up combinations were tested and rejected. The AST-Face plus
RealDenseFace mixed correction alone gave 1.408% ratio MAPE on the same six
subjects but 2.714 mm nasal ROI error on the four scans. Applying its mesh
displacement to the UVFaceFusion surface worsened ratio MAPE to 17.330% and
nasal ROI error to 2.820 mm. This shows that a correction learned on one base
mesh does not transfer as a reusable displacement onto another mesh.

Reproduction commands are `python
research/experiment_uvfacefusion_native_mesh_correction.py`, `python
research/score_mixed_vs_rank100_multiface_mesh_transfer.py`, and `python
research/score_multiface_fixed_anchor_nasal_surface.py`. Full CV results,
paired score rows, measurements and PLY paths are in
`research-data/uvfacefusion-native-mesh-correction-results.json`,
`research-data/mixed-vs-rank100-multiface-mesh-transfer.json`, and
`research-data/multiface-fixed-anchor-nasal-surface-score.json`.

The next hypothesis is a locally constrained nasal refinement on top of the
UVFaceFusion mesh: hold non-nasal geometry close to the strong scan baseline,
learn only scan-supervised nose-region displacements, and regularize their
boundary with a Laplacian or smooth falloff. Select the region and regularizer
using training-only folds. Reject it if frozen external nasal surface error
does not improve without losing the measured ratio gain.

## Local alar endpoint refinement and camera-frame recheck

The local nasal Gaussian gate did not select a truly local deformation.
Training-fold selection chose a broad `1.0 IOD` radius with full correction;
its validation error remained worse than the un-gated native correction. I
then tested a more targeted operation: use the scan-corrector's predicted
ratio, change only alar width, and distribute that displacement smoothly
around the two alar endpoints. Five-fold OOF selection chose a `0.30 IOD`
falloff and 75% of the predicted ratio change, while constraining whole-vertex
OOF error to be within 0.10 mm of unmodified UVFaceFusion.

On 11 RealDenseFace validation identities, the candidate changed whole-vertex
error from 6.447 to 6.379 mm (−0.068 mm, CI −0.147 to +0.006), nose-12 error
from 3.748 to 3.695 mm (−0.053 mm, CI −0.105 to −0.003), and ratio MAPE from
8.064% to 5.626% (−2.438 percentage points, CI −4.473 to −0.414). This is a
held-out in-domain gain on nasal vertices and ratio, with no clear whole-face
change.

On the six Multiface ratio subjects, the frozen candidate scored 6.089% MAPE
versus 8.500% for mapped UVFaceFusion (−2.411 points, paired 95% interval
−3.609 to −1.411, six of six improved). The surface check needs an alignment
qualification: an earlier four-landmark alignment used the same alar points
that the method changes and reported a near-tie. That result is superseded.
I re-registered each candidate through official camera matrices and dense
UV correspondences outside the nose/eye evaluation region, then applied the
same transform to every candidate. On the four locally accessible scan
subjects, for the same 468-point topology, nasal-region surface error was
3.111 mm for mapped UVFaceFusion and 3.171 mm for the selected candidate.
The paired increase was +0.060 mm (95% interval +0.023 to +0.130; worse on
all four). Against the original higher-resolution UVFaceFusion surface, the
gap is larger because the candidate has only 468 vertices; this is reported
as a separate topology/density comparison, not conflated with the matched
topology score.

An exploratory external correction-strength curve shows the expected trade:
at 10% correction, Multiface ratio MAPE is 8.179% and same-topology nasal
surface error rises 0.007 mm; at 25%, 7.696% and +0.017 mm; at 50%, 6.893%
and +0.037 mm; at the training-selected 75%, 6.089% and +0.060 mm. The
candidate with 100% correction reaches 5.285% MAPE but raises the surface
error by 0.082 mm. These alternative strengths were inspected on the external
cohort after the 75% model had been selected, so they are sensitivity results,
not confirmation or a basis to promote a different beta.

This remains a tradeoff rather than a strict two-metric win. The selected
candidate improves measured nose width while slightly worsening fixed-frame
nasal geometry on the small external scan cohort. The next independent test
should use a view-count-matched two-view RealDenseFace-trained corrector on
the accessible iBUG 3dMDLab two-view scans, where both scan geometry and
official scan-derived ratio references are available. Any method choice from
Multiface must remain frozen for that test.

## Two-view 3dMDLab frozen test and metric literature update

The two-view correction was fit and selected only from the 232-subject
RealDenseFace training split. The 11-subject RealDenseFace validation split
was also kept separate from the 3dMDLab transfer cohort. The frozen model
selected PCA rank 75/ridge 10 and local alar adjustment sigma 0.60 IOD/beta
1.00. It produced a 468-vertex PLY for every validation and external subject;
all listed measurements are recomputed from each exported mesh.

On the 11 RealDenseFace validation subjects, mean whole-vertex error was
10.374 mm for the candidate and 10.307 mm for mapped UVFaceFusion; 12-point
nose error was 6.355 mm for both. Ratio MAPE was 6.157% versus 7.626%. This
is an in-domain ratio improvement paired with essentially unchanged nose
vertex error and slightly worse whole-face error.

On the four independent iBUG 3dMDLab subjects (two photos and two scan
references per subject), candidate ratio MAPE was 8.357%, mapped UVFaceFusion
was 9.410%, and raw Face Studio was 6.824%. Candidate-minus-UVFaceFusion was
−1.053 percentage points (95% subject-bootstrap CI −4.713 to +2.607; 2/4
subjects improved). Candidate-minus-raw-Face-Studio was +1.532 points (CI
−2.615 to +6.526; only 1/4 improved). This does not establish a reliable
external ratio advantage.

Using the scan-landmark-initialized fixed rigid alignment and a scan-defined
central-face surface mask, the normalized symmetric surface score was 18.974
%IWD for the candidate, 18.921 %IWD for mapped UVFaceFusion, and 20.871 %IWD
for raw Face Studio. Candidate-minus-UVFaceFusion was +0.053 %IWD (95% CI
−0.014 to +0.100; 1/4 improved). Geometry is effectively tied with UVFaceFusion
in this small pilot, and the candidate does not outperform raw Face Studio
on ratio.

The research literature supports keeping these metrics separate. NoW reports
scan-to-mesh distance after landmark initialization and a subsequent ICP
alignment, with distinct scale-invariant and metric leaderboards. REALY
reports region-aware normalized errors for nose, mouth, forehead, and cheek.
M3DFB warns that alignment/correspondence choices can change method ranking,
and reports particularly poor ranking behavior for common ICP-based error
estimators. Therefore this study uses fixed scan-landmark initialization as
its primary transfer geometry score, reports IWD normalization and face mask
explicitly, and treats any future ICP-refined number as a secondary sensitivity
analysis. It does not claim comparability with official NoW or REALY leaderboard
values because the datasets, crop, topology, and protocol differ. Sources:
[NoW evaluation](https://now.is.tue.mpg.de/), [REALY paper](https://arxiv.org/abs/2203.09729),
[M3DFB paper](https://arxiv.org/abs/2505.18025).

Research decision: do not promote the local alar correction as a general
improvement yet. It nudges ratio toward ground truth versus UVFaceFusion on
this four-person cohort but not versus raw Face Studio, while surface geometry
is a tie. The next useful development step is a broader scan-supervised nasal
shape model that predicts bridge, tip, and alar geometry jointly, with a
training-only multi-objective selection rule and a larger untouched scan cohort.
The independent unit must remain the person, not multiple captures of the same
person. Reproduce with `python
research/experiment_two_view_uvfacefusion_native_alar_3dmdlab.py`; the full
per-scan measurements and metrics are in
`research-data/two-view-uvfacefusion-native-alar-3dmdlab-results.json`.

I also added scan-landmark nose-length, nasal-height and tip-protrusion errors
using the project's existing bridge-root/pronasale/subnasale template transfer.
Mean absolute errors normalized by IWD were 55.95/27.72/30.86 %IWD for the
candidate, 56.22/28.02/30.82 for mapped UVFaceFusion, and 46.13/12.03/22.00
for raw Face Studio. This warns that the ratio-oriented correction does not
solve the broader 3D nose-shape complaint. Because these are transferred sparse
landmark dimensions and the cohort has only four people, they are supplementary
diagnostics; the scanned-surface metric remains the stronger surface evidence.


### Two-view nasal reprojection ablation and 3dMDLab transfer (23 Dec 2026)

The frozen two-view experiment uses original RealDenseFace views 0 and 4, with all settings selected on 232 training scans before scoring 11 held-out identities. Its selected prior/smoothness/nasal-weight configuration was 100 / 1 / 9. Whole-face fixed-anchor error improved over raw Face Studio by 0.159 mm (paired 95% CI [−0.295, −0.006]); 12-point nose error improved 0.156 mm but its interval crossed zero. Width/IWD MAPE changed −2.32 pp with a CI that crossed zero. Nose-length APE worsened 2.28 pp (CI [+1.17, +3.29]) while nasal-height APE improved 1.66 pp with a near-zero upper CI (−0.05). This is not a joint win against raw Face Studio. All five held-out paired metrics favored the fit over mapped UVFaceFusion, but the scope is the controlled 11-person RealDenseFace split.

I froze that setting and transferred it to the four-person/two-photo 3dMDLab cohort. Cameras were estimated from UVFaceFusion-mapped non-nasal correspondences after alignment into the frozen Face Studio frame; external scan labels were excluded. The first transfer exposed a unit mismatch and failed dimensional sanity checks; it was rejected. After correcting UVFaceFusion's normalized mesh scale before camera estimation, outputs passed the nasal-width and finite-coordinate guards. The external candidate regressed: width/IWD MAPE 9.74% versus raw Face Studio 6.82% and UVFaceFusion 9.20%; nasal surface error 8.82 %IWD versus 8.15% and 7.48%; whole-face error 21.65 %IWD versus 21.01% and 18.02%. Candidate-minus-UVFaceFusion nasal-surface change was +1.34 %IWD (95% subject-bootstrap CI [+0.56, +2.23]). Nose-length error improved by point estimate but had a broad interval crossing zero. Keep this method rejected for general two-view transfer.

Reproducers: `research/experiment_realdenseface_two_view_nasal_reprojection.py`, `research/transfer_two_view_reprojection_to_3dmdlab.py`, and `research/score_3dmdlab_face_studio_surface.py`. Detailed data: `research-data/realdenseface-two-view-nasal-reprojection.json`, `research-data/3dmdlab-two-view-nasal-reprojection-transfer.json`, and `research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json`.

The external camera experiment adds evidence that the failure is not fixed by imposing a shared focal scale. The common-focal variant passed physical-width checks for only three of four subjects; one generated a 25.17 cm nasal width and was rejected before export. The independent-focal candidate also remained a clear regression against UVFaceFusion on nasal surface distance. We need stronger two-view camera/shape inference or more external scan cases before claiming this refinement improves nose reconstruction.
