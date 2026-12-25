# UVFaceFusion and VGGTFace benchmark

The dense evaluation uses the same 97-subject AST-Face manifest as the sparse comparison. Each official preprocessor receives the five RGB replays for that subject in their recorded view order. The frozen JSON stores the SHA-256 of all 485 images and of the baseline manifest. Reported coverage counts completed meshes and scored ratios. A template smoke test or a successful dependency build does not count as a model prediction.

## Run protocol

The scripts expect the pinned upstream revisions under `research-data/UVFaceFusion`, `research-data/vggtface`, and Pixel3DMM under `research-data/pixel3dmm`. `run_dense_benchmark.py --prepare-only` stages the frames and verifies the official repository revision. The runtime harness invokes each project's own preprocessing and reconstruction entry points. On Windows the VGGTFace wrapper removes an unused PyTorch3D import after verifying the pinned source has no calls to the imported function. UVFaceFusion uses the official GPU rasterizer.

The CUDA 12.8 components were installed locally from NVIDIA archives. The rasterizer built and rasterized a CUDA test triangle on the RTX 5050. A five-image VGGT architecture smoke test ran the depth and camera heads at 518 × 518 and peaked at 8,060 MiB of Torch allocations. Disabling autocast weight caching reduced the checked peak to 6,339 MiB and gave identical camera encodings in that test. These software tests used random initialization. The VGGTFace harness uses PyCOLMAP 3.11.1 and registers images through the reconstruction API. Its published track conversion and bundle adjustment passed a five-camera synthetic check.

VGGTFace uses the Facer replacement scripts supplied by Pixel3DMM to retain its published `bbox_scale_factor=1.25` argument. UVFaceFusion uses the ordinary Facer path. The Pixel3DMM loader skips an extra DINO initialization download because the published UV checkpoint already contains the encoder. It checks that every encoder parameter is restored. If the default face detector returns zero detections, the harness retries that image at confidence 0.65 and requires exactly one detection. The matched results include a separate analysis that excludes any subject requiring this fallback. The logged detector check found that VGGTFace needed it for subject 62, view 4.

```powershell
python research/fetch_dense_weights.py
python research/fetch_dense_weights.py --only face_parsing.farl.celebm.main_ema_181500_jit.pt --directory research-data/dense-torch-cache/hub/checkpoints
python research/fetch_dense_cuda.py
python research/fetch_dense_cuda.py --headers-only
& research/build_dense_cuda.ps1 -PythonPath research-data/dense-cuda-build-venv/Scripts/python.exe
$python = 'research-data/dense-cuda-build-venv/Scripts/python.exe'
$env:PATH = "$(Join-Path (Get-Location) 'research-data/dense-cuda/bin');$env:PATH"
& $python research/run_dense_benchmark.py uvfacefusion --subjects 0 --preprocess-only
& $python research/run_dense_benchmark.py vggtface --subjects 0 --preprocess-only
& $python research/run_dense_benchmark.py uvfacefusion --subjects 0
& $python research/run_dense_benchmark.py vggtface --subjects 0
& $python research/run_dense_benchmark.py uvfacefusion
& $python research/run_dense_benchmark.py vggtface
& $python research/score_dense_benchmark.py
```

The tooling records mesh coverage, empty preprocessing masks, upstream logs, model checkpoint hashes, and per-subject ratio estimates. The scorer rejects unexpected vertex topology and leaves unsuccessful subjects out of paired summaries, with their identities and coverage disclosed. It exits with an incomplete status unless both models have 97 scored subjects. Matching the same subjects matters because a model that fails on difficult images can appear more accurate among its successful outputs. [UVFaceFusion](https://github.com/grignarder/UVFaceFusion) · [VGGTFace](https://github.com/grignarder/vggtface)

The Windows environment uses Python 3.11.0, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, NumPy 2.4.6, SciPy 1.17.1, OpenCV 4.11.0.86, Open3D 0.19.0, libigl 2.6.3, scikit-learn 1.9.1, scikit-image 0.26.0, trimesh 5.2.5, PyCOLMAP 3.11.1, Large Steps 0.2.2, cholespy 2.2.0, Lightning 2.6.6, timm 1.0.32, OmegaConf 2.4.0, and einops 0.8.2. Facer is pinned to `ddd35c76ff840174b8a5403ad1c1255e37b8782b` and nvdiffrast to `253ac4fcea7de5f396371124af597e6cc957bfae`. Model evaluation uses seed 2718. The paired bootstrap uses seed 2719 and resamples subjects 10,000 times. The UVFaceFusion code executes the authors' released base-resolution reconstruction.

## Measurement readout

The official models output meshes. They do not output facial ratios. Four points were specified on the official UVFaceFusion canonical template before reviewing any predicted meshes. They represent the outer nasal wings and the inner eye corners. The scorer projects those fixed locations onto the template and stores each location as a triangle with barycentric weights. For VGGTFace it transfers the same anatomical locations using the shared UV parameterization and accounts for its template subdivision and mouth pruning. The ratio uses Euclidean distances in the output mesh coordinate system. Global scale cancels.

The canonical template smoke test gave ratios of approximately **1.006** and **0.869** for the two differently shaped templates. Visual inspection placed the transferred endpoints on the inner eyelid junctions and outer wings of both templates. These scores characterize the template shapes. The benchmark needs the per-subject meshes to measure accuracy. The readout still uses template correspondences as a proxy for expert anatomical labeling. [FaceBase landmark definitions](https://www.facebase.org/resources/human/facial_norms/notes/)

## Official model results

Both official models produced and scored all 97 meshes. On the full cohort, UVFaceFusion measured **6.56% MAPE** and VGGTFace **27.15%**. Original Face Studio using its cached detections measured **14.20%**. The paired comparison below uses the 96 subjects for which the original Face Studio detector also completed all five views from the same saved PNGs.

This 97/97 result was rerun after installing the missing Windows dependency
`PyCOLMAP 3.11.1`; both `coverage.json` files report no missing subjects or
inference errors. The historical replay metadata contained an older manifest
hash, but all 485 per-image SHA-256 values matched the frozen dense inputs, so
the scorer recorded this as a metadata warning rather than treating it as a
different image set.

| Method | MAPE | Change vs. original | Relative change | Within 5% |
|---|---:|---:|---:|---:|
| Original Face Studio | 14.21% | Reference | Reference | 3.13% |
| Face Studio + AST-trained graph refiner (7-fold CV) | 8.35% | −5.87 pp | −41.27% | 27.08% |
| Face Studio + multiplicative calibration | 3.70% | −10.51 pp | −73.96% | 67.71% |
| Face Studio + crops without edits | 3.47% | −10.75 pp | −75.61% | 72.92% |
| UVFaceFusion | 6.57% | −7.65 pp | −53.81% | 31.25% |
| VGGTFace | 27.34% | +13.13 pp | +92.36% | 1.04% |
| UVFaceFusion + fold calibration | 3.21% | −11.00 pp | −77.41% | 79.17% |
| VGGTFace + fold calibration | 10.49% | −3.73 pp | −26.22% | 53.13% |
| MICA + five-mesh mean | 12.94% | −1.28 pp* | −9.0%* | 1.03% |

\* MICA completed all 97 AST-Face sets, whereas the exact-frame Face Studio
intersection above contains 96 subjects. The difference is therefore shown
only as context, not as a paired significance claim. MICA is a published
single-image model adapted here by averaging five neutral predictions; it is
not a native five-view reconstruction model. The full output is
`research-data/dense-benchmark/mica-ast-ratio.json`, produced by
`research/score_mica_ast.py` after the official replay in
`research/run_mica_multiface.py`.

The graph-refiner row is a subject-disjoint seven-fold CV result on the same
96 complete Face Studio sets. Each fold trains only on its training identities;
the model is not evaluated on the two detector-incomplete subjects. Its full
mesh and bootstrap output is `research-data/ast-face-graph-refiner-cv.json`.
The visual summary is `research-output/ast-graph-cv-comparison.png`, generated
by `research/plot_ast_graph_cv.py`.

The two dense calibration rows apply the same fold-trained multiplier used in Face Studio. These are additional fitted variants. Raw UVFaceFusion reduced MAPE by 7.65 points versus original Face Studio (paired 95% interval 6.14–9.15 points). Raw VGGTFace increased it by 13.13 points (10.52–16.03). Calibrated UVFaceFusion had the lowest observed mean error. Its 0.25-point advantage over the crop correction had a 95% paired interval from −0.35 to +0.86 points in the direction of improvement. Excluding subject 62, which needed a lower RetinaFace threshold for one VGGTFace view, yielded 6.59% for UVFaceFusion, 27.31% for VGGTFace, and 3.21% for calibrated UVFaceFusion on 95 sets.

| Official implementation | Preprocessing for 485 images | Reconstruction for 97 sets |
|---|---:|---:|
| UVFaceFusion | 231.2 s | 2,110.6 s |
| VGGTFace | 243.2 s | 975.6 s |

These local times include process startup and repeated model loading across batches. The authors' published timings use a different GPU and capture protocol. UVFaceFusion lifts point maps into canonical UV coordinates and runs a learned fusion network. VGGTFace uses 2D UV correspondences, bundle adjustment, and iterative mesh fitting. Both use VGGT and Pixel3DMM. [UVFaceFusion paper](https://arxiv.org/abs/2607.18798) · [VGGTFace paper](https://arxiv.org/abs/2511.20366)

Across the full 97, UVFaceFusion's mean ratio was 0.993 and its prediction-to-reference correlation was 0.580. VGGTFace's mean ratio was 0.813 and its correlation was 0.073. The reference mean was 1.060. The canonical templates alone gave 5.76% and 17.84% MAPE, respectively. UVFaceFusion captured some subject-level variation while systematically underestimating the ratio. Its held-out calibration corrected much of that bias. VGGTFace had weaker subject-level agreement even after calibration. The measurement combines mesh geometry and placement of the four transferred anchors. An independent anatomical readout is needed to apportion their effects.

`research-data/dense-benchmark/all/matched-frames.csv` contains all metrics, changes, and the paired MAPE intervals. The same directory contains `matched-frames.png`, the machine-readable results, the mapping of landmarks to triangles, and the [alternate reference checks](EXTERNAL_RATIO_VALIDATION.md).

### Additional AST surface diagnostic

The AST archive also contains the original standardized OBJ surfaces. I ran an
explicit exploratory diagnostic against those files: each official output was
sampled to 12,000 points, isotropically scale-normalized, aligned with trimmed
rigid ICP, and scored with symmetric nearest-neighbor distance. This removes
pose and scale ambiguity and is therefore **not** a replacement for a true
scan-to-mesh benchmark; it is reported only as a topology-independent sanity
check.

| Method | Subjects | Mean Chamfer L1 | Median | P90 | Mean Chamfer L2 |
|---|---:|---:|---:|---:|---:|
| UVFaceFusion | 97 | 0.613 mm | 0.612 mm | 0.696 mm | 0.831 mm |
| VGGTFace | 97 | 1.818 mm | 1.853 mm | 1.986 mm | 2.360 mm |

The machine-readable output is `research-data/dense-benchmark/ast-surface-
diagnostic.json`, generated by `research/score_dense_surface_ast.py`. Because
ICP can absorb systematic pose, scale, and some shape error, these values must
not be compared directly with published NoW or NeRSemble numbers.

I repeated the same diagnostic on three real-photo Multiface holdout subjects
with synchronized tracked neutral meshes extracted from the release. Those
tracked meshes are metric millimetres, so the output units were converted by
the fitted isotropic scale before scoring:

| Method | Subjects | Mean Chamfer L1 | Median | P90 | Mean Chamfer L2 |
|---|---:|---:|---:|---:|---:|
| UVFaceFusion | 3 | 27.807 mm | 27.824 mm | 28.114 mm | 36.885 mm |
| VGGTFace | 3 | 14.331 mm | 14.167 mm | 14.581 mm | 21.285 mm |

This is a **three-subject real-photo pilot**, not a statistically powered
benchmark. It is useful because it changes the ordering seen on AST-Face and
shows that domain transfer affects full-surface geometry differently from the
four-point ratio. The raw output is
`research-data/dense-benchmark/multiface-surface-diagnostic.json`, generated by
`research/score_multiface_dense_surface.py` after
`research/extract_multiface_reference_surfaces.py`.

The same extraction was extended to two Multiface expansion subjects and two
common subjects in the fresh-v1 cohort (one fresh-v1 subject was excluded
because VGGTFace had no output mask for its fifth view). The per-cohort results
were:

| Cohort | Common subjects | UVFaceFusion mean L1 | VGGTFace mean L1 |
|---|---:|---:|---:|
| Holdout | 3 | 27.807 mm | 14.331 mm |
| Expansion | 2 | 28.272 mm | 15.406 mm |
| Fresh-v1 | 2 | 27.919 mm | 14.355 mm |
| **Pooled pilot** | **7** | **27.972 mm** | **14.645 mm** |

The paired VGGTFace−UVFaceFusion difference was −13.326 mm with a subject
bootstrap 95% interval of [-13.907, -12.819] mm. This interval is only for the
seven-row ICP-normalized pilot; it must not be generalized to a population or
compared directly with NoW/NeRSemble metrics. Outputs are in
`research-data/dense-benchmark/multiface-surface-summary.json` and the three
cohort JSON files.

### Fixed-frame Multiface diagnostic

To avoid ICP absorbing shape error, I additionally registered the UVFaceFusion
mesh only through the official Multiface camera matrices and its saved dense
UV correspondences, then measured symmetric sampled Chamfer directly in the
tracked-mesh frame. No post-hoc rigid alignment or scale normalization was
applied after this camera registration. Seven rows were valid across the
holdout, expansion and fresh-v1 cohorts (fresh-v2 had insufficient valid
non-target correspondences). UVFaceFusion had pooled mean Chamfer L1 **13.537
mm**, median **13.089 mm**, and p90 **15.850 mm**. Median reprojection error for
the valid rows was 3.04–6.62 pixels. This is a stricter external diagnostic,
but it remains limited by the camera-registration correspondence convention
and is not a large fixed-frame scan benchmark.

I attempted the identical fixed-frame registration for VGGTFace after
resampling its 518-pixel masks to the 512-pixel UV grid. All available VGGTFace
Multiface rows failed the predeclared minimum of eight valid multiview
non-target correspondences, so no VGGTFace fixed-frame number is reported.
This is an incomplete reproduction, not a favorable or unfavorable VGGTFace
result.

## Face Studio on identical PNGs

MediaPipe read the same saved PNG files and the replay recorded their hashes. It missed one view for subject 80. The comparison has 96 complete Face Studio subjects, with the historical 97-subject cached result kept as a sensitivity analysis. Training uses the original subject fold assignment, omitting the one failed case, and selects regularization only inside the training folds. Synthetic edits and lighting variants remain in training folds. The held-out inputs are the five unedited PNGs.

| Method | MAPE | P90 error | Change from original |
|---|---:|---:|---:|
| Original | 14.21% | 20.81% | Reference |
| Multiplicative calibration | 3.70% | 7.72% | −10.51 pp |
| Crops without edits | 3.47% | 7.07% | −10.75 pp |
| Crops with absolute loss and edits | 3.49% | 7.08% | −10.72 pp |
| Crops with lighting pairs | 3.48% | 7.22% | −10.74 pp |
| Crops with geometry and lighting pairs | 3.58% | 7.22% | −10.63 pp |

The crops-without-edits model reduced MAPE by 75.61% relative to the original. The paired bootstrap interval for its absolute improvement was 9.62 to 11.81 percentage points. Its MAPE advantage over multiplicative calibration was 0.23 points by subtraction of the aggregate estimates. The ablations against crops with absolute loss have intervals crossing zero. See `research-data/ratio-comparison-exact/` for the per-fold models, paired uncertainty, and additional metrics.

Repeating the fit with subject split seed 31415 gave 3.68% MAPE for multiplicative calibration, 3.72% for crops without edits, 3.56% for crops with absolute loss and edits, and 3.50% for crops with lighting pairs. The ranking of individual crop variants changed. The exact-frame browser timings had medians of 79.4 ms for five CPU detections, 26.4 ms for fusion and measurement, and 0.5 ms to extract all correction crops. These stage timings exclude PNG reading and browser startup.

```powershell
node research/render-ratio-data.mjs 'C:/Program Files/Google/Chrome/Application/chrome.exe' --exact-frames
python research/ratio_experiment.py --exact-replay
```

## What to improve in the ratio estimator

The new component diagnostic reuses the original predictions, reference widths, and subject folds. The average relative error was **+1.08% for nasal width** and **−11.43% for inner-eye distance**. These are distances in the registered-mesh scale, so the apparent millimetres are not independent clinical measurements.

| Diagnostic on the 97 frozen cases | Ratio MAPE |
|---|---:|
| Original | 14.20% |
| Replace only nasal width with the reference width | 12.99% |
| Replace only inner-eye distance with the reference distance | 4.12% |
| Training-fold nasal multiplier | 13.20% |
| Training-fold inner-eye multiplier | 3.61% |
| Training-fold multipliers for both components | 3.66% |
| Training-fold two-width ridge | 3.76% |

Reference replacement is an oracle diagnostic. It quantifies where measurement error enters in this setup. It does not provide an inference procedure. The inner-eye multiplier is a feasible baseline, with no access to held-out measurements during fitting. Its 3.61% result is on rendered subjects from the same collection. The image-based corrector's modest gain over calibration and the weak anatomy-pair ablation remain relevant.

The projection diagnostic separates image landmarks from camera estimates on 96 complete replays. With robust triangulation, the detected points gave **18.62% MAPE**. Using render cameras with those same detections gave **18.29%**. Substituting the projected reference nose pixels gave **4.47%**, and substituting the projected reference eye pixels gave **14.10%**. Replacing all four with their reference projections while keeping the estimated cameras gave **1.73%**. These reference substitutions use ground truth and quantify the sensitivity of the triangulation stage. The original fused mesh and sparse triangulation are affected by different endpoint errors.

The first trainable endpoint prototype estimates each 2D offset from pose and a local 12 × 12 crop, then triangulates the corrected landmarks. With the same subject folds and regularization selected inside each training fold, pose alone reached **4.20% MAPE** and adding local crops reached **4.13%**. The difference was −0.07 percentage points with a paired 95% interval from −0.72 to +0.57. The crop model reduced mean 2D displacement against projected references for all four points, from 5.03–7.24 pixels to 2.63–4.59 pixels across the four landmarks. View weights based on held-out training-fold residuals increased the crop model's MAPE to **4.25%**. The stronger ratio-level calibration is the baseline to beat. See `research/ratio_local_refiner.py` and `research-data/ratio-comparison-exact/local-refiner.json`.

The next method to test is a **four-landmark refiner** trained to locate the nasal wings and inner eye corners in high-resolution crops. Initialize cameras with other rigid anchors. Predict one heatmap per endpoint and combine the five views using perspective geometry with visibility and uncertainty weights. Prioritize nose landmarks when testing the triangulation path, and test correction of inner-eye width separately if retaining current fusion. Compare each single-region variant against the four-point model, the fold-trained multiplier, and manual 2D endpoints on the same subjects. Evaluate both widths and the ratio to detect error cancellation. The projected reference experiments establish an upper-bound diagnostic on the synthetic views. Anatomical annotations and actual phone photographs are a separate validation set. [FaceLift on view-specific landmark visibility and definition alignment](https://openaccess.thecvf.com/content/CVPR2024/papers/Ferman_FaceLift_Semi-supervised_3D_Facial_Landmark_Localization_CVPR_2024_paper.pdf) · [Review of automated 3D landmarking](https://academic.oup.com/ejo/article/45/4/382/7110927)

For the nasal wings, model the evidence along the lateral nasal contour because its apparent boundary moves with viewpoint. For the inner canthi, use the local eyelid junction as point evidence. Compare point-only heatmaps with this combined contour and point model using the same cameras and images. A per-width loss tests whether the new evidence improves the underlying distances even when errors in the two distances cancel in the ratio. The simple view weighting tested here used average error by view slot. Per-image uncertainty and visibility would need separate ablations. [Nasal contour and sparse-view reconstruction](https://www.techscience.com/CMES/v143n2/61451/html) · [Anatomical definitions](https://www.facebase.org/resources/human/facial_norms/notes/)

Two raters should label the same four landmarks on a paired real-photo reference scan. The FaceBase notes identify alare placement as difficult, and the systematic review reports that automated localization of otherwise stable eye landmarks can also be difficult. A 3D anatomical landmark model such as PAL-Net is relevant as an independent mesh readout comparison if compatible weights and definitions are available. Its reported accuracy across FaceScape models concerns already acquired 3D surfaces and does not establish five-phone-photo accuracy. [FaceBase technical notes](https://www.facebase.org/resources/human/facial_norms/notes/) · [PAL-Net](https://www.sciencedirect.com/science/article/pii/S2352914825001182) · [2026 smartphone measurement and reference-scan comparison](https://link.springer.com/article/10.1007/s00414-026-03921-y)

MOCHI already uses synthetic 2D landmark supervision to produce dense semantic correspondences from calibrated views. FaceLift already uses visibility-aware multi-view lifting of human-defined points. The research claim should focus on lowering error for separately annotated facial widths from exactly five casual phone images, with ablations showing whether endpoint likelihoods and local refinement improve those widths. Include agreement limits by endpoint and for the ratio. A 2026 phone-video Gaussian-splatting study illustrates why: nasal width had a near-zero average bias of −0.14 mm and individual agreement limits of approximately −6.21 to +5.93 mm against calipers. That study acquired a 180° video and manually placed mesh landmarks. [MOCHI](https://arxiv.org/abs/2605.01450) · [FaceLift](https://openaccess.thecvf.com/content/CVPR2024/papers/Ferman_FaceLift_Semi-supervised_3D_Facial_Landmark_Localization_CVPR_2024_paper.pdf) · [Gaussian splatting anthropometry](https://pmc.ncbi.nlm.nih.gov/articles/PMC13485164/)

H3DS v2 is an external check that can precede a separate phone/reference study. It has 59 subjects, posed RGB images, and high-resolution head scans. Access is by academic request. Prespecify five view angles using the recorded cameras and verify that both inner canthi and the nasal wings are identifiable before marking an eligible reference scan. The evaluation can use the five images alone while using the recorded cameras for a separate diagnostic. Reserve independently collected casual phone images for transfer testing. [H3DS dataset and access](https://github.com/CrisalixSA/h3ds/blob/main/README.md)

### Matched Face Studio and UVFaceFusion dense-surface diagnostic

For a controlled side-by-side geometry check, I scored raw Face Studio fusion and its subject-held-out shape correction against the same 96 AST-Face dense OBJ surfaces and UVFaceFusion outputs. Every source and target was uniformly sampled by triangle area at 12,000 points, with three independent samples averaged per subject, then processed using the same scale normalization, trimmed rigid ICP and symmetric Chamfer. Mean Chamfer L1 was 0.2785 mm for raw Face Studio, 0.2212 mm for correction, and 0.2374 mm for UVFaceFusion. Correction minus UVFaceFusion was -0.0162 mm (paired subject-bootstrap 95% CI [-0.0290, -0.0036]). Mean L2 was 0.3220 vs 0.3263 mm and p90 L1 was 0.2684 vs 0.2883 mm. This is a small, repeat-sampling-stable result on AST-Face, but the metric uses ICP and is diagnostic rather than a primary fixed-frame scan claim. The correction's registered-468 error remains 1.767 mm. Its ratio MAPE of 4.202% still trails UVFaceFusion's fold-calibrated 3.211%, so joint superiority on geometry and measurement accuracy is not established. Reproduce using `research/score_face_studio_dense_surface_ast.py --repeats 3 --samples 12000`; output is `research-data/dense-benchmark/face-studio-matched-surface-diagnostic.json`.

The comparison plot is `research-data/dense-benchmark/face-studio-matched-surface-diagnostic.png`.

### Ratio-guided mesh adjustment

A nested outer-fold ablation used the calibrated UVFaceFusion ratio as evidence for a local smooth alar adjustment of the Face Studio shape-corrected mesh. Ratio blend selection and UV calibration were training-only, and the measurement was recomputed from the deformed mesh. The resulting candidate scored 0.2211 mm mean Chamfer L1 versus 0.2369 mm for UVFaceFusion across the same 96 subjects (three uniform area-sampling repeats; paired CI [-0.0287, -0.0033] mm). It scored 1.767 mm registered-468 mean vertex error and 3.295% ratio MAPE. This is a useful hybrid point on the geometry/ratio frontier, not a ratio improvement over the seven-fold calibrated UV readout (3.236%; hybrid difference +0.059 pp, CI [-0.066, +0.181]). The mesh correction improves alar-width MAE from 1.735 to 1.411 mm relative to global shape correction. Results are in `research-data/five-view-mesh-benchmark.json` and `research-data/dense-benchmark/face-studio-matched-surface-diagnostic.json`.

A follow-up cross-fitted log-ratio stacker was also scored from the output mesh. It reached 0.2214 mm dense-surface Chamfer L1 versus 0.2370 mm for UVFaceFusion (paired difference -0.01560 mm; 95% CI [-0.02861, -0.00286]), and 3.2676% ratio MAPE versus 3.2361% for the seven-fold calibrated UV ratio (difference +0.0315 pp; 95% CI [-0.1779, +0.2421]). Thus the geometry diagnostic favors the stacker over UVFaceFusion while its ratio result is statistically tied; the simpler ratio-guided adjustment is marginally better on both measured geometry and alar-width MAE. ICP and scale normalization make this a diagnostic, not fixed-coordinate scan accuracy.
