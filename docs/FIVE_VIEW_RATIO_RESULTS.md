# Five-view facial ratio experiment

> **Protocol note.** This document records the earlier sparse-render ratio
> experiment (regenerated AST-Face RGB renders, crop supervision and proxy
> landmark variants). It is not the same protocol as the later frozen official
> dense-model benchmark in [`DENSE_FACE_BENCHMARK.md`](DENSE_FACE_BENCHMARK.md)
> or the registered-mesh single-image benchmark in
> [`SINGLE_IMAGE_RESEARCH_REPORT.md`](SINGLE_IMAGE_RESEARCH_REPORT.md). The
> headline values below must not be merged with those later results.

The complete paired correction reduced mean absolute percentage error (MAPE) from **14.20% to 3.47%** on the frozen AST-Face replay. The same crop model with absolute supervision alone reached **3.38%**. Adding the proposed anatomy-pair loss did not improve the primary metric. A simple held-out multiplier reached **3.71%** and captured most of the baseline improvement.

## Protocol

- **Dataset.** The local public AST-Face tier contains 98 registered neutral shapes. The frozen evaluator has all five cached MediaPipe detections for 97 subjects. Subject 90 had no successful detection in the +60° batch. Selection uses yaw and pitch proximity before measuring error. Each selected set uses the same five render poses, approximate frontal and ±35° and ±60°, throughout this comparison. [AST-Face dataset paper](https://www.nature.com/articles/s41597-026-07098-2)
- **Reference.** The ratio is the 3D distance between Face Studio's alare vertices divided by the 3D distance between its endocanthion vertices. Both reference distances come from the registered meshes using the same vertex indices. These are topology-based reference measurements. The AST-Face archive also includes automatically detected landmarks in a different 84-point scheme. This experiment uses no mapping to that scheme and no independently placed human reference marks. [AST-Face release](https://github.com/zhaopu99/AST-face)
- **Inputs.** The original baseline and sparse MediaPipe methods use the original cache. The crop, contour, and RTMPose runs use locally regenerated RGB renders with the saved yaw, pitch, skin color, and lighting recovered from the original renderer. The original PNGs were never stored. Redetection on the regenerated images gave a median per-view coordinate RMS difference of **0.40 px**, with a maximum of **2.57 px** among successful redetections. The correction uses the frozen detection for the base ratio and original crop placement. The RTMPose run keeps the MediaPipe-derived crop and camera anchors and swaps the four measurement endpoints.
- **Learning and validation.** The split unit is the person. Five outer folds and three inner folds choose the ridge penalty from the same four candidates for every learned correction. Image feature standardization, calibration, and model fitting use training identities only. Each outer test prediction uses the unedited five-view input. All edited variants of each person stay in that person's partition. The run with seed 31415 checks sensitivity to a different partition of the same cohort. It is not independent validation.
- **Statistics.** MAPE is the mean absolute relative error expressed in percent. P90 is the 90th percentile of absolute relative error. Scores include all 97 subjects with no abstention. The 95% intervals resample 97 paired subject errors 10,000 times. These intervals are conditional on the fitted out-of-fold predictions and do not account for model-selection uncertainty or external population variation. `metrics.csv` contains the value, absolute difference, and relative difference for every metric, including ratio MAE, RMSE, and signed bias.

## Executed comparison

All rows use the frozen 97-subject AST-Face test inputs. Negative change means lower MAPE. Only the explicit render-pose diagnostic and the training labels use the renderer's recorded poses as privileged information. The original fusion uses the known render distance. The sparse geometry rows use the known focal length.

| Method | Source | MAPE | Median | P90 | Within ±5% | MAPE change | Relative change | Second split MAPE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original Face Studio | Current fusion | 14.20% | 13.25% | 20.78% | 3.09% | — | — | 14.20% |
| Fold median prior | Training-fold control | 4.08% | 3.49% | 8.50% | 68.04% | −10.12 pp | −71.2% | 3.99% |
| Multiplicative calibration | Training-fold control | 3.71% | 2.98% | 7.75% | 69.07% | −10.49 pp | −73.9% | 3.69% |
| Ratio-only ridge | Feature ablation | 3.72% | 2.93% | 7.45% | 71.13% | −10.48 pp | −73.8% | 3.70% |
| Crops without edits | Augmentation ablation | 3.42% | 2.76% | 7.17% | 74.23% | −10.78 pp | −75.9% | 3.54% |
| Crops + absolute loss | Loss ablation | 3.38% | 2.75% | 7.45% | 75.26% | −10.82 pp | −76.2% | 3.38% |
| Crops + geometry pairs | Proposed anatomy loss | 3.47% | 2.83% | 7.58% | 78.35% | −10.73 pp | −75.6% | 3.52% |
| Crops + lighting pairs | Proposed invariance loss | 3.37% | 2.90% | 7.29% | 75.26% | −10.83 pp | −76.2% | 3.33% |
| Crops + all pairs | Full proposal | 3.47% | 2.94% | 7.51% | 77.32% | −10.73 pp | −75.6% | 3.45% |
| DLT with estimated poses | Hartley–Sturm linear submethod adapted to five views | 18.24% | 17.50% | 26.02% | 1.03% | +4.04 pp | +28.4% | 18.24% |
| Huber point refinement | Robust reprojection with fixed cameras | 18.72% | 18.40% | 26.24% | 2.06% | +4.51 pp | +31.8% | 18.72% |
| Huber bundle adjustment | Triggs et al. robust objective adapted to sparse face points | 19.11% | 18.77% | 26.78% | 1.03% | +4.91 pp | +34.6% | 19.11% |
| DLT with render poses | Known-pose diagnostic | 18.72% | 18.14% | 25.95% | 1.03% | +4.52 pp | +31.8% | 18.72% |
| Huber + local contours | Local visible-edge prototype | 16.43% | 15.87% | 25.38% | 7.22% | +2.23 pp | +15.7% | 16.43% |
| RTMPose proxy DLT | RTMPose WFLW export + five-view DLT | 18.05% | 18.20% | 23.18% | 0.00% | +3.85 pp | +27.1% | 18.05% |
| RTMPose proxy Huber | RTMPose WFLW export + fixed-camera refinement | 18.23% | 17.96% | 24.41% | 1.03% | +4.03 pp | +28.4% | 18.23% |
| Held-out yaw correction + Huber | Train-fold 2D bias correction | 3.98% | 3.52% | 8.11% | 69.07% | −10.22 pp | −72.0% | 3.98% |

## What changed and what helped

The crop corrector predicts a correction to the logarithm of the original ratio using ten 8×8 grayscale crops and the uncorrected ratio. The two crops per view cover the nasal region and the inner-eye region. Matched synthetic pairs shift nasal width or inner-eye distance by approximately ±3 mm on the registered model, or change lighting with identical geometry. A paired residual term penalizes predicted changes that differ from measured changes. All matched loss variants use the same crop features, absolute training samples, and tuning budget.

**Calibration accounts for most of the gain.** The original estimate was biased upward by **14.15%** on average. The multiplier reduced MAPE by **10.49 pp**. Crops with absolute supervision improved on the multiplier by **0.33 pp**, with a paired interval from **−0.78 to +0.13 pp** for the crop method minus calibration. The observed difference is small relative to the uncertainty.

**The anatomy-pair loss did not add value on the primary metric.** Geometry pairs changed MAPE by **+0.09 pp** versus the absolute-loss crop model (95% interval **−0.09 to +0.26 pp**). Lighting pairs changed it by **−0.01 pp** (**−0.05 to +0.03 pp**). The full loss changed it by **+0.09 pp** (**−0.08 to +0.26 pp**). The full model did improve MAPE relative to the original by **10.73 pp**, with a paired interval of **−11.81 to −9.58 pp**. The extra coverage within 5% comes with slightly higher mean and tail errors compared with some crop controls. Evaluation on a second split preserves that distinction.

**Better geometry alone did not remove measurement bias in this setup.** Exact render camera poses made DLT slightly worse than PnP cameras. Huber refinement did not repair the raw 2D correspondences. The implemented local Canny-edge and visible mesh contour fit improved fixed-camera Huber by **2.28 pp**, but was **2.23 pp worse** than the original fusion. It found usable contour evidence on both wings in 91 subjects and on one wing in six. The RTMPose proxy endpoints reversed the sign of the error, from positive with MediaPipe to negative on average, so detector conventions matter. The held-out yaw correction had the strongest sparse geometric result because it learned directional pixel offsets from training meshes. It still trailed simple scalar calibration on MAPE.

## Paper implementations and reproduction status

| Paper | Authors' method and evidence | Implementation here |
|---|---|---|
| [Hartley and Sturm, *Triangulation*, CVIU 1997](https://perception.inrialpes.fr/Publications/1997/HS97/HartleySturm-cviu97.pdf) | Derives the linear homogeneous system and a separate globally optimal solution for two calibrated views. | The linear SVD equations run after stacking all five views. The separate two-view polynomial solver was excluded to preserve the five-input protocol. Estimated PnP and known renderer poses are separate rows. |
| [Triggs et al., *Bundle Adjustment — A Modern Synthesis*](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Triggs00.pdf) | Describes joint reprojection optimization, robust losses, sparse derivatives, and gauge freedom. It is a general photogrammetry method rather than a named face dataset benchmark. | Sparse SciPy optimization jointly adjusts camera poses and 3D anchors with a Huber loss, fixed first camera, and soft translation constraint. **Zero of 97** fits met the selected convergence tolerance within 150 evaluations. The table reports the bounded-iteration outputs. This result applies to this implementation and budget. |
| [Jiang et al., *RTMPose*](https://arxiv.org/abs/2303.07399) and [MMPose WFLW face checkpoint](https://mmpose.readthedocs.io/en/latest/model_zoo/face_2d_keypoint.html#rtmpose-rtmpose-on-wflw) | SimCC facial keypoints from an RGB face crop, evaluated in WFLW image-space landmark error. | Executed community ONNX conversion of the WFLW model. WFLW 55/59 and 64/68 are proxy endpoints. Pose and face bounds use frozen MediaPipe anchors. Model hash and preprocessing are recorded. [ONNX export](https://huggingface.co/mlboydaisuke/RTMPose-Face-WFLW-OpenVINO) |
| [*Non-Neural 3D Nasal Reconstruction*, 2025](https://www.techscience.com/CMES/v143n2/61451/html) | Four prescribed RGB views including a basilar view, 21 clinician-marked points, a 3DMM plus boundary curves and ARAP refinement. The paper's 2.894% error averages individual distances against physical measurements. | Full reproduction incomplete. The frozen views provide no basilar capture and lack the expert marks. The separately labeled local contour prototype uses automatic image edges, view-dependent occluding edges, occlusion rejection, and a bounded wing deformation. The original study's percentage never enters the comparison table. |
| [VGGTFace](https://arxiv.org/html/2511.20366v1) and [UVFaceFusion](https://arxiv.org/html/2607.18798v1) | Dense UV correspondence with topology-aware adjustment or learned fusion. UVFaceFusion reports 1.31 mm mean H3DS surface error in the four-view comparison. | The Windows CUDA rasterizer now builds and runs. The dense follow-up fixes the four-point template mapping and stages the same five RGB frames for both official implementations. [Protocol and current coverage](DENSE_FACE_BENCHMARK.md) |

## Runtime and reproducibility

The i7-13620H CPU replay measured a median **38.3 ms** for the original fusion and ratio measurement, with cached detections. DLT with PnP took **6.2 ms**, point refinement **10.3 ms**, capped bundle adjustment **536 ms**, and contour refinement **86.3 ms** including frame reads. RTMPose proxy DLT took **241 ms** including five ONNX inferences and preprocessing, with the earlier MediaPipe detections cached. The crop correction took **0.03 ms** for the linear head alone, excluding fusion, crop extraction, and detection. These are stage timings gathered on a shared machine, with concurrent experiments during measurement. For fixed point and view counts, the crop head is a dot product, DLT solves a small SVD per point, and bundle adjustment repeatedly solves a sparse system. The tabulated timings do not establish end-to-end device latency.

Run from `D:\chom\face-studio` with the frozen AST-Face files under `research-data/`:

```powershell
$env:FACE_STUDIO_RATIO_EVAL = '1'
npm run test -- src/research/fivePhotoRatio.run.test.ts --reporter=verbose
Remove-Item Env:FACE_STUDIO_RATIO_EVAL
node research/render-ratio-data.mjs 'C:\Program Files\Google\Chrome\Application\chrome.exe'
python research/ratio_experiment.py --rtmpose research-data/rtmpose-wflw.onnx
python research/ratio_experiment.py --rtmpose research-data/rtmpose-wflw.onnx --seed 31415 --out research-data/ratio-comparison-seed31415
python -m unittest discover -s research -p test_ratio_geometry.py
```

The measured environment used Node 24.18.0, locked project dependencies, Python 3.11.0, NumPy 1.26.4, SciPy 1.17.1, OpenCV 4.11.0, Matplotlib 3.11.2, and ONNX Runtime 1.31.1. The RTMPose export was `rtm_face_fp16.onnx`, SHA-256 `bb05d3ccf0625eb1b0279f61ca3e57f8ea97b0ce57b738d7fac8c1a568d67428`. The baseline report checks input hashes and retains the sample row indices. Each experiment emits `results.json`, `metrics.csv`, `predictions.csv`, `fold-models.json`, and `comparison.png`. Keep AST-Face data, derived frames, and trained coefficients in the local research directory.

## Recommendation

Use **multiplicative calibration and absolute-loss crop correction as the two candidates for a new real-phone benchmark**. The simple multiplier captured most of the observed gain with negligible inference cost. The crop model had the lowest observed errors when paired with lighting supervision, but its advantage over the simpler methods is uncertain. The anatomy-pair loss is unsupported as a headline improvement in this run. A same-session phone/reference study with independently marked alare and endocanthion, a development cohort distinct from the test cohort, and a successful upstream dense benchmark would test whether the synthetic gains transfer to real facial measurements.
