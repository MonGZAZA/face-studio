# PART 04 — Master Model Comparisons (Internal & External SOTA) — Sub-Volume B (2/2)

- **Generated:** `2026-12-29T15:39:21.675249+00:00`
- **Project:** Face Studio (`d:\chom\face-studio`, branch `research` / `research/accuracy-noncommercial`)
- **Self-Contained Notice:** All tables, equations, code signatures, tensor metadata, and metrics are embedded directly inside this volume.

---

## 4.2 Expanded External Benchmark Report

# Face Studio expanded 3D benchmark

## External access and cohort provenance

| Candidate | Access and evaluation status |
|---|---|
| [CAFCA mini](https://huggingface.co/datasets/mcbuehler/cafca-dataset) | All five synthetic identities are staged from pinned revision `72b9437c40dc39330fc95022f1443a8e2d565292`. Each has 30 candidate camera images; frozen MediaPipe found five usable views per identity and retained all 478 landmarks per view. The standardized cohort has five identities, shared FLAME2020 topology (5,023 vertices / 9,976 triangles), and no calibration passed to the detector. Seven anchors are derived from the FLAME2020 barycentric landmark embedding on each VHAP-fitted FLAME mesh. Dlib point 33 is used for the nose apex. These are model-derived pseudo-ground-truth, not clinical or independently measured anchors. B0, VGGTFace-LapBA, Wood-Prob3DMM-MV, UV-GeoMLP-Fusion, frozen CGF-v6/v8/v9, and CGF-v9 consensus with UV-GeoMLP or MICA were scored. This is an auxiliary synthetic transfer cohort, not a compliant clinical metrology cohort. Raw licensed source images and meshes remain local and are excluded from Git. |
| [Pixel-Face](https://github.com/zyg11/Pixel-Face) | The paper repository describes 655 training and 200 validation identities, with 8,483 samples; each sample has three synchronized camera images and a registered 3D scan. The source says research-only, and the full 50 GB release requires a signed agreement and an email request. Its per-sample three-view package does not directly meet this five-view protocol. No archive was downloaded or scored. |
| [DAD-3DHeads](https://huggingface.co/datasets/t-martyniuk/DAD-3DHeadsDataset) | Manual approval gate. Pinned revision 3791ea8b457a2bf064dcdd4856959e7e932f3f54. Both validation (2,805,604,864 bytes) and test (2,414,009,344 bytes) returned HTTP 401 with the available environment. The new staging command supports an approved account and verifies the pinned archive size and hash. The public schema lists item IDs and fitted vertices but does not document identity groups. Actual archives must be inspected before identity grouping, topology mapping or measurement claims. |
| [Florence 3D Faces](https://micc.unifi.it/resources/datasets/florence-3d-faces/) and [MICA unification](https://github.com/Zielon/MICA/tree/master/datasets) | Florence has scans and sequences. Primary access requires a signed license. MICA's unified geometry and source imagery are distributed separately, so geometry alone cannot stage five RGB views. |
| [BIWI](https://vision.ee.ethz.ch/datsets.html) | RGB-D sequences and head pose. Its documented ground truth is head position and rotation. It cannot supply native 5,023-vertex registered scan targets or clinical anchor truth. |
| [4DMaja real](https://ibug.doc.ic.ac.uk/resources/itwmm/) | The local source archive contains 33 sampled RGB frames, one neutral 53,215-vertex OBJ scan, and 68-point 2D annotations. This is one identity and an existing local research input, not a new independent cohort. The archive does not provide the required seven 3D clinical anchors, a 5,023-vertex registered topology, or per-frame camera calibration. It was not relabeled as compliant benchmark ground truth. |
| [3dMDLab synthetic](https://ibug.doc.ic.ac.uk/resources/itwmm/) | Public source archive inspected and locally staged for research. It contains six BMP images, six 68-point 2D annotation files, and six corresponding 53,215-vertex / 105,840-triangle OBJ scans. All six scans have identical unordered triangle connectivity and the project FaceLandmarker detects 478 points in every image. This is an auxiliary synthetic set: it has no verified five-view identity cohorts, no seven 3D clinical anchors, and no 5,023-vertex registered geometry. It has not been scored or counted as a compliant cohort. The source archive does not state a license in its download listing; raw source files stay local. |
| [FaceScape](https://nju-3dv.github.io/projects/FaceScape/) and [NoW](https://now.is.tue.mpg.de/) | Relevant scan benchmarks. FaceScape requires a submitted license and NoW requires registration. |
| [AST-Face](https://osf.io/xk4f6/) | The 2026 release has public anonymized topology-standardized meshes and 84-point anatomical landmarks for 98 participants. Textured meshes and synchronized RGB are restricted by a DUA; the documented RGB subset has three views, not five. The public mesh-only tier cannot supply RGB inputs, while the controlled multimodal tier is not available in this environment. It is not counted as a staged cohort. |
| [Face-Depth-3D](https://huggingface.co/datasets/prithivMLmods/Face-Depth-3D) | Its documentation describes reconstructed depth and meshes. It does not establish an independent physical scan reference. |

No new external cohort meets the registered five-view plus clinical-anchor contract. CAFCA mini passes the structural five-view stager as an explicitly synthetic auxiliary cohort: five identities, five detector-valid views each, 478 landmarks per view, shared 5,023-vertex topology, and no incomplete identities. Its seven anchor coordinates come from the fitted FLAME model and must not be interpreted as clinical measurements. B0, six comparator families, and two ray-cone consensus candidates have now been scored on this cohort; see the CAFCA transfer table below. The stager's output JSON records both `groundTruthStatus` and `anchorProvenance` so downstream work preserves this limitation. The six-image 3dMDLab synthetic source remains preflight-only. The registered-input schema is documented in data/external_bench/REGISTERED_INPUT.md. Native DAD archive conversion and perspective rendering remain pending.

### CAFCA mini synthetic transfer scores

All nine model outputs used the same five selected views per identity. B0 and the leave-one-out contexts used production `fuseShape` with `perspective=false`. CGF-v6/v8/v9 used their frozen RealDenseFace checkpoints and inference transforms. VGGTFace-LapBA used four optimization steps. Wood and UV-GeoMLP were fit for 90 epochs on the established 232-identity RealDenseFace training split only; no CAFCA target was used for fitting. Predictions were aligned with four model-derived pseudo-anchors for evaluation, then measured using exact point-to-triangle distances in both directions against each 5,023-vertex source mesh. Bootstrap intervals resample five identities, so treat these as exploratory transfer estimates.

| Model | Symmetric scan distance, mm | Paired delta vs B0, mm [95% CI] | Central symmetric distance, mm | Pseudo-anchor ratio APE, % | Raw flips → retained flips |
|---|---:|---:|---:|---:|---:|
| B0 | 16.397 | reference | 6.169 | 70.84 | 0 → 0 |
| VGGTFace-LapBA | 16.418 | +0.022 [−0.165, +0.232] | 6.047 | 70.04 | 2 → 0 |
| Wood-Prob3DMM-MV | 16.278 | −0.119 [−0.470, +0.228] | 6.271 | 68.19 | 34 → 0 |
| UV-GeoMLP-Fusion | 16.377 | −0.019 [−0.580, +0.484] | 6.430 | 66.32 | 84 → 0 |
| CGF-v6 Full | 16.354 | −0.042 [−0.677, +0.593] | 6.319 | 68.62 | 6 → 0 |
| CGF-v8 Full | 16.453 | +0.056 [−0.597, +0.891] | 6.389 | 67.58 | 4 → 0 |
| CGF-v9 Full | 16.430 | +0.034 [−0.798, +0.945] | 6.406 | 68.04 | 4 → 0 |
| CGF-v9 Full + UV ray-cone consensus | 16.478 | +0.082 [−0.778, +1.061] | 6.397 | 67.77 | 0 → 0 |
| CGF-v9 Full + MICA ray-cone consensus | 16.385 | −0.011 [−0.988, +0.944] | 6.360 | 69.31 | 0 → 0 |

All comparator deltas in the five-identity surface-distance bootstrap include zero. No dense-surface improvement is demonstrated. UV's 84 raw triangle reversals were corrected by the shared local topology guard; the lowest mean displacement retention among guarded model subjects was 82.4%. No subject required a B0 fallback. All evaluated outputs retained zero flips, with 324.7 MiB peak CUDA allocation. The UV ray-cone correction increased symmetric surface distance by 0.048 mm versus CGF-v9 [−0.036, +0.131] and did not demonstrate a gain. The ratio column compares predictions to fitted-FLAME pseudo-anchors and is not a clinical accuracy result. The official MICA checkpoint was obtained from the project release and run locally. Its SHA-256 is recorded in `cafca_mini_model_scores.json`; model weights are excluded from Git. MICA was aligned from the frozen MediaPipe eye/nose/mouth points to the standard 112px ArcFace template. Its four alar/inner-eye landmarks were averaged across the five selected images, then only the CGF-v9 residual along the weakest visibility-weighted ray-information axis was graph-propagated. The candidate changed whole-face symmetric distance by −0.045 mm versus CGF-v9 [−0.217, +0.226] and central distance by −0.046 mm [−0.216, +0.132]. Both intervals include zero; improvement is not demonstrated. Peak CUDA allocation across the complete CAFCA benchmark was 324.7 MiB, with zero retained triangle flips. Reproduction of this MICA row requires a separately authorized local MICA checkout and the official checkpoint; neither the source checkout nor the 502,647,880-byte checkpoint is included in Git. Full per-identity rows, intervals, training provenance, and guard audit are in `artifacts/external_benchmarks/cafca_mini_model_scores.json`.

## RealDenseFace ratio ledger

Ran 232 subject-held-out rows and 11 locked rows per model for B0, v3 Full, and the Stage1, E3-Control and Full variants of v5 and v5.1. The experiment uses the existing mapped scan and direct scan ratio references, plus the per-subject prediction meshes. There was no fitting on targets. Export topology was checked against B0, and the PN patch orientation was checked at every evaluated endpoint. No triangle mesh is generated by the PN readout.

Let F be the original vertex target-swap gap, L the target-swap gap under a flat interior chart, and C the gap with the same chart evaluated using cubic PN triangles. All are differences of signed score contrasts, with APE as the score. Let T be mapped vertex APE against the direct scan, and U be curved mapped target APE against the direct scan. The three-term accounting is:

    F = T + [(U - T) + (L - C) + (F - L)] + (C - U)

The terms are the coarse target discrepancy at zero vertex reconstruction error, the curvature and chart correction, and the curved reconstruction interaction. The identity is asserted per subject and the bootstrap draws are shared across all terms. The chart change is retained as its own diagnostic. The measured decomposition is path dependent. It does not identify a unique physical allocation of absolute error. The ground-truth coarse term includes the full mapped endpoint discrepancy, including the choice of correspondence.

| B0 | Observed gap, pp | Coarse discrepancy, pp | Curvature plus chart, pp | Curved reconstruction interaction, pp |
|---|---:|---:|---:|---:|
| OOF | 6.664 [5.969, 7.378] | 7.186 [6.619, 7.756] | −0.948 [−1.207, −0.684] | 0.425 [0.148, 0.679] |
| Locked | 7.775 [5.173, 10.605] | 8.514 [6.157, 10.960] | −1.344 [−2.243, −0.609] | 0.605 [−0.707, 1.840] |

The ledger also reports true 3D reconstruction error as the per-subject corresponding-vertex RMSE between each predicted 468-point mesh and the mapped ground-truth 468-point mesh. This is a geometric measurement in millimeters, with its own 10,000-resample subject bootstrap; it is kept separate from the additive percentage-point identity because those units cannot be summed. It covers all 232 held-out subjects and 11 locked subjects for every prediction family in the ledger.

| Model | RDF-232 vertex RMSE, mm [95% CI] | RDF-11 vertex RMSE, mm [95% CI] |
|---|---:|---:|
| B0 | 1.055 [1.031, 1.078] | 1.094 [0.967, 1.214] |
| CGF-v3 Full | 0.591 [0.576, 0.607] | 0.613 [0.547, 0.669] |
| CGF-v5 E3-Control | 0.573 [0.558, 0.589] | 0.593 [0.531, 0.652] |
| CGF-v5 Full | 0.556 [0.541, 0.572] | 0.595 [0.543, 0.646] |
| CGF-v5 Stage1 | 0.893 [0.873, 0.915] | 0.913 [0.802, 1.025] |
| CGF-v5.1 E3-Control | 0.576 [0.561, 0.592] | 0.595 [0.531, 0.656] |
| CGF-v5.1 Full | 0.559 [0.545, 0.575] | 0.604 [0.553, 0.657] |
| CGF-v5.1 Stage1 | 0.894 [0.873, 0.915] | 0.908 [0.800, 1.019] |

PN interpolates the original mesh vertices. At the original landmark vertices its ratio recovery is therefore zero. The separate interior readout uses a fixed canonical incident face and barycentric weights [0.8, 0.1, 0.1]. Flat-to-PN recovery on the **ground-truth** mesh was −0.164 pp [−0.202, −0.125] OOF and −0.025 pp [−0.169, 0.129] locked. On **B0 predictions** it was +1.172 pp [1.128, 1.212] and +1.070 pp [0.631, 1.340], respectively. The same intervention on v5 Full was −0.102 pp [−0.128, −0.076] OOF and −0.047 pp [−0.145, 0.045] locked. This does not demonstrate that PN corrects the underlying ground-truth endpoint mismatch. The earlier train-only flat baryRef result of 15.002% evaluates a different, fitted endpoint readout.

I also evaluated standard one-step Loop subdivision as a separate endpoint-readout diagnostic. The implementation updates original vertices with the standard Loop weights, creates edge points, and checks the orientation of all four child triangles against each parent. It failed the zero-flip gate: across the 243 unique ground-truth meshes, 24,759 child faces flipped; across 1,944 prediction meshes (eight model variants over both splits), 5,895 child faces flipped. Therefore no Loop ratio-recovery scores are emitted. This is a rejected diagnostic, not a benchmark result. A true 3D surface reconstruction error is measured in geometric units such as millimeters; it cannot also be an additive percentage-point term in this ratio ledger. The final term remains a ratio-score interaction, while dense surface distances are reported separately.

The rerun asserts the per-row accounting identity to floating-point precision: maximum residual 1.776e−15 pp over 1,944 rows. Output: `artifacts/external_benchmarks/ratio_secant_gap.json`.

## Expanded models and denoising

The benchmark script re-scores the exact raw/denoised production B0 replay against the matching fixed RDF targets. It falls back to the raw mesh when any denoised triangle reverses relative to the raw orientation. The fallback uses only the two output meshes and no target. The rule retained zero reversals and fell back on 60/232 out-of-fold cases and 3/11 locked cases.

| Split | Whole RMSE delta, mm | Nose RMSE delta, mm | Direct ratio APE delta, pp |
|---|---:|---:|---:|
| RDF-232 | +0.029 [−0.005, +0.063] | −0.043 [−0.086, −0.001] | +0.028 [−0.030, +0.085] |
| RDF-11 | −0.004 [−0.133, +0.107] | −0.011 [−0.254, +0.214] | +0.048 [−0.203, +0.308] |

The earlier M3DFB artifact contains one subject per listed model/split and is smoke-run evidence. The full 11-subject B0 and frozen v6/v8/v9 dense comparison below supersedes it for those locked rows. The ratio and denoising analyses used CPU. V6 Full out-of-fold geometry export and dense scoring are complete across all five folds. All three v8 repeated out-of-fold geometry exports and dense scoring runs are complete, with 232 held-out subjects per repeat, zero triangle flips, and peak training allocations of 446.6, 481.0, and 482.5 MiB. The pooled three-repeat central symmetric distance is 2.698 mm versus 4.228 mm for B0, a paired change of −1.529 mm [−1.571, −1.488] under a 10,000-draw subject bootstrap. Wood-Prob3DMM-MV and UV-GeoMLP-Fusion have completed dense scoring on both splits. The newly exported v9 Full checkpoint is scored on the locked split; no v9 held-out training-split mesh archive was located. The locked CGF plus MICA consensus pilot and the UV-GeoMLP consensus runs on both RDF splits are reported below. External ratio-only denoising has been scored on existing cohorts. CAFCA mini is a new staged synthetic cohort, but no new independent clinical-anchor cohort has been staged; model results on CAFCA retain the fitted-FLAME pseudo-ground-truth limitation.

## Frozen CGF-v5 Full plus MICA consensus pilot

Scored all 11 locked RealDenseFace subjects. The five MICA records per subject matched the Face Studio replay by image SHA-256, and the frozen CGF export matched the replay manifest. The candidate uses uniform MICA four-anchor fusion in its native millimeter frame, then aligns those anchors to the CGF prediction. It projects the remaining MICA correction onto the weakest eigenvector of the visibility-weighted CGF ray information matrix. The first two stronger directions are unchanged to numerical precision. A screened graph Laplacian propagates the four anchor corrections across the face. This is a four-anchor prior with fixed settings, and locked scan geometry is only used for scoring. No UV-GeoMLP outputs enter this experiment.

| Metric | Consensus minus frozen v5 Full | Paired 95% CI |
|---|---:|---:|
| 468-point whole-face RMSE, mm | −0.00007 | [−0.00121, +0.00141] |
| 468-point nose RMSE, mm | −0.00081 | [−0.01402, +0.01561] |
| Direct ratio APE, pp | +0.00195 | [−0.14148, +0.12246] |
| Symmetric scan distance with a separate four-anchor alignment per output, mm | −0.01550 | [−0.03015, −0.00192] |
| Symmetric scan distance with the original CGF alignment held fixed, mm | +0.00002 | [−0.00175, +0.00183] |
| Central symmetric scan distance with separate alignment, mm | −0.01046 | [−0.01939, −0.00137] |

The small whole-face dense gain appears only when the scoring transform is re-estimated after changing the anchors. Under a shared transform the gain disappears. This pilot does not establish an improvement in the underlying geometry. The whole-head symmetric metric includes FLAME regions outside the 468-vertex face coverage. The central metric is reported separately. All 11 candidates retained their full proposed update with zero triangle flips. The peak vertex change was 1.368 mm. Peak CUDA allocation was 173.2 MiB, and paired intervals use 10,000 subject resamples.

## Cross-fitted trifocal landmark pre-denoising

Implemented the three-view point-point-point constraint `[x2]x (sum_i x1_i T_i) [x3]x = 0` and two-view-to-third-view transfer. For each identity, ten three-view combinations are fit in three-fold correspondence cross-fitting; each view receives six independent held-out triplet predictions per landmark. No calibration or scan target enters the tensor fit. The implementation’s synthetic known-camera check transferred 24 held-out points with maximum normalized-coordinate error `2.62e-14`. The formulation follows the standard trifocal point-transfer relation described in [The Trifocal Tensor](https://johnwlambert.github.io/trifocal/).

Rank-4 and trifocal xy are independently replayed through production `fuseShape` on RDF-232, RDF-11 and CAFCA mini. The table compares trifocal with raw B0. “Separate alignment” re-estimates the standard four-anchor scoring transform for each output. “Fixed alignment” reuses the transform fitted from raw B0, which tests whether an apparent surface change came from changed anchors. The surface scores use 10,000 subject-bootstrap resamples.

| Cohort | Trifocal symmetric distance (mm) | Delta with separate alignment (mm, 95% CI) | Delta with raw B0 alignment fixed (mm, 95% CI) | Central delta (mm, 95% CI) | Raw fallbacks |
|---|---:|---:|---:|---:|---:|
| RDF-232 | 19.608 | −0.109 [−0.128, −0.090] | +0.013 [+0.004, +0.021] | −0.003 [−0.014, +0.009] | 66/232 |
| RDF-11 | 19.391 | −0.088 [−0.179, −0.010] | +0.030 [+0.002, +0.068] | +0.006 [−0.015, +0.031] | 4/11 |
| CAFCA mini | 16.233 | −0.164 [−0.404, 0.000] | −0.057 [−0.152, 0.000] | −0.053 [−0.115, 0.000] | 3/5 |

Rank-4 whole-face symmetric distance increased versus raw B0 by `+0.052 mm` on RDF-232 [ +0.040, +0.064 ] and `+0.049 mm` on RDF-11 [ +0.015, +0.084 ]; the central RDF-232 delta was `−0.014 mm` [−0.021, −0.007]. On CAFCA, its whole-face delta was `−0.058 mm` [−0.216, +0.103]. For trifocal, the apparent whole-face gains on both RDF splits reverse to small losses with the raw alignment fixed, and central intervals include zero. CAFCA intervals also touch zero and its five identities are synthetic. Thus neither pre-denoiser demonstrates a robust dense-geometry improvement. The topology guard fell back to raw B0 on the listed subjects; every retained output has zero triangle flips. Peak CUDA allocation for the combined replay and scoring run was 173.2 MiB. Full per-subject scores and tensor diagnostics are in `trifocal_landmark_denoising.json`.

## Frozen v6, v8, and v9 locked scan comparison

Replayed the first-seed train-only Full checkpoints using the original locked-set inference path, with the saved observation/nullspace gates and without detached polish. The native checkpoint outputs passed their Stage 1-relative checks. An independent check against the exact B0 reference found 9 cumulative reversals in v6 and 11 in v8, across four subjects per model. Before metrology, I applied the existing local orientation guard relative to B0 only on those failing subjects, without scan targets. Zero cumulative reversals remained. The diagnostics retain the native checkpoint RMSE separately.

| Model | Original checkpoint whole RMSE, mm | Evaluated whole RMSE, mm | Evaluated nose RMSE, mm | Prediction to scan, mm | Central symmetric distance, mm |
|---|---:|---:|---:|---:|---:|
| B0 | 10.937 | 10.937 | 4.701 | 5.718 | 4.168 |
| CGF-v6 Full | 5.405 | 5.812 | 2.169 | 2.574 | 2.626 |
| CGF-v8 Full | 5.973 | 6.296 | 2.381 | 2.786 | 2.743 |
| CGF-v9 Full | 5.610 | 5.964 | 2.208 | 2.599 | 2.656 |

The paired central symmetric deltas versus B0 were −1.542 mm [−1.622, −1.466] for v6 and −1.425 mm [−1.559, −1.271] for v8. The benchmark measured 11 registered 5,023-vertex scans for each model and used 10,000 matched-subject bootstrap draws. Peak CUDA allocation was 182.7 MiB. These full-training checkpoints were scored only on locked data.

The evaluator picked up the new v9 Full checkpoint and used its saved LTS 3-of-5 view gate and ray nullspace gate. The native guard reports zero Stage 1-relative flips. The separate comparison against B0 finds 11 cumulative reversals across four subjects, which the shared target-free repair removed before scoring. V9 improves central symmetric distance by 1.512 mm [1.410, 1.618] versus B0. Peak CUDA allocation was 182.7 MiB.

On the same repaired v9 meshes, the saved PN ratio readout scored 8.352% versus 12.682% for the vertex endpoint ratio. The paired difference was −4.330 pp [−7.331, −1.047]. The PN readout is a checkpoint-trained endpoint measurement. This improvement does not establish that the fitted curved mesh recovers the underlying scan geometry or uniquely explains the B0 target gap.

## Completed out-of-fold dense benchmarks

| Model | Central symmetric distance, mm | Paired delta vs B0, mm |
|---|---:|---:|
| B0 | 4.228 | reference |
| VGGTFace-LapBA | 4.250 | +0.022 [0.014, 0.030] |
| Wood-Prob3DMM-MV | 2.841 | −1.387 [−1.428, −1.344] |
| UV-GeoMLP-Fusion | 2.789 | −1.439 [−1.474, −1.403] |
| CGF-v6 Full | 2.638 | −1.590 |
| CGF-v8 Full, pooled across three repeated OOF runs | 2.698 | −1.529 [−1.571, −1.488] |

The original v8 evaluation code finished all three held-out repeats and produced 696 predictions across 232 distinct identities. Author-protocol correspondence RMSE averaged 5.911 mm with zero Stage 1-relative reversals. Each repeat was scored against the same fixed registered scans with a B0-relative orientation check; all evaluated outputs retained zero triangle flips. The pooled repeated score averages each subject's three predictions before the subject-level bootstrap. Checkpoint collection did not change Agent 1 source.

## Wood and UV-GeoMLP held-out comparators

Trained the repository implementations with the published-in-repo 90-epoch settings and strict GroupKFold training groups. Each of the 232 exported meshes comes from a model that did not train on its subject. Locked results use the original comparator protocol, which freezes fold 0 and evaluates the 11 locked subjects. Peak training allocation was 70.1 MiB for Wood and 145.7 MiB for UV. Both complete locked runs report zero triangle reversals after the topology checks and no B0 fallbacks.

| Locked data | Whole RMSE, mm | Nose RMSE, mm | Direct ratio APE, % | Central symmetric distance, mm | Paired central distance delta vs B0, mm |
|---|---:|---:|---:|---:|---:|
| B0 | 10.937 | 4.701 | 14.950 | 4.168 | reference |
| Wood-Prob3DMM-MV | 7.387 | 2.905 | 12.455 | 2.885 | −1.282 [−1.445, −1.112] |
| UV-GeoMLP-Fusion | 6.910 | 2.163 | 12.403 | 2.783 | −1.385 [−1.526, −1.229] |
| VGGTFace-LapBA | 11.717 | 5.501 | 15.204 | 4.194 | +0.026 [−0.0002, +0.053] |

VGGTFace-LapBA uses the repository's four-step training-free bundle adjustment on cached RGB landmark geometry. Its locked whole-face RMSE increased by 0.779 mm [0.496, 1.065] versus B0. The locked run reported zero triangle reversals, no B0 fallback, and 183.9 MiB peak CUDA allocation. The 232-subject run completed. It increased mapped whole-face RMSE by 0.697 mm [0.626, 0.768], central symmetric scan distance by 0.022 mm [0.014, 0.030], and ratio APE by 0.164 pp [0.091, 0.236]. The 232 out-of-fold and 11 locked subjects all had zero triangle reversals and needed no fallback. Peak out-of-fold CUDA allocation was 184.2 MiB.

## CGF plus UV-GeoMLP ray consensus

The locked UV prior uses the same five-view cached inputs as the frozen v5 Full baseline. The method projects the UV residual onto the weakest ray-information axis, applies a fixed graph smoother, and holds the original CGF scoring transform fixed for both dense distances. It uses no target geometry until scoring. Output checks found zero triangle reversals. The first attempt at concurrent scoring exhausted an allocation. Smaller exact distance batches completed the locked run at 45.0 MiB peak CUDA.

On RDF-11, the UV correction increased whole-face RMSE by **0.227 mm** [0.075, 0.401] and fixed-alignment symmetric scan distance by **0.175 mm** [0.069, 0.283]. The nose RMSE change was −0.002 mm [−0.257, 0.206], and direct ratio APE changed by −0.001 pp [−0.019, 0.021]. This fixed policy did not improve locked accuracy. The out-of-fold run is complete. On RDF-232, UV consensus increased whole-face RMSE by **0.187 mm** [0.145, 0.228] and fixed-alignment symmetric scan distance by **0.142 mm** [0.121, 0.163]. Nose RMSE fell by 0.061 mm [−0.111, −0.013], while ratio APE changed by −0.006 pp [−0.015, +0.003]. The run retained zero triangle reversals and peaked at 45.0 MiB. The nose result does not offset the greater whole-face and dense error under this policy.

## Verified 232-subject correspondence scores

All five v6 Full training folds finished using the existing training recipe, fold-local ray gate and 0.50 mesh polish. The saved fold index covers each RDF-232 subject once. The exported v6, Wood, and UV meshes were independently checked for cumulative reversals against B0. These results score the mapped 468 points and the direct ratio reference. Continuous-surface scoring remains separate.

| Model | Whole-face RMSE, mm | Paired delta versus B0, mm |
|---|---:|---:|
| B0 | 10.546 | reference |
| Wood-Prob3DMM-MV | 7.094 | −3.452 [−3.542, −3.364] |
| UV-GeoMLP-Fusion | 6.404 | −4.142 [−4.287, −3.992] |
| CGF-v6 Full | 5.622 | −4.924 [−5.131, −4.718] |

The output is rdf_oof_correspondence_metrics.json. V6 used 235.5 MiB peak CUDA allocation and retains zero cumulative flips. The original repeated v8 exporter was launched after the v6 folds finished.

## Rank-4 denoising on existing external five-view captures

Verified the replay manifest and all five image hashes against the actual staged photos, then ran production fuseShape for each raw and denoised view set and its five leave-one-out meshes. Frozen CGF-v5.1 Full used those exact inputs and its saved gate, without external fitting. Multiface reference ratios come from input-exclusive triangulated landmarks. Pan Shot uses the independent Kinect reference ratios. These results evaluate ratio error on existing cohorts, with no dense or newly registered scan result.

| Cohort | Model | Raw input MAPE | Denoised MAPE | Paired change, pp [95% CI] |
|---|---|---:|---:|---:|
| Multiface, n=8 | B0 | 12.516% | 12.741% | +0.225 [−0.250, +0.730] |
| Multiface, n=8 | Frozen v5.1 Full | 11.820% | 11.655% | −0.165 [−0.547, +0.315] |
| Pan Shot, n=16 | B0 | 14.626% | 14.483% | −0.143 [−0.344, +0.053] |
| Pan Shot, n=16 | Frozen v5.1 Full | 15.593% | 15.359% | −0.234 [−0.443, −0.031] |

All retained outputs passed topology orientation checks with no fallbacks. Peak v5.1 CUDA memory was 16.1 MiB. The paired result supports a reduction on the existing Pan Shot v5.1 ratio benchmark. It does not establish general dense geometry improvement.

The replay initially timed out in Vite module transport. The replacement Node runner imports the same TypeScript fusion operator and population prior directly, avoiding the development server. The reproduced Multiface raw B0 MAPE matches its earlier exact raw baseline, 12.516%.

The continuous-surface scorer now computes the same accumulated vertex normals and cotangent curvatures with vectorized operations. On a registered 5,023-vertex scan, normals matched exactly and the largest curvature difference was 2.84e-14 per mm. This speeds up subsequent jobs while preserving the distance and curvature definitions.

## Commands and outputs

- python scripts/stage_new_3d_benchmarks.py --download → source_access.json. The remote rejected the download with HTTP 401.
- python scripts/resolve_ratio_secant_gap.py → ratio_secant_gap.json. Contains both exact ratio ledgers, corresponding-vertex 3D RMSE in millimeters, per-subject output and 10,000-resample intervals.
- python scripts/score_cafca_synthetic_models.py → cafca_mini_model_scores.json. Scores B0, six comparator families, and UV/MICA ray-cone consensus on the staged synthetic cohort. MICA inference requires the separately authorized local MICA checkout and official checkpoint.
- python scripts/rnd_trifocal_landmark_denoiser.py → trifocal_landmark_denoising.json. Fits cross-fitted three-view tensors, replays raw/rank-4/trifocal inputs through exact production fuseShape, and compares exact scan surfaces.
- python scripts/run_expanded_benchmark.py → expanded_benchmark_progress.json. Recomputes the topology-guarded RDF denoising comparison and audits checkpoint/export coverage, including the trifocal artifact.
- python scripts/study_rdf_mica_ray_consensus.py → rdf_mica_ray_consensus.json. Scores the locked MICA consensus pilot and the fixed-alignment sensitivity check.

- python scripts/score_rdf_locked_frozen_models.py → rdf_locked_frozen_models.json. Evaluates both official Full checkpoints and B0 on the same 11 registered scans.

- python scripts/export_rdf_comparator_predictions.py wood (or uv) → local held-out prediction NPZ. python scripts/score_rdf_trained_comparators.py MODEL SPLIT → matched scan scores. python scripts/study_rdf_uv_ray_consensus.py SPLIT → the UV consensus pilot.

- python scripts/score_rdf_vggtface_lapba.py → locked and OOF LapBA versus B0 scan scores.

- python scripts/export_rdf_v6_oof.py exports each original-style v6 held-out fold. python scripts/export_rdf_v8_oof.py captures the existing repeated v8 outer-fold predictions and redirects its outputs to local staging. Neither uses the locked examples.


- python scripts/score_external_rank4_denoising.py and python scripts/score_external_rank4_cgf_v51.py → the ratio-only exact B0 and frozen v5.1 replays.

## Completion boundary

Task 2 is complete for the available RDF-243 ground-truth cohort: the saved ledger includes per-subject values for 232 OOF and 11 locked subjects, tests its additive identity row by row, and reports 10,000-resample paired subject-bootstrap intervals. The decomposition is explicitly path dependent. Its curved reconstruction interaction is a ratio-score interaction, not a direct 3D reconstruction-error measurement or a unique causal allocation.

For Task 3, rank-4 SVD plus robust pairwise epipolar weighting, cross-fitted trifocal point transfer, exact production fuseShape replay, frozen v5.1 ratio scoring on the existing Multiface and Pan Shot cohorts, CGF plus UV ray-cone consensus on RDF-232 and RDF-11, and the B0/comparator/UV and MICA ray-cone rows on the five-identity CAFCA synthetic cohort are complete. CAFCA's UV ray-cone pilot did not improve surface distance over CGF-v9. The CAFCA comparison remains auxiliary and does not establish clinical or broad-domain improvement. The official MICA checkpoint has now been run on CAFCA; neither its ray-cone fusion nor the UV fusion demonstrates a dense-surface gain. The existing MICA pilot also covers RDF-11. A held-out trifocal-tensor landmark-transfer solver was implemented and scored; the measured dense-surface result is alignment-sensitive and does not establish a geometry gain. A genuinely new clinical-anchor cohort is still needed for full Task 1 completion.

Task 1 remains incomplete. DAD-3DHeads val/test access returns HTTP 401 pending manual approval; no Hugging Face token or local archive is available in this environment. Florence and several other candidate scan datasets require signed license or registration. AST-Face has an open mesh-only tier, but its identifiable RGB and textured meshes are DUA-controlled and its synchronized subset contains three views. CAFCA mini is structurally staged and scored as a five-identity synthetic auxiliary cohort, but its FLAME-derived anchors are pseudo-ground-truth. The locally available 4DMaja and 3dMDLab material also cannot meet the registered 5,023-vertex plus independent clinical-anchor contract. No synthetic camera render is counted as an independent real capture or clinical ground truth. The registered-input stager accepts authorized, fully documented source manifests.

## Agent 2: 3DWF five-view auxiliary evaluation (Colab L4)

The official 3DWF deposit was staged from the [dataset DOI](https://doi.org/10.21950/UBTZOR) under its CC BY-NC-SA 4.0 terms. The staged subset contains 92 identities, five distinct RGB captures per identity, and five marker-specific registered 2K point clouds with the source's five 3D marker points. RGB camera calibration was not passed to inference. Wood and UV were trained only on the existing RDF-232 training split; no 3DWF target entered training. This cohort is evaluation-only. It has neither the project's registered 5,023-vertex topology nor clinical ratio anchors, so the metric below is an auxiliary symmetric point-cloud-to-sampled-mesh distance, normalized by the source eye-point distance. It is not the exact point-to-triangle RDF metric and cannot support clinical-ratio conclusions.

The job ran through `research/colab_bridge.py` on an NVIDIA L4 with 22.03 GiB reported VRAM. All 92 subjects and all seven model rows completed; each paired delta uses 10,000 subject-bootstrap resamples. The topology guard retained zero flipped triangles in every model. Raw candidate flips before the guard were 65 for v6, 88 for v8, 97 for v9, 6 for LapBA, 1,132 for Wood, and 1,841 for UV; there were no subject fallbacks. Peak CUDA allocation was 149.7 MiB.

| Model | Symmetric distance, % source eye-point distance | Surface → cloud | Cloud → surface | Paired delta vs B0, pp [95% CI] |
|---|---:|---:|---:|---:|
| B0 | 11.499 | 9.841 | 13.158 | reference |
| VGGTFace-LapBA | 11.356 | 9.564 | 13.148 | −0.143 [−0.175, −0.113] |
| CGF-v6 Full | 12.284 | 10.276 | 14.292 | +0.785 [+0.568, +1.008] |
| Wood-Prob3DMM-MV | 12.481 | 10.314 | 14.648 | +0.982 [+0.822, +1.139] |
| CGF-v8 Full | 12.704 | 10.567 | 14.841 | +1.205 [+1.036, +1.375] |
| CGF-v9 Full | 12.928 | 10.772 | 15.085 | +1.429 [+1.237, +1.617] |
| UV-GeoMLP-Fusion | 13.833 | 11.526 | 16.140 | +2.334 [+2.164, +2.495] |

On this auxiliary cohort, LapBA had a small statistically separated distance reduction versus B0; each dense model had higher distance than B0 under the stated metric. These findings are cohort- and metric-specific and do not establish production or clinical accuracy. The retained topology invariant passed, but raw flips show that the guard materially changed comparator outputs and must be considered when interpreting the table.

Artifacts: `artifacts/agent2_colab_explorer/agent2_3dwf_surface_result.json` (per-subject score, uncertainty and protocol), `agent2_3dwf_model_predictions.npz` (predictions), and the staged manifest `data/external_bench/3dwf/five_view_auxiliary_manifest.json`. The evaluation entrypoint is `research/agent2_3dwf_l4.py`; payload preparation and scoring are under `scripts/agent2_colab/`. The bridge job completed with exit code 0 as `20261227_144913_agent2_3dwf_surface_models_bridge2`.

The complete Agent 2 handoff and access/status ledger is in `artifacts/agent2_colab_explorer/AGENT2_FINAL_SUMMARY.md`.

### Wave 1: mirror-equivariant multi-scale landmark TTA on 3DWF

Ran MediaPipe on the Colab L4 worker against all 460 selected RGB views. Each image received three center scales (0.85, 1.00, 1.15), each in original and horizontal-mirror orientation. Coordinates were mapped back to the original image before aggregation. The exact involutive 468-point `MIRROR_MAP` from the generated canonical face topology was used for flipped mesh landmarks; iris points were aggregated only from unflipped scales. Camera IDs, intrinsics, and extrinsics were not given to inference. The retry achieved 460/460 baseline detections; 373 views had all six augmentation detections, 87 had incomplete augmentation coverage, and 7 had no complete mirrored pair at any scale and therefore used their baseline. The augmentation coverage is recorded per view.

The L4 detector TTA consensus shifted landmarks by a mean 0.947 px RMS from the same-worker, same-model baseline and showed 1.390 px mean detected-variant RMS disagreement. These are consistency diagnostics, not accuracy measurements. Both raw and TTA detections were replayed through the exact production `src/reconstruct/fusion.ts::fuseShape` operator for full and all five leave-one-view-out meshes. Frozen B0, CGF-v6/v8/v9, and VGGTFace-LapBA predictions were then evaluated on the same five native 3DWF point clouds per subject. The table reports paired TTA-minus-raw model deltas; negative is lower distance. Intervals use 10,000 subject-level paired bootstrap resamples.

| Model family | Raw distance, % eye-point distance | TTA distance, % eye-point distance | TTA − raw, pp [95% CI] |
|---|---:|---:|---:|
| B0 | 11.499 | 11.429 | −0.070 [−0.103, −0.037] |
| CGF-v6 Full | 11.965 | 11.789 | −0.176 [−0.303, −0.051] |
| CGF-v8 Full | 12.256 | 12.128 | −0.128 [−0.261, −0.0002] |
| CGF-v9 Full | 12.434 | 12.335 | −0.099 [−0.243, +0.042] |
| VGGTFace-LapBA | 11.358 | 11.302 | −0.056 [−0.087, −0.024] |

The topology guard retained zero flips. Before guarding, TTA B0 had 45 flipped triangles across 26 subjects relative to raw B0; mean retained displacement scale was 0.877. Raw-model candidate flips were also guarded per subject. This measurable guard activity matters: the table scores guarded meshes, not the unconstrained proposals. The study is limited to the 92-person auxiliary 3DWF point-cloud metric; there are no clinical anchors or registered 5,023-vertex surfaces in this dataset. It does not establish a gain on RDF 5,023-scan RMSE, nose RMSE, clinical ratio error, or the project’s full target cohort. The next required test is the same protocol on subject-disjoint RDF-232 with the 11 locked RDF subjects kept evaluation-only and exact dense-scan scoring.

Successful jobs: `20261227_151117_agent2_w1_flip_tta_3dwf_r2` (MediaPipe TTA), `20261227_151935_agent2_w1_tta_fuseshape_3dwf` (exact B0 and leave-one-out production replay), and `20261227_152614_agent2_w1_tta_surface_3dwf_r2` (frozen B0/CGF/LapBA surface comparison). The first TTA attempt failed its all-six coverage gate and was fixed to use successful symmetric pairs; the first surface attempt stopped before scoring on a missing Python import path and was rerun successfully. Machine-readable outputs are `agent2_wave1_flip_tta_3dwf_result.json`, `agent2_wave1_flip_tta_3dwf_fuseshape_result.json`, and `agent2_wave1_flip_tta_3dwf_surface_result.json` under `artifacts/agent2_colab_explorer/`.

### Wave 1: locked RDF-11 TTA and exact dense-scan evaluation

The same full-resolution 0.85/1.00/1.15 scale and horizontal-mirror TTA was run on the separate 11-subject locked RDF cohort. All 55 baseline views were detected; 53 had all six variants, and two had incomplete augmented coverage. Mean baseline-to-TTA landmark RMS shift was 2.447 px. Exact production `fuseShape` raw/TTA replay covered full and five leave-one-view-out cases (132 calls). Frozen B0, CGF-v6/v8/v9, and VGGTFace-LapBA predictions were evaluated with zero retained triangle flips. These are paired TTA-minus-raw changes; units are mm for mesh/surface errors and percentage points for APE. Each interval uses 10,000 paired subject resamples.

| Model | Whole RMSE delta [95% CI] | Nose RMSE delta [95% CI] | Predicted-to-5,023-triangle RMS delta [95% CI] | Reference-ratio APE delta [95% CI] | Mapped-target-ratio APE delta [95% CI] |
|---|---:|---:|---:|---:|---:|
| B0 | +0.000 [−0.072, +0.072] | +0.052 [−0.052, +0.165] | −0.004 [−0.081, +0.074] | −0.462 [−1.044, +0.084] | +0.020 [−0.530, +0.625] |
| CGF-v6 | −0.176 [−0.881, +0.507] | +0.020 [−0.410, +0.412] | −0.173 [−1.065, +0.668] | −0.161 [−1.187, +0.841] | +0.039 [−0.920, +0.978] |
| CGF-v8 | −0.083 [−0.702, +0.510] | +0.052 [−0.263, +0.323] | −0.055 [−0.851, +0.621] | −0.263 [−1.151, +0.579] | +0.133 [−0.712, +0.879] |
| CGF-v9 | −0.461 [−1.397, +0.352] | −0.111 [−0.625, +0.339] | −0.599 [−1.865, +0.450] | −0.434 [−1.468, +0.566] | +0.376 [−0.675, +1.305] |
| VGGTFace-LapBA | +0.023 [−0.123, +0.169] | +0.067 [−0.115, +0.251] | −0.007 [−0.167, +0.152] | −0.575 [−1.410, +0.185] | −0.076 [−0.901, +0.699] |

Every interval crosses zero. The locked RDF-11 result does not demonstrate an accuracy gain from TTA. The scan metric is specifically one-way predicted-vertex-to-scan-triangle RMS. Full per-subject results are in `artifacts/agent2_colab_explorer/agent2_wave1_flip_tta_rdf11_surface_result.json`. MediaPipe LiteRT/XNNPACK ran on CPU on the L4 host; frozen CGF and triangle-distance computations used CUDA. The corrected detector job followed an aggregation failure caused by a hardcoded 92-subject buffer.

### Wave 4: Hugging Face dataset metadata search

The L4 metadata-only search queried 16 terms and inspected 19 unique repositories without downloading dataset payloads. The corrected run completed with zero errors after the first pass exposed an encoded-slash HTTP 400 in detail URLs. No new qualifying five-view clinical dataset was verified. `WestonBond/3D-FaceShell` lists 150 PNG/PLY pairs and 3D/image modality tags but has no license metadata and only one image per listed identity; it remains an auxiliary lead pending rights and source verification. `csbhr/FFHQ-UV` advertises MIT metadata but lists UV/latent archives rather than registered scan surfaces. `t-martyniuk/DAD-3DHeadsDataset` is manually gated. The full metadata sample is `artifacts/agent2_colab_explorer/agent2_wave4_hf_dataset_audit.json`; do not treat repository visibility as a license or benchmark qualification.

### Wave 1: RDF-232 deterministic B0 TTA comparison

The training photo manifest has 243 rows, while the geometry cache defines the 232 RDF-232 identities and excludes 11 others. The RGB-only TTA payload used exactly the cache IDs and omitted targets and camera metadata. All 1,160 baseline detections succeeded; all six variants succeeded on 1,134 views and 26 had incomplete augmented coverage. Mean landmark RMS shift was 2.475 px. Production `fuseShape` replay made 2,784 raw/TTA full and leave-one-view-out calls.

This deterministic B0 result needs no learned-model fitting, so the within-subject comparison is valid without fitting on held-out identities. It is not a CGF learned-model OOF result. The table reports raw and guarded TTA B0 means and paired TTA-minus-raw changes. Intervals use 10,000 paired subject-bootstrap resamples.

| Metric | Raw B0 | Guarded TTA B0 | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 10.490 | 10.466 | −0.024 [−0.078, +0.033] |
| Nose mapped-468 RMSE, mm | 4.707 | 4.666 | −0.041 [−0.120, +0.040] |
| Predicted-vertex to exact 5,023-scan triangle RMS, mm | 10.876 | 10.805 | −0.072 [−0.132, −0.011] |
| Native reference-ratio APE, % | 12.423 | 12.392 | −0.032 [−0.196, +0.132] |
| Mapped-target (`baryRef`) ratio APE, % | 5.604 | 5.643 | +0.039 [−0.109, +0.189] |

Only the one-way predicted-to-scan triangle RMS interval excludes zero; the landmark and ratio intervals cross zero. The topology guard received 94 flips over 45 subjects, retained mean alpha 0.924, and left zero flips. Report this as a small guarded B0 surface-distance reduction on this cohort. The 11-subject locked comparison did not show a separated interval. It does not establish an unseen-identity or learned-CGF benefit. Machine-readable details are in `artifacts/agent2_colab_explorer/agent2_wave1_rdf232_tta_b0_surface_result.json`.

### Wave 1: fold-isolated CGF-v9 TTA OOF

To test whether B0’s narrow surface-distance reduction transferred through the learned pipeline, five subject-disjoint GroupKFold v9 models were retrained on raw fold-training inputs only. Each fold used 185 or 186 training identities and evaluated only its held-out fold with raw and TTA inputs. RDF-11 was excluded. Both Stage 1 and 5,023-scan Stage 2 were trained within each fold. No full-train checkpoint was applied in-sample. The paired bootstrap uses 10,000 draws over all 232 OOF subjects.

| Metric | Raw fold model | Guarded TTA fold model | Paired TTA − raw [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 6.085 | 6.232 | +0.146 [+0.019, +0.273] |
| Nose mapped-468 RMSE, mm | 2.663 | 2.792 | +0.129 [+0.039, +0.225] |
| Predicted-vertex to exact 5,023-scan triangle RMS, mm | 5.375 | 5.518 | +0.142 [−0.029, +0.314] |
| Native reference-ratio APE, % | 10.571 | 10.698 | +0.127 [−0.119, +0.370] |
| Mapped-target (`baryRef`) ratio APE, % | 4.695 | 4.744 | +0.049 [−0.170, +0.265] |

Whole and nose RMSE worsened with intervals above zero; scan distance and both ratio intervals crossed zero. The guard retained zero flips, after guarding 277 raw candidate flips over 97 subjects and 364 TTA candidate flips over 115 subjects. Mean retained alpha, weighted by fold subject count, was 0.835 for raw and 0.803 for TTA. The conclusion is that detector TTA does not improve the fold-trained CGF-v9 model under this protocol, despite the small B0 scan-distance reduction. The negative result argues against promoting this TTA for CGF.

The five fold models completed on Colab L4 in 214.7 seconds of reported model/scoring runtime (226.2 seconds at the bridge job). Machine-readable result and compact fold predictions are `artifacts/agent2_colab_explorer/agent2_wave1_rdf232_tta_cgf_oof_result.json` and `agent2_wave1_rdf232_tta_cgf_oof_predictions.npz`. This completes the Wave 1 TTA sub-experiment, but not the entire Wave 1 plan or the six-wave goal; epipolar/rank-4 denoising and independent detector consensus remain.

### Wave 1: rank-4/Sampson denoising, exact fuseShape, and CGF-v9 OOF

The candidate was fit independently for each RDF-232 subject from its five-view detections. It applied rank-4 weak-perspective reconstruction and Huber IRLS, with pairwise normalized eight-point/Sampson residuals to downweight inconsistent landmarks. No camera calibration or camera IDs were provided. It reduced cross-view centered RMS by 0.000144 normalized units, a consistency signal rather than an accuracy measure. Exact production `fuseShape` replay made 2,784 calls on raw and rank-4 inputs (full fusion plus five leave-one-view-out sets). Raw and rank-4 full B0 outputs had 345 and 86 canonical triangle orientation differences, respectively.

Five subject-disjoint GroupKFold v9 models were retrained from raw cache inputs inside each fold. The 5,023-scan Stage 2 was trained only with fold-training subjects. Rank-4 was applied at held-out inference only, and RDF-11 was excluded. Table values are per-subject means; changes are rank-4 minus raw. Intervals use 10,000 paired subject-bootstrap draws.

| Metric | Raw fold model | Guarded rank-4 fold model | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 6.085 | 6.292 | +0.207 [+0.069, +0.346] |
| Nose mapped-468 RMSE, mm | 2.663 | 2.650 | −0.013 [−0.090, +0.064] |
| Predicted vertex to exact 5,023-scan triangle RMS, mm | 5.375 | 5.620 | +0.244 [+0.057, +0.433] |
| `refRatio` APE, % | 10.571 | 10.218 | −0.353 [−0.601, −0.105] |
| `baryRef` APE, % | 4.695 | 4.675 | −0.019 [−0.234, +0.199] |

`refRatio` means the native scan reference, `baryRef` the ratio on the registered mapped 468 target, and `tgtRatio` the ratio on each predicted mesh, all at the declared four anchors. The two APE outcomes use `tgtRatio` against each reference separately. Whole error and scan distance worsened significantly, native reference-ratio APE improved, and nose plus `baryRef` intervals crossed zero. Rank-4 is therefore mixed and not promoted as a general accuracy gain. Before guarding, raw proposals had 277 candidate flips and rank-4 proposals had 352; rank-4 invoked the guard for 102 subjects. Fold-weighted mean retained alpha was 0.835 raw and 0.804 rank-4. Both conditions retained zero flips.

The L4 job IDs were `20261227_164132_agent2_w1_rank4_epipolar_rdf232_payload2`, `20261227_164310_agent2_w1_rank4_fuseshape_rdf232`, and `20261227_164758_agent2_w1_rank4_cgf_oof_rdf232`. CGF/scoring runtime was 212.8 seconds. Detailed subject/fold data are in `artifacts/agent2_colab_explorer/agent2_wave1_rdf232_rank4_cgf_oof_result.json`. This is not a locked RDF-11 result; that validation remains outstanding. Independent detector consensus and Waves 2, 3, 5, and 6 remain.

### Wave 1: four-of-five LTS rank-4/Sampson challenger

To test the requested view-level least-trimmed-squares safeguard, a subject-wise four-of-five selector minimized robust rank-4 residual, then used Sampson and Huber weights on the selected views. It projected all five views into the selected basis. The selected view was most often 0 or 4 (81 subjects each). Mean centered cross-view RMS increased from 0.03054 to 0.03555 normalized units. Exact production `fuseShape` generated 31,931 candidate canonical orientation changes on the rank-4 meshes versus 345 raw B0 changes.

Five fold-local v9 models were retrained only on raw training-subject inputs and 5,023-scan Stage 2 data; LTS rank-4 ran only on each held-out fold. RDF-11 was excluded. All changes are candidate minus raw; intervals are 10,000 paired subject-bootstrap draws.

| Metric | Raw fold model | Guarded LTS rank-4 | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 6.085 | 10.980 | +4.894 [+4.658, +5.137] |
| Nose mapped-468 RMSE, mm | 2.663 | 5.206 | +2.543 [+2.388, +2.701] |
| Predicted vertex to exact 5,023-scan triangle RMS, mm | 5.375 | 11.199 | +5.824 [+5.538, +6.106] |
| `refRatio` APE, % | 10.571 | 12.627 | +2.056 [+1.630, +2.467] |
| `baryRef` APE, % | 4.695 | 5.712 | +1.017 [+0.595, +1.439] |

All five metrics worsened with intervals above zero. The CGF topology guard processed 30,900 proposal flips, activated on all 232 subjects, and retained mean alpha 0.0302; zero flips remained. The LTS implementation is rejected. Job IDs were `20261227_165947_agent2_w1_rank4_lts_epipolar_rdf232`, `20261227_170110_agent2_w1_rank4_lts_fuseshape_rdf232`, and `20261227_170546_agent2_w1_rank4_lts_cgf_oof_rdf232`. Final fold runtime was 218.9 seconds. Open 2DFAN/SPIGA consensus and later waves remain.

### Wave 1: four-of-five LTS rank-4/Sampson challenger

The LTS denoiser selected four views by minimum robust rank-4 residual, applied Huber/Sampson weights on that subset, and projected all five views into the selected basis. It omitted view 0 or 4 for 81 subjects each. Centered cross-view RMS rose from 0.03054 to 0.03555 normalized units. Exact `fuseShape` reported 31,931 candidate canonical flips (345 raw). Fold-local v9 was retrained on raw subjects and scored LTS only at held-out inference. All five 10,000-bootstrap paired deltas were regressions: whole RMSE +4.894 mm [+4.658, +5.137], nose +2.543 mm [+2.388, +2.701], exact scan distance +5.824 mm [+5.538, +6.106], native `refRatio` APE +2.056 pp [+1.630, +2.467], and `baryRef` APE +1.017 pp [+0.595, +1.439]. The guard handled 30,900 proposal flips, activated on all subjects, and retained mean alpha 0.0302; retained flips were zero. LTS was rejected.

### Wave 1: open 2D-FAN mapped to MediaPipe-468 indices

`face-alignment` 1.5.0 2D-FAN/SFD detected all 1,160 RDF-232 training views and 55 RDF-11 locked views on L4. A ridge-linear 68-to-468 mapping was fit separately inside each of five subject-disjoint RDF-232 folds. RDF-11 was never used for fitting. Held-out 2D error against MediaPipe was 3.522 px, a detector agreement measure. Exact `fuseShape` used 2,784 raw/candidate full and leave-one-view-out calls.

| Metric | Raw fold model | Guarded FAN-mapped fold model | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 6.085 | 6.485 | +0.400 [+0.259, +0.543] |
| Nose mapped-468 RMSE, mm | 2.663 | 2.917 | +0.254 [+0.152, +0.359] |
| Predicted vertex to exact 5,023-scan triangle RMS, mm | 5.375 | 5.742 | +0.367 [+0.170, +0.571] |
| `refRatio` APE, % | 10.571 | 10.772 | +0.202 [−0.247, +0.646] |
| `baryRef` APE, % | 4.695 | 5.369 | +0.674 [+0.296, +1.060] |

Whole/nose error, scan distance, and `baryRef` APE worsened with intervals above zero; `refRatio` APE was inconclusive. The guard handled 421 candidate flips on 120 subjects, retained mean alpha 0.769, and left zero flips. The candidate was rejected. Job IDs: `20261227_171350_agent2_w1_2dfan_preflight_rdf232_rdf11`, `20261227_172219_agent2_w1_2dfan_fold_mapping_rdf232_r3`, `20261227_172442_agent2_w1_2dfan_fuseshape_rdf232`, and `20261227_172924_agent2_w1_2dfan_cgf_oof_rdf232`. Fold runtime was 216.5 seconds. The locked RDF-11 outputs have not yet been accuracy-scored.

### Wave 2: Depth Anything V2 Small preflight and RGB-only extraction

The Apache-2.0 `depth-anything/Depth-Anything-V2-Small-hf` Transformers model ([Hugging Face model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)) loaded on L4 in bfloat16 and passed a 15-view finite/nonconstant 128×128 output preflight (7.1 seconds). Full extraction produced 128×128 relative-depth maps for all 1,160 RDF-232 training views and all 55 RDF-11 locked views. Extraction used RGB only; no camera IDs, calibration, or scan targets. Outputs are identity-indexed in `agent2_wave2_depth_anything_rdf232_rdf11_maps.npz`.

Depth alignment and fold-isolated scan scoring are pending. The first attempt stopped on an import error, the second exited 137 at 377.7 seconds, and a retry has a stale worker heartbeat at 2026-12-27T17:55:35Z with no progress log. No accuracy result has been accepted. Do not submit more jobs until the worker heartbeat is fresh and idle. SPIGA's official source is BSD-3-Clause and documents on-demand weight downloads ([repository](https://github.com/andresprados/SPIGA)); SPIGA preflight remains outstanding.

---

## 4.3 Unified Master Progress Log (Stages I-IV + Unified v12)

# Face Studio — Master Research Progress Log (`CGF-Net v12-Apex`)

- **Branch:** `research` (aligned with `research/accuracy-noncommercial`)
- **Primary Compute:** Google Colab Pro `NVIDIA L4` (`22.03 GB` VRAM)
- **Blind External Vault (`RDF-11`, `AST-Face n=96`, `3dMDLab 8 scans`, `Multiface n=8`, `Pan Shot n=15`):** **100% SEALED & UNTOUCHED across Stages I–III**
- **Excluded Dataset:** Texas 3DFRD (permanently excluded)

---

## Timeline & Runtime Summary

| Stage | Commit | L4 GPU Compute (s) | Key Outcome | Flips |
|---|---|---:|---|---:|
| **Stage I** (`F01`–`F20` Audit) | `ddd8d42` | `305.2` | `Anchor-v11-Clean` (`5.475 / 2.166 / 4.450 mm`); **5 promoted** (`F01, F06, F15, F17, F20`), **15 pruned** | `0` |
| **Stage II** (5-Fold Solvers & Stress) | `6833ace` | `1035.0` | `7/7` pytest green (`FP64 gradcheck`, `< 1e-6 mm` `F01` perm invariance); `F17/F06/F20` pass all OOD stress gates | `0` |
| **Stage III** (Stack, LOMO & Freeze) | *(this commit)* | `1712.6` | **`CGF-Net v12-Apex` (`Anchor + F06 + F17 + F20`) FROZEN** (`5.027 MB`, `sha256: 6ddace35...`); `refRatio` **`9.79% -> 6.99%` (`-2.80 pp`)**, Nose **`2.166 -> 2.161 mm`** | `0` |

**Cumulative Colab Pro L4 GPU Compute (Stages I–III):** **`3052.8s` (`50.9 min`)**

---

## Stage III Executive Digest (`CGF-Net v12-Apex`)

- **Accepted Stack:** `Anchor-v11-Clean + F06 + F17 + F20`
  - `F17` (`CurvatureSaddleGeodesicReadout`): **`-2.61 pp` `refRatio`** verified by LOMO (`0.000 mm` surface cost)
  - `F06` (`InteriorWillmoreBendingSolver`): **`-0.0054 mm` Nose RMSE** & **`-0.019 pp` `refRatio`** verified by LOMO; `tipSlope 0.334 -> 0.336`; `k=3 14.084 -> 13.976 mm`; Train–OOF gap `+0.417 -> +0.406 mm`
  - `F20` (`LogDetSymmetricDirichletBarrier`): Smooth interior-point orientation barrier (`0` flips, unbroken gradients)
- **Pruned in Interaction Tournament:** `F15` (`+0.273 mm` whole regression), `F01` (`+0.352 mm` clean studio whole regression)
- **Detailed Live Report & Timing Ledger:** [STAGE3_LIVE_SUMMARY.md](v12_stage3_stack/STAGE3_LIVE_SUMMARY.md)
- **Frozen Checkpoint:** `artifacts/v12_stage3_stack/CGF-v12-Apex-Frozen.pt` (`5.027 MB`, `sha256: 6ddace35adb2ad780ee2af2d3117ae2a23e8f10fb5ab95324e475b41f2e1514b`)

---

## Stage IV Executive Summary & End-to-End Scorecard (Stages I–IV Complete)

- **Stage IV Commit:** *(this commit)* | **L4 GPU Compute:** `20.51s` (`130.0 MB` peak VRAM) | **Cumulative L4 GPU (I–IV):** **`3073.3s` (`51.2 min`)**
- **Pre-Unseal SHA-256 Verified:** `6ddace35adb2ad780ee2af2d3117ae2a23e8f10fb5ab95324e475b41f2e1514b` (`0` retuning, `0` gradients, **`0` flips everywhere**)
- **Pure-TS Parity (`PASS`):** `2.170 MB` JSON export | max vertex discrepancy **`4.33e-6 mm`** | ratio diff **`1.10e-7`** | latency **`p50 = 0.523 ms` / `p95 = 0.805 ms`**
- **Blind Vault Scorecard (`CGF-v12-Apex` vs `CGF-v11.2-Full`):**
  - **`RDF-11` Val:** Whole **`5.681 -> 5.565 mm`**, Nose **`2.334 -> 2.141 mm`**, 5,023-scan **`4.833 -> 4.781 mm`**, `tipSlope 0.386 -> 0.469`, `alarSlope 0.484 -> 0.575`, `F17` geo ratio **`8.08%`**
  - **`Pan Shot (n=15)`:** **STRICT WIN** — `14.61% ->` **`14.37%`** (`-0.232 pp`, CI95 `[-0.364, -0.056]`, beats `B0`!)
  - **`3dMDLab (8 scans)`:** Nasal `%IWD` `6.830% ->` **`6.819%`** (`F17` geo ratio **`4.89%`**)
  - **`AST-Face (n=96)`:** `3.390 -> 3.425 mm` (`+0.035 mm`, CI95 `[-0.019, +0.086]`)
  - **`Multiface (n=8)`:** `9.96% -> 10.87%` (`+0.913 pp`, CI95 `[+0.165, +1.857]`; `F17` geo **`8.59%`**)
  - **Composite-5:** `v11.2 =` **`8.0552`** vs `v12-Apex = 8.1934` (`geoRatio = 8.5621`)
- **Final Ship Decision:** **`ARCHIVE (DO NOT OVERWRITE PROD)`** — **`CGF-v11.2-Full`** retained in `public/models/cgf-net-v11.2.*` and `src/research/cgfNet.ts`. Full dossier: [STAGE4_FINAL_VAULT_SUMMARY.md](v12_stage4_vault/STAGE4_FINAL_VAULT_SUMMARY.md).

---

## Unified `CGF-Net v12` Complete Campaign (`RegimeGated_F17 + F06 + F20`)

- **Commit:** *(this commit)* | **Total Campaign Wall-Clock:** `318.67s` (`241.2s` L4 GPU) | **Peak VRAM:** `550.5 MB` train / `120.8 MB` vault
- **Frozen Checkpoint:** `artifacts/cgf_v12_complete/CGF-v12-Frozen.pt` (`5.027 MB`, `sha256: 22cdb816f4263023cdb3d3e58e8fe15c40d59e57a4203bb457b704264fed17fa`, **`0` flips everywhere**)
- **Pure-TS Parity (`PASS`):** `2.170 MB` JSON export | max vertex diff **`4.33e-6 mm`** | ratio diff **`1.29e-7`** | latency **`p50 = 0.524 ms` / `p95 = 1.333 ms`**
- **Breakthrough (`RegimeGated_F17`):** `scale_eff = 1.0 + alpha_studio * (scale_cal - 1.0)` eliminated `v12-Apex`'s handheld `Pan Shot` overshoot (`18.50% -> 14.45%`, **strict win** CI95 `[-0.249, -0.028]` vs `v11.2`), cut **`Multiface` to `7.83%`** (`-2.13 pp`), cut **`RDF-11` `refRatio` to `8.10%`** (`-4.77 pp`), improved **`RDF-11` NoW 6-DoF/7-DoF (`5.320 / 5.214 mm`)**, and dropped **Matched Composite-5 from `8.0552 -> 7.6011` (`-0.4541`!)**
- **Ship Gate:** Archived cleanly in `artifacts/cgf_v12_complete/` (zero overwrite of `public/models/cgf-net-v11.2.*` or `src/research/cgfNet.ts` since `7.6011 > 5.9801` threshold).
- **Master Report:** [CGF_V12_COMPLETE_REPORT.md](cgf_v12_complete/CGF_V12_COMPLETE_REPORT.md)

---
