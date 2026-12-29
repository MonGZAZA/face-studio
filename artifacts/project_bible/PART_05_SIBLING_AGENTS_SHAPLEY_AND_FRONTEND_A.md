# PART 05 — Sibling Agents, Shapley/NBV & Frontend Architecture — Sub-Volume A (1/3)

- **Generated:** `2026-12-29T15:39:21.784903+00:00`
- **Project:** Face Studio (`d:\chom\face-studio`, branch `research` / `research/accuracy-noncommercial`)
- **Self-Contained Notice:** All tables, equations, code signatures, tensor metadata, and metrics are embedded directly inside this volume.

---

## 5.1 Agent 2 Final Summary (Segment 1)

**Correction (Wave 49):** Wave 48 marker-specific labels and intervals grouped positions despite varying marker IDs and are invalid. Its subject-average 90/92 result remains valid. See `docs/AGENT2_WAVE49_MARKER_SIGNAL_ASSOCIATIONS.md`.

# Agent 2 Face Studio R&D handoff

Updated: 2026-12-27
Repository: `D:\chom\face-studio`
Branch: `research` (tracks/pushes to `origin/research/accuracy-noncommercial`)

## Purpose and constraints

This handoff summarizes the Agent 2 input-signal, multi-backbone fusion, and true-surface metrology work performed in this checkout. It is intended to give a larger model enough context to continue without access to local files.

- Preserve Agent 1 ownership: no edits to `research/cgf_net*.py` or `src/research/cgfNet.ts` were made for this work.
- Keep evaluation subjects out of training. 3DWF was evaluation-only; Wood and UV used only the existing RDF-232 training split.
- Exclude Texas 3DFRD.
- Require zero retained triangle flips; use subject-level paired uncertainty where reported.
- Do not call point-cloud distance, synthetic data, or nonclinical landmarks clinical validation.
- Heavy GPU work used the user-provided `research/colab_bridge.py` queue on Colab Pro NVIDIA L4; no SSH, ngrok, or Colab browser automation.
- Reports and handoffs are Markdown. No Word/PDF report was produced.

## Completed work

### 1. Existing RDF metrology and signal studies

The detailed measurements, per-subject ledgers, commands, caveats, and prior experiments are in [`EXPANDED_BENCHMARK_REPORT.md`](../external_benchmarks/EXPANDED_BENCHMARK_REPORT.md). Highlights:

- Decomposed the observed-to-468 ratio gap using a row-wise exact additive ledger, with 10,000 paired subject-bootstrap resamples, separately reporting true 3D correspondence RMSE. The decomposition is path-dependent; its curved reconstruction interaction is not a unique causal attribution.
- Covered RDF-232 out-of-fold and RDF-11 locked cohorts. The report includes the measured terms and confidence intervals, exact production `fuseShape` replays, B0 and frozen-model comparisons, dense surface scores, and topology checks.
- Ran cross-fitted trifocal landmark transfer, rank-4 denoising, multi-backbone/model consensus pilots, Wood and UV held-out comparators, VGGTFace-LapBA, and CGF/UV ray-cone consensus. Results are mixed; the report distinguishes wins, regressions, alignment sensitivity, synthetic-only evidence, and experiments that did not improve accuracy.
- In the prior locked ratio ledger, RDF-11 observed gap was 7.775 percentage points [5.173, 10.605], with coarse term 8.514, curvature/chart term −1.344, and curved-reconstruction interaction +0.605. RDF-232 observed gap was 6.664 pp [5.969, 7.378], with coarse term 7.186, curvature/chart −0.948, and interaction +0.425.
- The report preserves the important conclusion that improvements on a particular split or alignment do not establish broad or clinical accuracy.

### 2. External dataset access audit

- DAD-3DHeads val/test are manually gated. The audited archives returned HTTP 401; no authorized token or local archive was available. Sizes were approximately 2.81 GB and 2.41 GB.
- Other considered sources have access/contract/format limits: Pixel-Face signed access; FaceScape license; AST-Face public mesh tier but controlled RGB/textured assets and only three synchronized views; UEA requires a DUA; BIWI lacks the required registered surface truth. See the expanded benchmark report and source audit for details.
- A fully qualifying independent clinical-anchor cohort with the exact registered 5,023-vertex topology remains unavailable. Task 1 is therefore not complete. No restricted archive was bypassed.

### 3. 3DWF evaluation-only cohort and L4 benchmark

Source: [official 3DWF data deposit](https://doi.org/10.21950/UBTZOR), CC BY-NC-SA 4.0. The staging script verified source archive MD5 values and built a deterministic five-view auxiliary subset:

- 92 identities; five distinct RGB views and five matched native registered 2K point clouds per identity.
- Five source-provided 3D marker points per capture; no clinical alar/ICD anchor set and no registered 5,023-vertex topology.
- Five-view 478-point detections staged. Camera calibration was not passed to inference. Native marker identity/pose metadata was only used to choose and match available targets.
- The 3DWF inputs were not used for model fitting. Wood and UV fit only on the RDF-232 training split.
- L4 metric is symmetric distance from sampled predicted mesh to native point cloud and point cloud to sampled mesh, normalized by the source eye-point distance. It is an auxiliary point-cloud score, not the exact point-to-triangle RDF score.

| Model | Symmetric distance (% source eye-point distance) | Surface→cloud | Cloud→surface | Paired difference vs B0, pp [95% CI] |
|---|---:|---:|---:|---:|
| B0 | 11.499 | 9.841 | 13.158 | reference |
| VGGTFace-LapBA | 11.356 | 9.564 | 13.148 | −0.143 [−0.175, −0.113] |
| CGF-v6 Full | 12.284 | 10.276 | 14.292 | +0.785 [+0.568, +1.008] |
| Wood-Prob3DMM-MV | 12.481 | 10.314 | 14.648 | +0.982 [+0.822, +1.139] |
| CGF-v8 Full | 12.704 | 10.567 | 14.841 | +1.205 [+1.036, +1.375] |
| CGF-v9 Full | 12.928 | 10.772 | 15.085 | +1.429 [+1.237, +1.617] |
| UV-GeoMLP-Fusion | 13.833 | 11.526 | 16.140 | +2.334 [+2.164, +2.495] |

All deltas are paired by subject with 10,000 bootstrap resamples. LapBA had a small distance reduction versus B0; each dense model scored higher distance versus B0 on this cohort and metric. These are not clinical conclusions. The topology guard retained zero flipped triangles for every model, with no subject fallbacks. Raw pre-guard candidate flips: v6 65, v8 88, v9 97, LapBA 6, Wood 1,132, UV 1,841. Peak CUDA allocation: 149.65 MiB. Hardware: NVIDIA L4, 22.03 GiB VRAM.

## Colab workflow and execution record

Used the mandated bridge workflow. `status` showed an active, recent L4 heartbeat and idle queue before submissions. The fresh-session smoke test passed: CUDA available, NVIDIA L4 / 22.03 GiB, BF16 throughput 76.4 TFLOPS, and the three pre-staged caches present (`cgf-geometric-cache.npz`, `rgb_patches_cache.npz`, `rdf_5023_scan_cache.npz`). Smoke job: `20261227_144600_smoke_test`, exit 0.

The successful standard bridge command was:

```powershell
py -3 research/colab_bridge.py submit --id agent2_3dwf_surface_models_bridge2 --cmd "python -u research/agent2_3dwf_l4.py" --collect "artifacts/agent2_colab_explorer/agent2_3dwf_surface_result.json" "artifacts/agent2_colab_explorer/agent2_3dwf_model_predictions.npz" --wait --timeout 3600
```

Successful bridge job ID: `20261227_144913_agent2_3dwf_surface_models_bridge2`; exit 0; elapsed 57.99 seconds. The entrypoint verified SHA-256 for the Drive code and payload packages before extracting, then checked the GPU identity and cache before scoring. Three earlier attempts failed before scoring due to Python import path, NumPy 2 compatibility, then stale Drive payload propagation. The fixes were isolated to Agent 2 entry/scoring files; the successful entrypoint waits for the exact package hashes. Earlier failure logs are in the bridge job result logs, and no failed attempt produced benchmark output.

Smoke output also recorded CUDA 13.0 and PyTorch 2.14.1+cu130. Payload prep package hashes at the last staging pass were code `261e1438cf8a04cf10052509264d192f877697264e77bafa9d51b4ad0bc29756` and data `22dcdb20593fb0e5d4bdeaf59c51f756847684b508ba1641cfcf154db7757767`.

## Key files

- `artifacts/external_benchmarks/EXPANDED_BENCHMARK_REPORT.md` — full prior results plus 3DWF outcome and limitations.
- `artifacts/agent2_colab_explorer/agent2_3dwf_surface_result.json` — machine-readable protocol, all subject/model scores, bootstrap intervals, flip audit, and peak memory.
- `artifacts/agent2_colab_explorer/agent2_3dwf_model_predictions.npz` — collected prediction tensors.
- `data/external_bench/3dwf/five_view_auxiliary_manifest.json` and `five_view_auxiliary_478.npz` — staged cohort manifest and detector inputs.
- `scripts/stage_3dwf_auxiliary.py` — source archive extraction, target matching, checksums and manifest creation.
- `scripts/agent2_colab/build_3dwf_fuseshape_inputs.py` — exact production `fuseShape` CPU replay to construct B0 and leave-one-view-out inputs.
- `scripts/agent2_colab/prepare_3dwf_colab_payload.py` — packages data/code/checkpoints with hashes and stages them on Drive.
- `scripts/agent2_colab/score_3dwf_l4.py` — L4 training/evaluation, metric, bootstrap and topology guard.
- `research/agent2_3dwf_l4.py` — flat standard bridge entrypoint under `research/*.py` so bridge auto-sync includes it.
- `artifacts/agent2_colab_explorer/LIVE_LEADERBOARD.md` and `STATE.json` — current explorer state, updated to reflect the completed job.

Raw dataset archives and checkpoint payloads remain local/Drive artifacts and are not intended for Git. The generated JSON/NPZ benchmark artifacts are also kept out of the source commit; this Markdown report and reproducible code are the reviewable handoff.

## Current completion boundary

- Task 2 (exact RDF ratio-gap decomposition) is complete for available RDF-243 truth (232 OOF + 11 locked), including exact additive identity and 10,000-resample intervals.
- Task 3's requested signal/fusion/comparator studies are completed to the extent documented in the expanded report; the new 3DWF test adds an independent 92-person auxiliary surface comparison. Several methods regressed and no general clinical claim is supported.
- Task 1 remains incomplete because a qualifying independent five-view cohort with clinical anchors and compatible registered 5,023-vertex truth could not be accessed. DAD-3DHeads remains gated; do not describe 3DWF as satisfying that contract.
- No Agent 1 files were changed. No deployment was done. The prior Agent 2 commit was pushed to `origin/research/accuracy-noncommercial`; this Wave 1 continuation is being prepared for a separate selective commit.

## Continuation: Wave 1 mirror-equivariant multi-scale TTA (3DWF)

This is a completed external auxiliary pilot, not completion of Wave 1. MediaPipe ran on the Colab L4 worker for all 460 selected RGB views from 92 3DWF identities. Each view was evaluated at scales 0.85, 1.00, and 1.15, with original and mirrored inputs. The detector's normalized points were transformed back into the original image frame. The generated canonical 468-point mirror map was validated as an involution and applied only to the 468 mesh points. Iris points were aggregated from unflipped scale variants because no 478-point canonical mirror map was supplied. Inference did not receive camera IDs, calibration, or extrinsics.

All 460 baseline detections succeeded. All six TTA variants succeeded for 373/460 views; 87 views had incomplete augmented coverage. Seven views had no valid mirrored pair at any scale and used the original-scale baseline. These coverage outcomes are explicitly retained in the per-view JSON. Mean baseline-to-consensus RMS landmark shift was 0.947 px; mean detected-variant RMS disagreement was 1.390 px; median absolute per-landmark TTA shift was 0.542 px. They are detector consistency numbers, not ground-truth accuracy.

Raw and TTA points were passed into the exact production `src/reconstruct/fusion.ts::fuseShape` operator for each subject, for both full five-view and all five leave-one-view-out variants: 1,104 fusion calls. The L4 scorer then evaluated B0, frozen CGF-v6/v8/v9, and VGGTFace-LapBA on the five per-subject native 3DWF point clouds. No 3DWF targets were used for training. Paired TTA-minus-raw symmetric distance changes, normalized by the source eye-point distance, use 10,000 bootstrap draws over the 92 matched subjects:

| Model | Raw distance (% eye-point distance) | TTA distance (% eye-point distance) | Paired change [95% CI], percentage points |
|---|---:|---:|---:|
| B0 | 11.499 | 11.429 | −0.070 [−0.103, −0.037] |
| CGF-v6 Full | 11.965 | 11.789 | −0.176 [−0.303, −0.051] |
| CGF-v8 Full | 12.256 | 12.128 | −0.128 [−0.261, −0.0002] |
| CGF-v9 Full | 12.434 | 12.335 | −0.099 [−0.243, +0.042] |
| VGGTFace-LapBA | 11.358 | 11.302 | −0.056 [−0.087, −0.024] |

On this specific auxiliary cohort and metric, paired intervals exclude zero for B0, CGF-v6, CGF-v8, and LapBA; CGF-v9's interval crosses zero. The topology guard retained zero flips. TTA B0 proposals had 45 pre-guard flips across 26 subjects; the mean retained displacement scale was 0.877. Therefore reported scores use guarded outputs. No clinical-ratio or RDF 5,023-scan conclusion follows from this cohort.

Successful jobs: `20261227_151117_agent2_w1_flip_tta_3dwf_r2`, `20261227_151935_agent2_w1_tta_fuseshape_3dwf`, `20261227_152614_agent2_w1_tta_surface_3dwf_r2`. First-pass failures and their fixes are in `LIVE_LEADERBOARD.md`. Result artifacts: `agent2_wave1_flip_tta_3dwf_result.json`, `agent2_wave1_flip_tta_3dwf_fuseshape_result.json`, and `agent2_wave1_flip_tta_3dwf_surface_result.json`.

The next Wave 1 requirement remains RDF-232 OOF plus RDF-11 locked evaluation with exact 5,023-scan metrics. The six-wave objective remains active; this handoff must not be treated as completion.

## Continuation: locked RDF-11 TTA surface evaluation

The RDF-11 portion of the Wave 1 multi-scale/mirror TTA comparison is now complete. The locked 11 identities were joined across the validation manifest, the pre-existing CGF geometry cache, the TTA detector output, exact production `fuseShape` replay, and the registered 5,023-vertex scan cache. The input contract remained five RGB views without camera IDs, calibration, or extrinsics. The learned CGF checkpoints were frozen; locked RDF targets were used only for scoring. No RDF-11 data entered training, preprocessing fit, thresholds, or TTA selection.

MediaPipe detected all 55 baseline views. Six augmentation variants were all available for 53 views; two views had incomplete coverage. The mean baseline-to-TTA landmark RMS shift was 2.447 px. The production `fuseShape` replay made 132 calls across raw/TTA full and leave-one-view-out cases. Scoring used a topology guard and retained zero triangle flips. For each raw/TTA pair, the L4 produced whole-face and nose RMSE against the mapped 468 target, one-way predicted-vertex-to-registered-scan-triangle RMS, and two distinct ratio errors: `refRatio` is the native locked scan reference; `baryRef` is computed from the registered mapped target; `tgtRatio` is measured on each predicted mesh. All deltas are TTA minus raw and each CI is a 10,000-resample paired subject bootstrap:

| Model | Whole RMSE mm | Nose RMSE mm | Predicted-to-scan RMS mm | Reference-ratio APE pp | Barycentric-target APE pp |
|---|---:|---:|---:|---:|---:|
| B0 | +0.000 [−0.072, +0.072] | +0.052 [−0.052, +0.165] | −0.004 [−0.081, +0.074] | −0.462 [−1.044, +0.084] | +0.020 [−0.530, +0.625] |
| CGF-v6 | −0.176 [−0.881, +0.507] | +0.020 [−0.410, +0.412] | −0.173 [−1.065, +0.668] | −0.161 [−1.187, +0.841] | +0.039 [−0.920, +0.978] |
| CGF-v8 | −0.083 [−0.702, +0.510] | +0.052 [−0.263, +0.323] | −0.055 [−0.851, +0.621] | −0.263 [−1.151, +0.579] | +0.133 [−0.712, +0.879] |
| CGF-v9 | −0.461 [−1.397, +0.352] | −0.111 [−0.625, +0.339] | −0.599 [−1.865, +0.450] | −0.434 [−1.468, +0.566] | +0.376 [−0.675, +1.305] |
| VGGTFace-LapBA | +0.023 [−0.123, +0.169] | +0.067 [−0.115, +0.251] | −0.007 [−0.167, +0.152] | −0.575 [−1.410, +0.185] | −0.076 [−0.901, +0.699] |

All intervals cross zero, so the RDF-11 locked cohort does not demonstrate TTA improvement. The dense metric is explicitly one-way predicted-to-scan distance, not a symmetric Chamfer. MediaPipe LiteRT used CPU/XNNPACK on the L4 host; frozen CGF and scan-distance computation used CUDA. The first detector attempt failed in aggregation because it assumed 92 identities; the corrected retry used the manifest count. Successful job IDs: `20261227_153757_agent2_w1_flip_tta_rdf11_r2`, `20261227_153920_agent2_w1_tta_fuseshape_rdf11`, `20261227_154458_agent2_w1_tta_surface_rdf11`. Machine-readable result: `agent2_wave1_flip_tta_rdf11_surface_result.json`; paired model outputs: `agent2_wave1_flip_tta_rdf11_surface_predictions.npz`.

The next unresolved Wave 1 test is a truly fold-isolated RDF-232 TTA OOF evaluation. Full-train frozen checkpoints must not be scored on their own 232 training identities and labeled OOF. Continue by rebuilding detector-derived fold inputs and training or loading each fold's model only from its fold-train subjects, then score the held-out fold. Keep the six-wave objective active.

## Continuation: Wave 4 public dataset metadata audit

The Colab L4 worker queried 16 Hugging Face search terms and fetched repository details for 19 unique matches. No dataset archives or model weights were downloaded. The first job had a metadata-detail URL encoding bug (HTTP 400); the corrected run preserved the namespace separator and completed with zero query/detail errors. The audit is exploratory metadata, not a usage-rights determination or data-quality validation.

`WestonBond/3D-FaceShell` is a plausible small auxiliary RGB/3D candidate by public listing: `gated=false`, `private=false`, image and 3D modality tags, and 304 files arranged as 150 PNG/PLY pairs. It has no license field in the listing and only one image/PLY pair per indexed identity, so it is not eligible for the five-view clinical contract and remains unstaged pending rights verification. `csbhr/FFHQ-UV` advertises MIT metadata but exposes UV/latent archives rather than registered scan truth. `t-martyniuk/DAD-3DHeadsDataset` is manually gated, matching the existing HTTP 401 finding. No qualifying new benchmark was established. See `agent2_wave4_hf_dataset_audit.json` and `research/agent2_wave4_dataset_hunter_l4.py`.

RDF-232 OOF TTA remains unscored. The local repository contains the official five-view training photos and fold-held-out prediction artifacts, but the available CGF-v6/v8/v9 full checkpoints are trained using the full RDF-232 cohort. Applying them to those same identities would be leakage. Prediction-only fold exports do not let this experiment rerun the model on TTA-derived inputs. A correct comparison requires fold-local model retraining (or fold checkpoints) and the TTA/fuseShape inputs for each held-out subject. The goal remains active.

### RDF-232 deterministic B0 TTA comparison (not learned-CGF OOF)

The raw training image manifest contains 243 subjects, while the geometry cache identifies exactly 232 RDF-232 subjects and leaves 11 identities out. The L4 payload was built only from those exact 232 cache IDs; scan targets, camera IDs, and calibration were not staged for detector inference. Six-scale/flip TTA covered 1,160/1,160 baseline views, with 1,134 views having all six augmentations and 26 incomplete. Mean baseline-to-TTA landmark RMS shift: 2.475 px; mean detected-variant disagreement: 3.065 px. MediaPipe LiteRT/XNNPACK used CPU on the L4 host.

The exact production `fuseShape` replay generated raw and TTA full plus five leave-one-view-out meshes (2,784 calls). This deterministic B0 baseline requires no learned fit and can be compared without fitting on the held-out subjects. It does not make the learned CGF-v6/v8/v9 results OOF. On 232 subjects, paired changes (TTA minus raw) with 10,000 subject-bootstrap resamples were:

| Metric | Raw B0 | Guarded TTA B0 | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 10.490 | 10.466 | −0.024 [−0.078, +0.033] |
| Nose mapped-468 RMSE, mm | 4.707 | 4.666 | −0.041 [−0.120, +0.040] |
| Predicted-vertex to exact 5,023-scan triangle RMS, mm | 10.876 | 10.805 | −0.072 [−0.132, −0.011] |
| Native reference-ratio APE, % | 12.423 | 12.392 | −0.032 [−0.196, +0.132] |
| Mapped-target (`baryRef`) ratio APE, % | 5.604 | 5.643 | +0.039 [−0.109, +0.189] |

Only the one-way predicted-vertex-to-scan-triangle interval excludes zero. The topology guard handled 94 candidate flips over 45 subjects, mean retained alpha 0.924, and zero retained flips. Therefore this is a small guarded B0 dense-distance result; whole/nose RMSE and ratio effects were inconclusive. The RDF-11 locked evaluation also had intervals crossing zero. No broad transfer or learned CGF gain is claimed.

Successful jobs: `20261227_160726_agent2_w1_flip_tta_rdf232_b0_r3`, `20261227_161224_agent2_w1_tta_fuseshape_rdf232_b0`, `20261227_161753_agent2_w1_tta_surface_rdf232_b0_r2`. The two earlier detector launches timed out waiting for Google Drive Desktop to expose the 656 MB archive/manifest; the successful job waited for the archive and verified SHA-256 `55c35e606095a9b51b38d08e05bf83fc6893baf7582ce52b3a86f9a6d4369723`. The first scorer launch stopped on a missing `scripts` import path; the explicit path fix completed on retry. Machine-readable result and predictions: `agent2_wave1_rdf232_tta_b0_surface_result.json` and `agent2_wave1_rdf232_tta_b0_surface_predictions.npz`. The next strict improvement test is CGF TTA with fold-local training/inference; it remains outstanding.

### RDF-232 fold-isolated CGF-v9 TTA OOF

The five-fold subject-disjoint model comparison is now complete. Within each fold, v9 Stage 1 and its 5,023-scan Stage 2 were trained on 185 or 186 raw-cache training identities only. Held-out fold subjects were scored through that fold’s model using both raw full-resolution detector inputs and Wave 1 TTA inputs. RDF-11 was kept out. No full-RDF v9 checkpoint was applied to its own training subjects. The input contract remained five uncalibrated views, with no camera IDs or extrinsics.

| Metric | Raw fold model | Guarded TTA fold model | Paired TTA − raw [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 6.085 | 6.232 | +0.146 [+0.019, +0.273] |
| Nose mapped-468 RMSE, mm | 2.663 | 2.792 | +0.129 [+0.039, +0.225] |
| Predicted-vertex to exact 5,023-scan triangle RMS, mm | 5.375 | 5.518 | +0.142 [−0.029, +0.314] |
| Native reference-ratio APE, % | 10.571 | 10.698 | +0.127 [−0.119, +0.370] |
| Mapped-target (`baryRef`) ratio APE, % | 4.695 | 4.744 | +0.049 [−0.170, +0.265] |

The whole and nose RMSE regressions are statistically separated in this fold OOF comparison. Exact scan distance and ratio intervals cross zero. The topology guard left zero retained flips; before the guard, raw predictions had 277 candidate flips over 97 subjects and TTA had 364 over 115 subjects. Fold-weighted mean retained alpha was 0.835 raw and 0.803 TTA. This is a negative TTA result for CGF-v9, even though deterministic B0 showed a small 0.072 mm scan-distance reduction. The stricter learned-model outcome rejects promoting this TTA method for CGF.

Job `20261227_162521_agent2_w1_tta_cgf_oof_rdf232` completed in 226.2 seconds. The scorer saved per-fold prediction checkpoints and then collected the aggregated JSON and NPZ. There were no failed folds. This result does not complete Wave 1: the requested epipolar/rank-4 denoiser and open detector-consensus comparisons are still outstanding. Continue with the active six-wave goal.

### RDF-232 rank-4/Sampson denoising with fold-isolated CGF-v9 OOF

The rank-4 candidate uses per-subject weak-perspective rank-4 reconstruction of the five-view 10×468 landmark matrix, with Huber IRLS and pairwise normalized eight-point/Sampson residual weighting. It uses no camera IDs or calibration and fits no cross-subject denoiser parameters. Its mean centered cross-view residual decreased by 0.000144 normalized units, a consistency diagnostic only. The rank-4 x/y landmarks replaced detector x/y values; z and the 10 iris points were preserved. Production `fuseShape` was replayed on 232 cache-aligned identities for raw and candidate inputs, full five-view fusion and each leave-one-view-out case (2,784 calls).

For the accuracy test, five GroupKFold v9 models were retrained independently using raw fold-training inputs and 5,023-scan Stage 2 targets; rank-4 processing was applied only to held-out inference. RDF-11 remained excluded. All deltas below are rank-4 minus raw, over 232 paired subjects with 10,000 bootstrap resamples. Lower is better.

| Metric | Raw fold model | Guarded rank-4 fold model | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 6.085 | 6.292 | +0.207 [+0.069, +0.346] |
| Nose mapped-468 RMSE, mm | 2.663 | 2.650 | −0.013 [−0.090, +0.064] |
| Predicted vertex to exact 5,023-scan triangle RMS, mm | 5.375 | 5.620 | +0.244 [+0.057, +0.433] |
| `refRatio` APE, % | 10.571 | 10.218 | −0.353 [−0.601, −0.105] |
| `baryRef` APE, % | 4.695 | 4.675 | −0.019 [−0.234, +0.199] |

`refRatio` is the native scan reference ratio; `baryRef` is measured from the registered mapped target; `tgtRatio` is measured from each predicted mesh at the same four anchors. The two reported ratio errors are APE of `tgtRatio` against `refRatio` and against `baryRef`, kept separate. Native reference-ratio APE improved, while whole-face error and exact scan distance worsened with intervals excluding zero. Nose and mapped-target ratio intervals crossed zero. The guarded result is mixed and does not support promoting rank-4 as a general accuracy improvement. Fold guards handled 277 raw and 352 rank-4 proposal flips; rank-4 triggered the guard on 102 subjects, with fold-weighted mean alpha 0.804 versus 0.835 for raw. Retained flips were zero.

Jobs `20261227_164132_agent2_w1_rank4_epipolar_rdf232_payload2`, `20261227_164310_agent2_w1_rank4_fuseshape_rdf232`, and `20261227_164758_agent2_w1_rank4_cgf_oof_rdf232` ran on Colab Pro NVIDIA L4 (22.03 GiB); CGF/scoring runtime was 212.8 seconds. Results and per-subject metrics: `agent2_wave1_rdf232_rank4_cgf_oof_result.json`; predictions and resumable fold files are in the corresponding `*_predictions.npz` and `*_folds/`. Rank-4 has not yet been evaluated on the locked RDF-11 cohort. Independent detector consensus and Waves 2, 3, 5, and 6 remain active.

### RDF-232 four-of-five LTS rank-4/Sampson challenger

To implement the Wave 1 view-level least-trimmed-squares safeguard, the per-subject denoiser selected four of five views by the smallest robust rank-4 residual, used pairwise Sampson and Huber weights on the selected views, and projected all five views into that selected basis. The trim diagnostics most often omitted view 0 or 4 (81 subjects each); mean centered cross-view RMS increased from 0.03054 to 0.03555 normalized units. Exact production `fuseShape` produced 31,931 candidate canonical orientation changes across the 232 rank-4 meshes (raw B0 had 345).

The same five subject-disjoint fold-local v9 models were retrained from raw fold-training inputs; LTS rank-4 was used only on held-out inference. RDF-11 was excluded. Deltas below are candidate minus raw with 10,000 paired subject-bootstrap resamples.

| Metric | Raw fold model | Guarded LTS rank-4 | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 6.085 | 10.980 | +4.894 [+4.658, +5.137] |
| Nose mapped-468 RMSE, mm | 2.663 | 5.206 | +2.543 [+2.388, +2.701] |
| Predicted vertex to exact 5,023-scan triangle RMS, mm | 5.375 | 11.199 | +5.824 [+5.538, +6.106] |
| `refRatio` APE, % | 10.571 | 12.627 | +2.056 [+1.630, +2.467] |
| `baryRef` APE, % | 4.695 | 5.712 | +1.017 [+0.595, +1.439] |

This is a clear falsification: all five metrics worsened with intervals above zero. The CGF topology guard handled 30,900 candidate flips, activated on all 232 subjects, and retained only 0.030 mean proposal alpha; retained flips were zero. LTS was not promoted. Jobs `20261227_165947_agent2_w1_rank4_lts_epipolar_rdf232`, `20261227_170110_agent2_w1_rank4_lts_fuseshape_rdf232`, and `20261227_170546_agent2_w1_rank4_lts_cgf_oof_rdf232` ran on L4; the final fold job took 218.9 seconds.

### Four-of-five LTS rank-4/Sampson challenger

To implement the Wave 1 view-level least-trimmed-squares safeguard, the per-subject denoiser selected four of five views by the smallest robust rank-4 residual, used pairwise Sampson and Huber weights on selected views, and projected all five into the selected basis. The trim diagnostics most often omitted view 0 or 4 (81 subjects each); centered cross-view RMS rose from 0.03054 to 0.03555 normalized units. Exact `fuseShape` reported 31,931 candidate canonical orientation changes on rank-4 meshes, versus 345 on raw B0.

The five-fold v9 models were independently trained using raw fold-training subjects and 5,023-scan Stage 2 targets; LTS rank-4 was used only at held-out inference. RDF-11 was excluded. Deltas are candidate minus raw; intervals use 10,000 paired subject-bootstrap resamples.

| Metric | Raw fold model | Guarded LTS rank-4 | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 6.085 | 10.980 | +4.894 [+4.658, +5.137] |
| Nose mapped-468 RMSE, mm | 2.663 | 5.206 | +2.543 [+2.388, +2.701] |
| Predicted vertex to exact 5,023-scan triangle RMS, mm | 5.375 | 11.199 | +5.824 [+5.538, +6.106] |
| `refRatio` APE, % | 10.571 | 12.627 | +2.056 [+1.630, +2.467] |
| `baryRef` APE, % | 4.695 | 5.712 | +1.017 [+0.595, +1.439] |

All five metrics worsened with intervals above zero. The topology guard handled 30,900 proposal flips, activated on all 232 subjects, and retained mean alpha 0.0302; retained flips were zero. This LTS configuration was rejected. Job IDs: `20261227_165947_agent2_w1_rank4_lts_epipolar_rdf232`, `20261227_170110_agent2_w1_rank4_lts_fuseshape_rdf232`, and `20261227_170546_agent2_w1_rank4_lts_cgf_oof_rdf232`; fold runtime was 218.9 seconds.

### Open 2D-FAN/SFD backbone mapped to 468 points

The open `face-alignment` 1.5.0 2D-FAN/SFD detector returned valid landmarks for all 1,160 RDF-232 training views and 55 RDF-11 locked views on Colab L4. A ridge-linear mapping from the 68 FAN landmarks to MediaPipe's 468 indices was fit inside each RDF-232 subject-disjoint fold, using fold-training subjects only. RDF-11 was not used in mapping fit. Mean held-out mapping error versus MediaPipe was 3.522 px; this agreement statistic is not an accuracy measure. Exact production `fuseShape` replay covered 2,784 raw/candidate full and LOO cases.

| Metric | Raw fold model | Guarded FAN-mapped fold model | Paired delta [95% CI] |
|---|---:|---:|---:|
| Whole mapped-468 RMSE, mm | 6.085 | 6.485 | +0.400 [+0.259, +0.543] |
| Nose mapped-468 RMSE, mm | 2.663 | 2.917 | +0.254 [+0.152, +0.359] |
| Predicted vertex to exact 5,023-scan triangle RMS, mm | 5.375 | 5.742 | +0.367 [+0.170, +0.571] |
| `refRatio` APE, % | 10.571 | 10.772 | +0.202 [−0.247, +0.646] |
| `baryRef` APE, % | 4.695 | 5.369 | +0.674 [+0.296, +1.060] |

The 2D-FAN mapping worsened whole and nose error, scan distance, and `baryRef` APE; only native reference-ratio APE remained inconclusive. The guard processed 421 candidate flips, activated on 120 subjects, retained mean alpha 0.769, and left zero flips. No promotion. RDF-11 detector coverage was established but the mapped output has not been scored there. Job IDs: `20261227_171350_agent2_w1_2dfan_preflight_rdf232_rdf11`, `20261227_172219_agent2_w1_2dfan_fold_mapping_rdf232_r3`, `20261227_172442_agent2_w1_2dfan_fuseshape_rdf232`, and `20261227_172924_agent2_w1_2dfan_cgf_oof_rdf232`. Fold runtime was 216.5 seconds.

### Wave 2: Depth Anything V2 Small preflight and extraction

The Hugging Face Transformers checkpoint `depth-anything/Depth-Anything-V2-Small-hf` is listed as Apache-2.0 and documents `AutoImageProcessor`/`AutoModelForDepthEstimation` inference ([model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)). The L4 preflight loaded it in bfloat16 and produced finite, nonconstant 128×128 relative-depth maps for 15 views in 7.1 seconds. Full RGB-only extraction then completed 1,160 RDF-232 training views and 55 RDF-11 locked views, also in bfloat16, with no camera metadata or scan targets used. The compact maps and identity/view manifest are `agent2_wave2_depth_anything_rdf232_rdf11_maps.npz`; metadata is in `agent2_wave2_depth_anything_rdf232_rdf11_result.json`. These are relative monocular maps, not metric depth.

The depth-to-ray alignment and scan scorer completed on Colab L4 after fixing repeated compressed-NPZ decompression and a batched linear-solve shape issue. Each of five RDF-232 subject-disjoint folds chose gamma 0: all nonzero guarded corrections increased training whole RMSE. Thus all five held-out metrics were unchanged (0.000 delta and `[0, 0]` paired 95% CI for whole, nose, exact scan distance, `refRatio` APE, and `baryRef` APE; 10,000 resamples); retained flips were zero. This is a measured no-op and depth correction is rejected. Result/predictions are `agent2_wave2_depth_align_consensus_oof_result.json` and `agent2_wave2_depth_align_consensus_oof_predictions.npz`; successful job `20261227_182646_agent2_w2_depth_align_consensus_oof_rdf232_r8` took 47.6 seconds. A SPIGA WFLW preflight/extraction is currently the next Wave 1 experiment. SPIGA package metadata lists BSD-3-Clause; official pretrained WFLW weights are available from the public `aprados/spiga` Hugging Face repository ([model repository](https://huggingface.co/aprados/spiga)).

### Open SPIGA WFLW mapped-backbone challenger

The public SPIGA WFLW checkpoint produced valid 98-point detections for all RDF-232 and locked RDF-11 views on the L4. Its fold-local 98-to-468 mapping had 2.947 px held-out agreement error against MediaPipe, which is not a ground-truth accuracy metric. Exact production `fuseShape` replay covered 2,784 raw/candidate cases (raw B0 had 345 canonical flips; SPIGA candidate B0 had 249). Five fold-specific CGF v9 models trained with RDF-232 fold-train subjects and scans only. The topology guard retained zero flips.

Across 232 paired OOF subjects, SPIGA mapping worsened whole RMSE by 0.185 mm [0.062, 0.311] and nose RMSE by 0.133 mm [0.044, 0.226]. Exact scan distance increased 0.132 mm [−0.037, 0.302], native `refRatio` APE decreased 0.178 percentage points [−0.568, 0.200], and `baryRef` APE increased 0.023 points [−0.307, 0.349]. Each interval used 10,000 subject bootstrap resamples. The clearly worse whole/nose results and otherwise inconclusive intervals do not justify promotion. RDF-11 was extraction-only and remained locked. Job sequence: `20261227_182922_agent2_w1_spiga_extract_rdf232_rdf11`, `20261227_183331_agent2_w1_spiga_mapping_oof_rdf232`, `20261227_183436_agent2_w1_spiga_fuseshape_rdf232`, `20261227_184002_agent2_w1_spiga_cgf_oof_rdf232` (228.9 seconds).

### DINOv2-Small residual teacher and locked RDF-11 check

Frozen DINOv2-Small patch features were extracted from five RGB face crops and sampled at the raw MediaPipe-468 landmarks. A fixed random projection reduced each view/landmark feature from 384 to 64 dimensions. On RDF-232, the residual mapper used visibility-weighted features, per-region ridge regression, and four inner subject-group folds for ridge/gamma selection inside each of five outer folds. Across 232 OOF subjects, whole RMSE improved by 0.141 mm [0.078, 0.195] lower, nose by 0.136 [0.077, 0.194], exact 5,023-scan distance by 0.361 [0.290, 0.421], `refRatio` APE by 0.825 pp [0.679, 0.964], and `baryRef` APE by 0.221 pp [0.061, 0.377]. The signs here are written as gain magnitudes; the paired candidate-minus-raw deltas in result JSON are negative. All intervals excluded zero and retained flips were zero.

Using the modal RDF-232 selection (ridge 3, gamma 1), the mapper was fit on RDF-232 and evaluated once on locked RDF-11, with no RDF-11 targets used for fitting or tuning. On 11 subjects, exact scan distance improved by 0.463 mm [0.332, 0.582] lower, native `refRatio` APE by 1.125 pp [0.607, 1.482], whole RMSE by 0.208 mm [0.019, 0.393], and nose by 0.264 [−0.003, 0.498] which narrowly crossed zero; `baryRef` was inconclusive. Retained flips were zero. This is the first positive Wave 2 teacher. Hugging Face marks its converted DINOv2-Small checkpoint Apache-2.0; the official upstream DINOv2 README states the model weights use the FAIR Noncommercial Research License. Results: `agent2_wave2_dinov2_small_residual_cgf_oof_result.json` and `agent2_wave2_dinov2_small_locked_rdf11_result.json`.

### Distilled 64x64 five-view student

The compact student was distilled from cross-fitted DINO residual targets using five 64x64 RGB face crops. It contains 50,443 parameters; its compressed weights occupy 194,269 bytes. On five-fold RDF-232 subject-group OOF evaluation, it improved all five registered metrics versus raw CGF-v9, with 10,000 paired subject bootstrap resamples and zero retained flips: whole RMSE −0.151 mm [−0.179, −0.121], nose −0.140 [−0.189, −0.088], exact 5,023-scan distance −0.349 [−0.374, −0.323], `refRatio` APE −0.839 percentage points [−0.955, −0.714], and `baryRef` APE −0.250 points [−0.390, −0.107].

The final student trained on RDF-232 teacher OOF targets was evaluated once on locked RDF-11; its labels were not used for training or selection. Paired student-minus-raw results on 11 subjects were whole RMSE −0.215 mm [−0.393, −0.038], nose −0.231 [−0.430, +0.007], exact scan distance −0.450 [−0.574, −0.313], `refRatio` APE −1.107 points [−1.437, −0.638], and `baryRef` APE −0.077 [−0.771, +0.611]. Whole, exact scan and `refRatio` intervals excluded zero; nose and `baryRef` remained inconclusive. Retained flips were zero. The OOF and locked result JSON files are `agent2_wave2_dinov2_student_distill_cgf_oof_result.json` and `agent2_wave2_dinov2_student_locked_rdf11_result.json`.

A pure TypeScript inference port matched the locked L4 residuals with maximum absolute error 3.59e-5 and RMSE 5.79e-6. Node CPU timing over 11 subjects was 3.56 ms mean and 3.75 ms p95. The browser timing gate is still open: browser-control failed to initialize in this session, and Node results are not a substitute for browser measurement. Keep the model research-only until actual browser latency is measured.

### Wave 3 SH9 photometric cue residual

The existing canonical RGB/SH9 cache was converted into 18 features per canonical vertex: photo-minus-proxy normal, photo-consistency, albedo, mean RGB, visible-view fraction, and mean per-view SH9 lighting. A region-wise ridge mapper predicted CGF-v9 residuals. Ridge, correction scale and screened graph-Laplacian smoothing were selected with four inner subject folds inside each of five outer RDF-232 folds. The folds selected ridge 0.1/0.1/0.01/0.01/0.1, gamma 1 and beta 0.05. Residuals were capped at 1.5 mm and topology guarded.

On 232 OOF subjects with 10,000 paired bootstrap resamples, SH9 plus screened residual changed whole RMSE by −0.144 mm [−0.175, −0.113], nose by −0.129 [−0.186, −0.071], exact 5,023-scan distance by −0.340 [−0.368, −0.313], `refRatio` APE by −0.825 percentage points [−0.991, −0.660], and `baryRef` APE by −0.144 [−0.322, +0.034]. The first four improved; `baryRef` remained inconclusive. Mean raw/candidate predicted `tgtRatio` was 1.12153/1.10732; mean `refRatio` was 1.03692 and mean `baryRef` was 1.10613. Retained flips were zero.

The locked RDF-11 model used ridge 0.1, gamma 1, beta 0.05 fixed by RDF-232 selection. No RDF-11 targets were used for fitting or tuning. On 11 subjects, whole RMSE changed −0.171 mm [−0.334, −0.009], nose −0.147 [−0.380, +0.112], exact scan −0.371 [−0.497, −0.238], `refRatio` APE −1.153 [−1.606, −0.620], and `baryRef` APE +0.059 [−0.722, +0.817]. Mean raw/candidate predicted `tgtRatio` was 1.15248/1.13892; mean `refRatio` was 1.04221 and mean `baryRef` was 1.11794. Whole, exact scan and `refRatio` intervals excluded zero; nose and `baryRef` were inconclusive. Retained flips were zero.

This is a positive SH9 cue-driven residual mapper with screened graph smoothing. It is not a full dense Poisson normal integration or production promotion. Results: `agent2_wave3_shading_residual_cgf_oof_result.json` and `agent2_wave3_shading_locked_rdf11_result.json`.

### Wave 5 fixed-camera quality stress (partial scope)

The existing cached fifth-view replay tested 11 locked identities from a 24-camera fixed pool. Four extreme-yaw candidates per subject were synthetically degraded with landmark jitter and far-side attenuation. In frozen CGF-v5-Full, the combined active policy selected zero degraded candidates, whereas max-yaw spread selected a degraded view for all 11 subjects. Combined minus max-yaw was +0.364 mm whole RMSE [−0.055, +0.805], +0.319 mm nose [ +0.023, +0.637], −0.078 mm exact scan [−0.512, +0.408], +0.749 mm tip projection [−0.567, +2.009], and +0.542 points `baryRef` APE [−0.272, +1.387]. It avoided the injected poor views but did not prove a net accuracy gain. This prior artifact has no verifiable GPU name and is not a true 30-frame phone sweep; Wave 5 remains open.

### Wave 6 DINO plus SH9 blend

The convex blend weight selected from RDF-232 OOF whole RMSE was 50% SH9 and 50% DINO student. Across 232 OOF subjects, whole RMSE delta was −0.157 mm [−0.185, −0.129], exact scan delta −0.349 [−0.372, −0.325], with 10,000 paired bootstrap resamples and zero retained flips. On locked RDF-11, the blend versus raw improved whole RMSE −0.201 mm [−0.364, −0.040], exact scan −0.412 [−0.531, −0.286], and native `refRatio` APE −1.130 points [−1.484, −0.658]. Nose and `baryRef` intervals crossed zero. Mean predicted `tgtRatio` changed 1.15248 to 1.13916; mean `refRatio` was 1.04221 and `baryRef` 1.11794.

Direct locked comparison to the DINO student found hybrid-minus-student exact scan +0.039 mm [+0.003, +0.092], significantly worse; the other four intervals crossed zero. Compared with SH9 alone, exact scan improved −0.041 mm [−0.094, −0.003] while other intervals crossed zero. The blend did not beat the DINO student consistently and is not promoted. Results are `agent2_wave6_student_shading_pareto_result.json` and `agent2_wave6_student_shading_pareto_locked_comparison.json`.

### Wave 7 conformal uncertainty heatmap

The five leave-one-view-out B0 meshes supplied per-vertex coordinate spread, median absolute spread, maximum displacement and B0 coordinates. A ridge model predicted CGF-v9 per-vertex absolute error in log space. Each outer RDF-232 fold separated proper-training and calibration subjects; calibration used each subject's 90th-percentile residual across vertices. The held-out check measured both vertex-level coverage and how many subjects reached 90% vertex coverage.

On 232 OOF subjects, mean vertex coverage was 96.42% [95.84%, 96.95%], and 93.10% [89.66%, 96.12%] of subjects reached at least 90% coverage. On locked RDF-11, mean vertex coverage was 95.51% [93.71%, 97.03%], with 10/11 subjects meeting the threshold (bootstrap CI 72.73%–100%). Mean calibrated marginal upper bound was 13.64 mm [13.27, 14.02], versus 4.98 mm [4.21, 5.84] mean actual vertex error. The simultaneous whole-mesh bound averaged 34.95 mm and covered all 11 locked subjects. These bounds remain conservative. This is uncertainty calibration only: meshes were unchanged and zero orientation flips were verified on RDF-232 and RDF-11. Result: `agent2_wave7_conformal_surface_uncertainty_result.json`.
# Wave 5 synthetic sweep update (2026-12-27)

Completed a bounded synthetic 30-frame selection replay on the Colab L4 worker using the 11 locked RealDenseFace validation identities. Each trajectory resampled 24 fixed real photos, varied scale, injected five blur spikes, and ran MediaPipe FaceLandmarker; 326/330 generated frames were detected. This is not a real phone video, and no real blink or micro-expression sequence was evaluated. Calibration was used only to construct source-photo trajectories and was not given to the selector.

Compared a greedy quality-weighted D-optimal five-frame selector with five evenly spaced detected frames, then ran both through exact production `fuseShape` with the Thai profile prior. Selector minus uniform changes were −0.172 mm whole-face RMSE [−1.007, +0.628] and −0.324 mm nose RMSE [−0.918, +0.195]. CIs are paired subject bootstrap with 10,000 resamples; both include zero. Triangle orientation reversals versus registered targets totaled 300 for uniform and 302 for determinant selection. The unguarded results fail the zero-flip gate, so the selector is not promoted and `captureGuidance.ts` is unchanged.

The job ran on an L4 worker, but MediaPipe reported its CPU accelerator and `fuseShape` ran in Node; no GPU acceleration claim is made. Frozen CGF-v5 inference and local burst fusion were not included. This is partial Wave 5 evidence and does not close the requested realistic phone sweep. Code: `research/agent2_wave5_video_sweep.py`. Result: `artifacts/agent2_colab_explorer/agent2_wave5_video_sweep_result.json`. Job: `20261227_203500_agent2_wave5_30frame_sweep_l4_r6`.



## Wave 5: RDF-232 30-frame sweep and topology-gated selector (2026-12-27)

Expanded the small validation pilot to the 232-subject RealDenseFace training cohort, using 1,670 source photographs from the fixed multi-camera captures. Each subject had a synthetic 30-step yaw path, scale variation, five blur spikes and three synthetic eye-line occlusions. MediaPipe detected 6,901/6,960 frames. Camera calibration was used only to map the trajectory to source photos and was absent from selector inputs. This is temporal resampling of real fixed-camera photographs, not a rendered scan or actual smartphone video.

Compared five evenly spaced detected frames with a greedy quality-weighted D-optimal selector, then replayed each set through exact production `fuseShape`. On RDF-232, unguarded determinant-minus-uniform deltas were −0.327 mm whole-face RMSE [−0.465, −0.184] and −0.441 mm nose RMSE [−0.627, −0.257] (10,000 paired subject-bootstrap resamples). Uncorrected meshes had 6,544 and 6,551 target-relative triangle reversals.

Both selectors then passed through the existing local Jacobian topology guard against each subject's cached B0 baseline; target labels were not used by the guard. All 464 retained predictions had zero flips. Guarded determinant-minus-uniform deltas were −0.349 mm whole-face RMSE [−0.508, −0.194] and −0.434 mm nose RMSE [−0.625, −0.248]. Mean displacement retention was 94.57% for determinant selection and 95.06% for uniform. This is a significant train-cohort result, but it is not an OOF learned-model result.

A locked RDF-11 simulation used the same detector, transforms, selector and guard on 24 fixed views per subject. It detected 328/330 frames and retained zero flips across all 22 meshes. Guarded determinant-minus-uniform deltas were +0.337 mm whole-face [−0.495, +1.168] and +0.035 mm nose [−0.708, +0.574], both inconclusive. Do not promote the selector. Local burst fusion, frozen CGF-v5 inference, actual phone video, and exact 5,023-scan surface distance remain untested. MediaPipe logged its CPU accelerator; topology guarding used the L4 GPU.

Evidence: `artifacts/agent2_colab_explorer/agent2_wave5_rdf232_sweep_result.json` and `agent2_wave5_rdf232_topology_guard_result.json`; locked result `agent2_wave5_rdf11_locked_guarded_result.json`. L4 jobs: `20261227_210503_agent2_wave5_rdf232_30frame_sweep` (338 s), `20261227_211227_agent2_wave5_rdf232_topology_guard_score` (completed), and `20261227_211531_agent2_wave5_rdf11_locked_sweep_guarded_r2` (32 s).

### Wave 5 condition-number selector follow-up (2026-12-27)

Added a greedy condition-number policy, scoring each candidate as `-log(cond(information)) + 0.25*log(quality)`, alongside uniform and quality-weighted D-optimal selection. It used the same 232-subject synthetic 30-frame replay, the same frozen detections and exact `fuseShape` outputs, and the same B0-relative local Jacobian topology guard. All 696 guarded predictions had zero retained triangle flips. Condition minus uniform guarded whole-face RMSE was −0.367 mm [−0.526, −0.208]; nose RMSE was −0.274 mm [−0.414, −0.137], using 10,000 paired-subject bootstrap resamples. Mean displacement retention was 94.22% for condition selection, 94.57% for determinant selection and 95.06% for uniform. These are training-cohort results, not OOF learned-model results.

The locked RDF-11 rerun detected 328/330 synthetic frames and had zero flips across all 33 guarded outputs. Condition-minus-uniform whole-face RMSE was −0.240 mm [−0.982, +0.523], and nose RMSE was −0.055 mm [−0.847, +0.622]. Both intervals include zero, so condition-number selection is not promoted. The locked result does not replicate a reliable gain. MediaPipe used its CPU accelerator; the worker was an NVIDIA L4. This remains fixed-camera photo resampling and does not evaluate captured phone video, local burst fusion, frozen CGF-v5 inference or exact 5,023-scan surface distance.

Evidence: `agent2_wave5_rdf232_condition_sweep_result.json`, `agent2_wave5_rdf232_condition_guard_result.json`, and `agent2_wave5_rdf11_condition_guarded_result.json`. L4 jobs: `20261227_212203_agent2_wave5_rdf232_condition_number_selector` (325 s), `20261227_212818_agent2_wave5_rdf232_condition_topology_guard` (13 s), and `20261227_213040_agent2_wave5_rdf11_condition_locked_guard_r2` (27 s). The first locked attempt failed on a 22-versus-33 baseline batch shape mismatch; the corrected rerun completed successfully.

## Wave 8: Bilateral asymmetry preservation audit (2026-12-27)

Compared raw CGF-v9 meshes with the RDF-232 OOF-trained DINO student using registered 5,023-scan targets. The metric measures the error in the bilateral asymmetry vector over 220 reciprocal nearest-template sagittal vertex pairs; the nose subset contains 38 pairs. It reports geometry only and is not a clinical asymmetry or attractiveness measure. No parameters or thresholds were fit on RDF-11. Subject-level paired bootstrap used 10,000 resamples.

On RDF-232 OOF, student-minus-raw asymmetry error increased by +0.059 mm whole-face [+0.035, +0.086]. Nose asymmetry error changed −0.002 mm [−0.013, +0.009], inconclusive. On locked RDF-11, whole-face changed +0.071 mm [−0.017, +0.199] and nose +0.026 mm [−0.023, +0.068], both inconclusive. Therefore the student does not demonstrate better asymmetry preservation; the whole-face OOF metric is significantly worse.

All predictions were checked and re-guarded against the exact production B0 mesh and triangle ordering. The train student had one pre-guard flip and locked student had three; the existing B0-relative local Jacobian guard removed them, leaving zero flips in both cohorts. This exposed that the earlier locked student artifact had been guarded relative to raw CGF instead of production B0. No model or product code was changed. The canonical 468-vertex mirror map is nearest-neighbor and reciprocal on the fixed template.

Evidence: `agent2_wave8_asymmetry_preservation_result.json`; code: `research/agent2_wave8_asymmetry_preservation_l4.py`. Colab Pro NVIDIA L4 job: `20261227_214421_agent2_wave8_asymmetry_preservation_b0_guarded` (6.64 s).

## Wave 9: Perspective correction, exact fusion and nested blend selection (2026-12-27)

### Zero-calibration signal screen

Applied the existing read-only `perspective_unwarp_views` helper to cached uncalibrated five-view canonical landmarks, using a fixed 136-vertex forehead/eye rigid set. The visibility-weighted per-view proxy improved RDF-232 whole-face RMSE by −0.241 mm [−0.258, −0.225] and nose RMSE by −0.184 mm [−0.212, −0.157]. On locked RDF-11 the changes were −0.243 mm [−0.296, −0.193] and −0.141 mm [−0.220, −0.061]. Visibility-weighted mean fusion showed similar gains. The proxy is not exact production fusion and was only a screening result.

### Exact production `fuseShape` perspective option

Ran the same raw five-view MediaPipe detections through exact `fuseShape` with the default production prior and only its existing `perspective` option changed. Perspective-off reproduced cached production B0 exactly (maximum coordinate difference 0). On RDF-232, perspective-on minus perspective-off was −0.897 mm whole-face RMSE [−0.981, −0.814], +0.632 mm nose RMSE [+0.361, +0.902], and −1.625 mm predicted-vertex-to-5,023-scan distance [−1.730, −1.520]. On locked RDF-11 the changes were −0.993 mm whole-face [−1.147, −0.840], +0.447 mm nose [−0.614, +1.436], and −1.716 mm scan distance [−1.913, −1.509]. Full perspective still trades a whole-face/scan gain for worse OOF nose error. Candidates had zero flips after the production B0 guard.

### Nested train-only blend search

Interpolated between exact perspective-off and guarded perspective-on meshes over γ ∈ {0, .25, .5, .75, 1}. In each of five RDF-232 outer subject folds, the selector used only the other four folds and required paired-bootstrap 95% upper bounds below zero for whole-face, nose and exact scan deltas; all five folds selected γ=.5. Against cached production B0, locked γ=.5 changed whole-face RMSE by −0.827 mm [−0.930, −0.722], nose by −0.718 mm [−1.246, −0.180], and exact scan distance by −1.021 mm [−1.133, −0.898]. Locked `refRatio` APE improved by −1.176 percentage points [−1.747, −0.663]. `baryRef` was inconclusive at −0.461 [−1.234, +0.271]. Train-only selected γ=.5 in every fold. All final meshes had zero B0-relative flips.

This remains a research candidate, not a product change. `fuseShape` source is Agent 1 read-only; no product file was edited. Browser p95 latency and full client integration have not been measured. Evidence: `agent2_wave9_perspective_selfcalibration_result.json`, `agent2_wave9_exact_fuseshape_perspective_result.json`, and `agent2_wave9_perspective_gamma_oof_locked_result.json`. Code: `agent2_wave9_perspective_selfcal_l4.py`, `agent2_wave9_fuseshape_perspective_exact_l4.py`, and `agent2_wave9_perspective_gamma_oof_l4.py`. Matched-production L4 jobs: `20261227_221340_agent2_wave9_exact_fuseshape_production_prior_rerun` (125.79 s) and `20261227_221639_agent2_wave9_perspective_gamma_production_prior_nested_cv` (60.78 s).

## Wave 10: External 3DWF validation of train-selected γ=.5 (2026-12-27)

Applied the fixed RDF-232-selected γ=.5 blend to 92 evaluation-only 3DWF identities. No fit or parameter tuning used 3DWF. The exact default-prior `fuseShape` perspective-off result reproduced the cached B0 mesh exactly. The γ=.5 candidate was aligned at evaluation time to each of five native marker scans using source 3D landmarks; its symmetric sampled mesh/point-cloud distance was 11.159% IOD versus 11.499% for B0, a paired change of −0.340 percentage points IOD [−0.379, −0.301] over 92 subjects and 10,000 paired bootstrap resamples. The candidate had 16 pre-guard flips and zero retained flips after the existing B0-relative local Jacobian guard; mean displacement retention was 99.74%.

This supports external surface-distance generalization but remains R&D evidence. Browser latency has not yet been checked, and no production code changed. Result: `agent2_wave10_3dwf_perspective_gamma05_result.json`; code: `research/agent2_wave10_3dwf_perspective_gamma_l4.py`; L4 job `20261227_222004_agent2_wave10_3dwf_external_perspective_gamma05` (46.0 s).

## Wave 11: JavaScript latency screen for the γ=.5 blend (2026-12-27)

Measured exact `fuseShape` JavaScript on the Colab L4 host with 24 representative RDF-232 subjects, three warm-up pairs and ten timed repetitions per subject (240 paired samples). One perspective-off fusion had p50 68.32 ms and p95 71.03 ms; one perspective-on fusion had p50 68.66 ms and p95 71.97 ms. Running both and interpolating γ=.5 took p50 136.89 ms and p95 142.43 ms; interpolation alone had p95 0.132 ms. The paired blend exceeds the 95 ms Tier A budget before topology guarding, so it is not a browser-tier candidate in its current form. These are Node/Vite measurements on the L4 host, not browser or mobile-device timings.

No product code changed. Result: `agent2_wave11_fuseshape_js_latency_result.json`; code: `research/agent2_wave11_fuseshape_js_latency_l4.py`; L4 job `20261227_222444_agent2_wave11_fuseshape_gamma05_js_latency_proxy` (52.39 s).

## Wave 12: Single-pass half-strength perspective correction (2026-12-27)

Tested an approximation that avoids two `fuseShape` calls. For each view, `distanceFromIris` estimates camera distance from the RGB landmark set; passing twice that distance to one exact default-prior `fuseShape` call halves the perspective-lift term. Perspective-off again reproduced cached production B0 exactly. No camera metadata or scan target enters this transform.

After the B0-relative topology guard, RDF-232 changes versus cached B0 were −0.799 mm whole RMSE [−0.852, −0.747], −0.538 mm nose RMSE [−0.677, −0.399], −0.998 mm exact 5,023-scan distance [−1.060, −0.939], and −1.059 pp `refRatio` APE [−1.207, −0.905]. Locked RDF-11 changes were −0.842 mm whole [−0.944, −0.737], −0.718 mm nose [−1.272, −0.143], −1.056 mm exact scan [−1.185, −0.924], and −1.240 pp `refRatio` APE [−1.810, −0.706]. Locked `baryRef` changed −0.509 pp [−1.298, +0.250], inconclusive. Pre-guard flips were 143 train and 13 locked; final retained flips were zero, with mean displacement retention 99.32% and 98.87%.

This is a single-pass research candidate, not yet promoted. External 3DWF validation and measured one-pass JavaScript p95 are the next checks. Result: `agent2_wave12_singlepass_half_perspective_result.json`; code: `research/agent2_wave12_singlepass_perspective_half_l4.py`; L4 job `20261227_222917_agent2_wave12_singlepass_half_perspective_rdf232_rdf11` (125.45 s).


## Wave 13: External 3DWF and single-pass runtime validation (2026-12-27)

Evaluated the fixed single-pass half-strength transform on 92 evaluation-only 3DWF identities. No parameters were fit or tuned on 3DWF. Exact default-prior `fuseShape` with perspective off reproduced cached B0 exactly. Relative to B0, mean symmetric sampled mesh/point-cloud distance decreased from 11.499% IOD to 11.146% IOD: −0.353 percentage points [−0.392, −0.314], paired subject bootstrap with 10,000 resamples. The B0-relative topology guard saw 18 candidate flips and retained zero; mean displacement retention was 99.74%.

One-pass JavaScript, including iris-distance estimation, measured across 92 subjects on the Colab L4 host at p50 69.09 ms, p95 81.44 ms, and max 109.75 ms. This clears the 95 ms p95 research budget in this Node/Vite host measurement. It is not browser or mobile-device timing, and the maximum exceeds 95 ms. Result: `agent2_wave13_3dwf_singlepass_half_result.json`; code: `research/agent2_wave13_3dwf_singlepass_half_l4.py`; successful L4 job `20261227_223854_agent2_wave13_3dwf_singlepass_half_strength_external_r3` (42.63 s). This remains research-only; no product code changed.

## Wave 14: View-count and controlled input-quality robustness (2026-12-27)

Ran the fixed single-pass half-strength iris-distance perspective transform through exact default-prior `fuseShape` on all 10, 10, 5, and 1 possible subsets of 2, 3, 4, and 5 views respectively. The three cohorts were RDF-232 (232 subjects), locked RDF-11 (11 subjects), and evaluation-only 3DWF (92 subjects). The correction strength was unchanged and no fit or tuning used RDF-11 or 3DWF. All outputs used the existing cached-production-B0 local-Jacobian guard; every final off/candidate mesh had zero retained flips.

Quality robustness used independent isotropic x/y landmark jitter at 0.5, 1, and 2 px standard deviation on all five views. This is a controlled landmark-input stress proxy, not rendered blur, real video, or a calibrated detector-error model. Candidate and baseline used the same jittered inputs. Paired intervals below resample subjects 10,000 times; for view-count groups, all subset outputs are averaged within subject before bootstrap.

### RDF-232 five-fold research cohort and locked RDF-11

All entries are candidate-minus-perspective-off deltas with paired subject-bootstrap 95% CIs. Whole/nose/exact-scan units are mm; `refRatio` and `baryRef` entries are percentage points. Exact 5,023-scan distance was scored for the full five-view case and the three quality-stress cases.

| Cohort / condition | Whole RMSE | Nose RMSE | Exact scan | `refRatio` APE | `baryRef` APE |
|---|---:|---:|---:|---:|---:|
| RDF-232 / 2 views | -0.461 [-0.512, -0.409] | -0.163 [-0.231, -0.094] | — | -0.901 [-1.030, -0.769] | -0.143 [-0.280, -0.005] |
| RDF-232 / 3 views | -0.769 [-0.818, -0.723] | -0.557 [-0.644, -0.471] | — | -1.024 [-1.158, -0.884] | -0.378 [-0.524, -0.233] |
| RDF-232 / 4 views | -0.811 [-0.859, -0.761] | -0.588 [-0.695, -0.481] | — | -1.034 [-1.175, -0.889] | -0.437 [-0.593, -0.283] |
| RDF-232 / 5 views | -0.799 [-0.849, -0.747] | -0.538 [-0.675, -0.399] | -0.998 [-1.060, -0.937] | -1.059 [-1.210, -0.908] | -0.461 [-0.631, -0.285] |
| RDF-232 / 0.5px jitter | -0.803 [-0.855, -0.752] | -0.540 [-0.678, -0.401] | -1.002 [-1.064, -0.940] | -1.065 [-1.215, -0.907] | -0.471 [-0.647, -0.294] |
| RDF-232 / 1px jitter | -0.795 [-0.849, -0.744] | -0.521 [-0.658, -0.382] | -1.000 [-1.064, -0.939] | -1.068 [-1.217, -0.913] | -0.472 [-0.651, -0.289] |
| RDF-232 / 2px jitter | -0.792 [-0.848, -0.736] | -0.521 [-0.668, -0.371] | -1.003 [-1.067, -0.942] | -1.087 [-1.246, -0.928] | -0.472 [-0.650, -0.293] |
| RDF-11 / 2 views | -0.372 [-0.639, -0.050] | -0.283 [-0.607, +0.060] | — | -1.027 [-1.413, -0.641] | +0.109 [-0.480, +0.624] |
| RDF-11 / 3 views | -0.598 [-0.847, -0.298] | -0.631 [-1.063, -0.204] | — | -1.194 [-1.766, -0.667] | -0.319 [-0.912, +0.243] |
| RDF-11 / 4 views | -0.881 [-0.969, -0.784] | -0.800 [-1.214, -0.391] | — | -1.236 [-1.823, -0.707] | -0.486 [-1.255, +0.229] |
| RDF-11 / 5 views | -0.842 [-0.944, -0.736] | -0.718 [-1.285, -0.143] | -1.056 [-1.184, -0.925] | -1.240 [-1.804, -0.724] | -0.509 [-1.287, +0.259] |
| RDF-11 / 0.5px jitter | -0.828 [-0.944, -0.707] | -0.671 [-1.240, -0.104] | -1.050 [-1.183, -0.913] | -1.243 [-1.788, -0.736] | -0.507 [-1.272, +0.223] |
| RDF-11 / 1px jitter | -0.835 [-0.939, -0.725] | -0.728 [-1.248, -0.180] | -1.053 [-1.187, -0.919] | -1.296 [-1.921, -0.724] | -0.394 [-1.273, +0.442] |
| RDF-11 / 2px jitter | -0.794 [-0.908, -0.680] | -0.608 [-1.258, +0.032] | -1.055 [-1.187, -0.909] | -1.327 [-2.076, -0.627] | -0.438 [-1.436, +0.464] |

RDF-232 shows significant whole, nose, and `refRatio` gains for every subset size; `baryRef` at two views is close to zero but its interval remains below zero. RDF-11 shows whole and `refRatio` gains at every count; nose and `baryRef` are inconclusive at two views, and `baryRef` remains inconclusive at 3–5 views. At 0.5–2px synthetic jitter, all three RDF-232 whole/nose/scan/reference-ratio intervals exclude zero; RDF-11 whole/scan/reference-ratio also exclude zero, while its `baryRef` intervals cross zero.

### External 3DWF surface check

For each fixed subset of view indices, symmetric sampled mesh-to-native-point-cloud surface distance improved on all 92 evaluation-only identities. The ranges below summarize the distinct subset estimates; each fixed subset has its own 10,000-resample paired subject-bootstrap CI, and every upper CI bound is below zero. These ranges are descriptive across subsets, not a pooled subject-level CI.

| Views | Fixed subsets | Delta range, percentage points IOD |
|---:|---:|---:|
| 2 | 10 | -0.235 to -0.096 (all 10 upper CI bounds < 0; max upper -0.056) |
| 3 | 10 | -0.328 to -0.211 (all 10 upper CI bounds < 0; max upper -0.176) |
| 4 | 5 | -0.366 to -0.272 (all 5 upper CI bounds < 0; max upper -0.233) |
| 5 | 1 | -0.353 to -0.353 (all 1 upper CI bounds < 0; max upper -0.314) |

With all five views, external surface error changed −0.353 pp IOD [−0.392, −0.314]. Under 0.5, 1, and 2px jitter it changed −0.358 [−0.399, −0.318], −0.368 [−0.411, −0.326], and −0.414 [−0.461, −0.366] pp IOD respectively. Across all configurations and cohorts there were 11,917 off-baseline and 12,721 candidate pre-guard flips; the guard retained zero. Mean displacement retention ranged from 97.95% to 98.76% on RDF and was 98.53% for 3DWF candidate meshes.

The JavaScript timing logged here covers both the perspective-off baseline fusion and candidate fusion for each comparison row: p50 83.42 ms and p95 137.75 ms. It is not a single-candidate production latency. Wave 13 measured the one-pass candidate alone at 69.09 ms p50 and 81.44 ms p95 on the same Node/Vite L4 host; browser/mobile timing remains unmeasured.

Result: `agent2_wave14_viewcount_quality_result.json`; code: `research/agent2_wave14_viewcount_quality_l4.py`; successful L4 job `20261227_230422_agent2_wave14_viewcount_quality_robustness_r1` (1,157.89 s). The initial attempt completed the expensive scoring but failed in final aggregation because condition tags were unique per subject; the retry corrected shared tags and included the scorer-required B0 baseline. No product code changed.

## Wave 15: Nested selection of robust iris-distance shrinkage (2026-12-27)

Tested per-view iris-distance shrinkage before the one-pass half-strength perspective correction. For each subject, each estimate `d_i` was blended toward the median of five estimates: `(1−alpha)*d_i + alpha*median(d)`, with alpha in `{0, .25, .5, .75, 1}`. The result was doubled before exact default-prior `fuseShape`. RDF-232 used five subject-group folds; each fold chose alpha using only its training subjects and required paired-bootstrap upper bounds below zero for whole, nose and exact 5,023-scan error.

All five folds selected **alpha=0**, so shrinkage toward a shared distance did not improve on the independent per-view estimates. Fold-specific OOF deltas below are whole/nose/exact scan in mm and reference/barycentric APE in percentage points:

| Alpha | Whole RMSE | Nose RMSE | Exact scan | `refRatio` APE | `baryRef` APE |
|---:|---:|---:|---:|---:|---:|
| 0 | -0.799 [-0.851, -0.746] | -0.538 [-0.674, -0.401] | -0.998 [-1.061, -0.937] | -1.059 [-1.209, -0.904] | -0.461 [-0.634, -0.280] |
| 0.25 | -0.792 [-0.842, -0.741] | -0.539 [-0.676, -0.400] | -0.991 [-1.052, -0.930] | -1.022 [-1.167, -0.870] | -0.446 [-0.617, -0.277] |
| 0.5 | -0.786 [-0.838, -0.737] | -0.538 [-0.675, -0.401] | -0.987 [-1.048, -0.927] | -0.991 [-1.134, -0.846] | -0.432 [-0.595, -0.266] |
| 0.75 | -0.782 [-0.832, -0.731] | -0.536 [-0.674, -0.393] | -0.985 [-1.045, -0.926] | -0.964 [-1.104, -0.824] | -0.419 [-0.578, -0.257] |
| 1 | -0.778 [-0.828, -0.727] | -0.532 [-0.674, -0.387] | -0.984 [-1.045, -0.925] | -0.942 [-1.076, -0.806] | -0.408 [-0.565, -0.245] |

The final modal fold choice (alpha=0) was evaluated once on locked RDF-11 and once on evaluation-only 3DWF. RDF-11 changes were −0.842 mm whole RMSE [−0.947, −0.736], −0.718 mm nose [−1.278, −0.140], −1.056 mm exact scan [−1.187, −0.924], and −1.240 pp `refRatio` APE [−1.798, −0.711]. `baryRef` changed −0.509 pp [−1.288, +0.242] and remains inconclusive. Mean predicted `tgtRatio` changed 1.17253 to 1.15934 (RDF-11) and 1.14669 to 1.13198 (RDF-232); these are separate from reference and barycentric APE.

On external 3DWF, alpha=0 improved mean symmetric surface distance by −0.353 pp IOD [−0.392, −0.314] over 92 identities. Increasing shrinkage monotonically reduced that external gain through alpha=1 (−0.339 pp [−0.378, −0.300]); 3DWF was not used to select alpha. Every alpha had zero retained flips after B0 guarding. At alpha=0, pre-guard flips were 143 RDF-232, 13 RDF-11 and 18 3DWF; mean displacement retention was 99.32%, 98.87% and 99.74%.

Selected-alpha JavaScript timing, including iris-distance estimation and one `fuseShape` call, was p50 68.53 ms and p95 69.98 ms on the Colab L4 Node/Vite host (232 RDF-232 subjects). This is not browser/mobile timing. The result supports keeping the Wave 12 per-view distances as-is; it does not justify added shrinkage logic or a product change.

Result: `agent2_wave15_distance_shrinkage_result.json`; code: `research/agent2_wave15_distance_shrinkage_l4.py`; successful L4 job `20261227_233017_agent2_wave15_nested_distance_shrinkage` (210.94 s).

## Wave 16: Nested MAD winsorization of iris-distance outliers (2026-12-27)

Tested whether clipping only outlying per-view iris-distance estimates helps more than Wave 15 median shrinkage. For each five-view subject, computed the median distance and median absolute deviation (MAD), then evaluated `d_i` clipped to `median(d) ± k*MAD(d)` at `k ∈ {1, 1.5, 2, 3}`, plus an unmodified per-view control. Each value was doubled before the one-pass perspective lift. Five RDF-232 subject-group folds selected `k` using only their training subjects and a strict paired-bootstrap upper-CI gate below zero for whole, nose, and exact scan error.

All five folds selected **no clipping** (`k=none`). The unmodified candidate remains the best training whole-face error; winsorization slightly attenuated the improvement. All candidate meshes were topology guarded with zero retained flips.

| MAD cap | Whole RMSE | Nose RMSE | Exact scan | `refRatio` APE | `baryRef` APE |
|---:|---:|---:|---:|---:|---:|
| 1.0 | -0.788 [-0.838, -0.737] | -0.538 [-0.676, -0.400] | -0.988 [-1.049, -0.928] | -1.006 [-1.149, -0.858] | -0.436 [-0.602, -0.263] |
| 1.5 | -0.793 [-0.843, -0.742] | -0.540 [-0.678, -0.401] | -0.993 [-1.054, -0.932] | -1.029 [-1.176, -0.876] | -0.446 [-0.616, -0.274] |
| 2.0 | -0.795 [-0.847, -0.745] | -0.541 [-0.677, -0.406] | -0.995 [-1.057, -0.934] | -1.038 [-1.187, -0.885] | -0.449 [-0.619, -0.275] |
| 3.0 | -0.797 [-0.848, -0.746] | -0.540 [-0.675, -0.401] | -0.997 [-1.058, -0.936] | -1.048 [-1.198, -0.896] | -0.456 [-0.627, -0.281] |
| none | -0.799 [-0.851, -0.746] | -0.538 [-0.675, -0.399] | -0.998 [-1.061, -0.937] | -1.059 [-1.207, -0.907] | -0.461 [-0.636, -0.281] |

The selected no-clipping rule was evaluated once on locked RDF-11: whole RMSE −0.842 mm [−0.944, −0.735], nose −0.718 [−1.279, −0.154], exact scan −1.056 [−1.181, −0.924], `refRatio` APE −1.240 pp [−1.798, −0.725], and `baryRef` APE −0.509 pp [−1.290, +0.245] (inconclusive). Mean predicted `tgtRatio` was 1.15934 versus 1.17253 for B0. External evaluation-only 3DWF also supported the unmodified per-view estimate: no clipping improved surface distance −0.353 pp IOD [−0.392, −0.314]; all clipped settings were similarly close, with no clear additional gain. Final flips were zero on RDF-232, RDF-11, and 3DWF.

No-clipping one-pass JavaScript timing, including iris-distance estimation, measured p50 68.50 ms and p95 70.17 ms across RDF-232 on the Colab L4 Node/Vite host. This is not browser/mobile timing. No added clipping rule or product change is justified.

Result: `agent2_wave16_mad_distance_result.json`; code: `research/agent2_wave16_mad_distance_l4.py`; successful L4 job `20261227_233848_agent2_wave16_nested_mad_distance_winsorization` (211.67 s).

## Wave 17: Bilateral iris-distance blend (2026-12-27)

Tested whether blending the existing two-eye harmonic iris-distance estimate toward the arithmetic mean of the independent per-eye estimates improves the one-pass half-strength perspective correction. Evaluated blend weights β ∈ {0, 0.25, 0.5, 0.75, 1}; each candidate used exact default-prior `fuseShape`. Five RDF-232 subject-group folds selected β using only fold-training subjects and the strict whole/nose/exact-scan paired-bootstrap upper-CI-below-zero gate. The fold-modal β was evaluated on locked RDF-11 and evaluation-only 3DWF. Every candidate was topology guarded against cached B0; all retained meshes had zero flips. Paired subject bootstrap used 10,000 resamples.

All five folds selected **β=0**, so the current two-eye estimate remains preferred. On RDF-232, β=0 reproduced Wave 15: whole RMSE −0.799 mm [−0.850, −0.748], nose −0.538 [−0.673, −0.401], exact scan −0.998 [−1.059, −0.936], `refRatio` APE −1.059 pp [−1.206, −0.903], and `baryRef` APE −0.461 pp [−0.630, −0.284]. Arithmetic-only β=1 modestly attenuated the gains: whole −0.778 mm [−0.828, −0.727], nose −0.532 [−0.674, −0.387], and exact scan −0.984 [−1.045, −0.925].

Locked RDF-11 at the selected β=0 improved whole RMSE by −0.842 mm [−0.947, −0.736], nose by −0.718 [−1.278, −0.140], exact scan by −1.056 [−1.187, −0.924], and `refRatio` APE by −1.240 pp [−1.798, −0.711]. `baryRef` remained inconclusive at −0.509 pp [−1.288, +0.242]. External 3DWF β=0 improved symmetric surface distance −0.353 pp IOD [−0.392, −0.314]; β=1 was −0.353 [−0.392, −0.314], marginally worse. No bilateral blend benefit was demonstrated.

The selected β=0 one-pass JS timing was p50 68.53 ms and p95 70.31 ms on the Colab L4 Node/Vite host, not browser/mobile timing. No production code was changed.

Result: `agent2_wave17_bilateral_iris_result.json`; code: `research/agent2_wave17_bilateral_iris_l4.py`; successful L4 job `20261227_234727_agent2_wave17_bilateral_iris_distance` (205.91 s).

## Wave 18: More-open-eye distance fallback (2026-12-27)

Followed the Wave 17 bilateral-distance screen with a visibility-based fallback. For each view, measured both iris-derived eye distances and selected the estimate from the eye with the larger eyelid aperture (468-landmark eye-opening proxy). Tested blend weights β ∈ {0, 0.25, 0.5, 0.75, 1} from the two-eye harmonic estimate toward that one-eye fallback. Five RDF-232 subject-group folds selected β using only fold-training whole/nose/exact-scan paired-bootstrap upper-CI-below-zero gates; the modal fold choice was evaluated once on locked RDF-11 and evaluation-only 3DWF. Exact default-prior `fuseShape`, cached B0 topology guards, and 10,000 paired subject bootstrap resamples were used. All retained candidates had zero triangle flips.

All five folds selected **β=1**. The RDF-232 outer-fold OOF deltas vs B0 were −0.814 mm whole RMSE [−0.866, −0.762], −0.523 mm nose [−0.661, −0.384], −1.023 mm exact scan [−1.086, −0.960], −1.088 pp `refRatio` APE [−1.240, −0.929], and −0.471 pp `baryRef` APE [−0.644, −0.287]. Relative to Wave 17 β=0, whole and scan gains improved modestly; nose gain was slightly smaller.

Locked RDF-11 β=1 deltas were −0.846 mm whole [−0.951, −0.733], −0.712 mm nose [−1.280, −0.137], −1.060 mm exact scan [−1.197, −0.920], and −1.270 pp `refRatio` APE [−1.833, −0.744]. `baryRef` remained inconclusive at −0.524 pp [−1.319, +0.248]. Evaluation-only 3DWF surface distance improved −0.355 pp IOD [−0.395, −0.315], versus −0.353 pp [−0.392, −0.314] for β=0. This is a small consistent gain in these evaluations, not evidence from live video or an independently acquired clinical capture cohort.

Selected β=1 one-pass JS timing was p50 68.66 ms and p95 70.56 ms on the Colab L4 Node/Vite host; browser/mobile timing remains unmeasured. No product code changed.

Result: `agent2_wave18_bilateral_iris_result.json`; code: `research/agent2_wave18_eye_open_fallback_l4.py`; successful L4 job `20261227_235534_agent2_wave18_eye_open_fallback` (213.41 s).

## Wave 19: Aperture-disagreement-weighted fallback (2026-12-28)

Tested whether the Wave 18 larger-aperture-eye fallback should be weighted per view by normalized left/right eyelid-aperture disagreement, `abs(aL-aR)/(aL+aR)`, with a maximum fallback multiplier β ∈ {0, 0.25, 0.5, 0.75, 1}. Nested selection again used five RDF-232 subject-group folds and training-only whole/nose/exact-scan paired-bootstrap upper-CI-below-zero gates. The selected setting was evaluated on locked RDF-11 and evaluation-only 3DWF. Exact default-prior `fuseShape`, 10,000 paired subject bootstrap resamples, and cached B0 topology guards were used; zero final flips across all cohorts.

All five folds chose **β=1**, but this means maximum disagreement weighting, not a full one-eye estimate on every view. RDF-232 OOF deltas were −0.800 mm whole RMSE [−0.852, −0.749], −0.537 mm nose [−0.672, −0.401], −0.999 mm exact scan [−1.061, −0.937], −1.062 pp `refRatio` APE [−1.209, −0.906], and −0.462 pp `baryRef` APE [−0.632, −0.284]. These are close to Wave 17 and weaker than Wave 18’s fixed full fallback (whole −0.814 mm; scan −1.023 mm). The disagreement gate did not improve the candidate.

Locked RDF-11 β=1 had whole/nose/scan deltas −0.840/−0.724/−1.050 mm; `refRatio` APE −1.239 pp. `baryRef` remained inconclusive at −0.505 pp [−1.280, +0.246]. External 3DWF surface distance improved −0.353 pp IOD [−0.392, −0.314], marginally weaker than Wave 18’s −0.355 pp. Selected β=1 host timing was p50 68.49 ms and p95 70.63 ms on L4 Node/Vite, not browser/mobile timing. Keep Wave 18 as the better evaluated fallback; no product code changed.

Result: `agent2_wave19_aperture_disagreement_result.json`; code: `research/agent2_wave19_aperture_disagreement_l4.py`; successful L4 job `20261228_000139_agent2_wave19_aperture_disagreement` (210.96 s).

## Wave 20: Condition-selected 3/4-view subsets with Wave 18 correction (2026-12-28)

Selected 3- and 4-view subsets by minimizing `cond(0.12 I + Σ(I−rrᵀ))`, with yaw-derived rays from five uncalibrated landmark views. No targets, camera IDs, or calibration enter selection. Applied the fixed Wave 18 β=1 larger-eyelid-aperture iris-distance correction. For each selected subset, perspective-off and corrected `fuseShape` used identical views; both were guarded against cached B0. RDF-232 and locked RDF-11 metrics use 10,000 paired subject-bootstrap resamples; 3DWF stayed evaluation-only. All 670 meshes (off/candidate for 335 identities) had zero final flips.

On RDF-232, correction vs off on the condition-selected subsets improved whole/nose/exact-scan by −1.317/−1.684/−1.229 mm for 3 views and −1.387/−1.771/−1.300 mm for 4 views. `refRatio` APE improved −0.720/−0.635 pp. `baryRef` was inconclusive for 3 views (−0.166 pp [−0.336, +0.004]) and improved for 4 (−0.235 pp [−0.379, −0.092]). Locked RDF-11 whole/nose/scan improved for both counts; its `refRatio` was inconclusive at 3 and improved at 4, while `baryRef` was inconclusive at both. External 3DWF surface distance improved −0.322 pp IOD [−0.370, −0.277] for 3 views and −0.336 [−0.381, −0.293] for 4.

This is a feasibility result for applying the correction after geometric subset selection. It does **not** establish that condition selection beats random or uniform subset selection, nor whether selected 3/4 views match the corrected five-view result. Wave 21 is set to measure those comparisons. Pair runtime p50/p95 was 108.60/111.29 ms on the Colab L4 Node/Vite host for both off and candidate fusion, not single-candidate browser/mobile latency.

Result: `agent2_wave20_condition_selector_result.json`; code: `research/agent2_wave20_condition_selector_fallback_l4.py`; successful L4 job `20261228_000940_agent2_wave20_condition_selector_fallback` (125.06 s).

## Wave 21: Condition selector vs random and full-five reference (2026-12-28)

Compared the Wave 20 minimum-condition selector with a deterministic per-identity random subset of the same size and the full five-view reference, all using the frozen Wave 18 β=1 eye fallback. The selector minimizes `cond(0.12 I + Σ(I−rrᵀ))`; random seeds depend only on cohort, identity, and subset size. The paired 10,000-resample subject bootstrap compared candidate meshes between policies. All 1,675 off/candidate meshes across 335 identities had zero retained flips.

On RDF-232, condition-selected subsets were worse than random for whole-face RMSE and exact scan distance: condition minus random was +0.536 mm [+0.303, +0.778] and +0.906 mm [+0.661, +1.166] at 3 views; +0.243 mm [+0.135, +0.363] and +0.408 mm [+0.275, +0.550] at 4 views. Nose differences were inconclusive. The condition-selected candidate was also worse than the full-five candidate in whole/nose/scan at both subset sizes. Locked RDF-11 showed the same whole/scan direction, with wide intervals for whole/nose and ratio metrics. External 3DWF differed: at 3 views the condition selector beat random by −0.096 pp IOD [−0.174, −0.019], while at 4 views it was +0.022 [−0.014, +0.058] (inconclusive). Condition-selected 3/4-view external distances were statistically indistinguishable from full-five.

The geometric condition-number selector is not supported as an accuracy-preserving replacement for random or full-five selection on RDF-232. Its 3DWF 3-view result points the other way but does not resolve the training/locked evidence. No promotion. Pair timing p50/p95 was 109.84/137.90 ms on the Colab L4 Node/Vite host; this includes off and candidate fusion and is not single-candidate browser/mobile latency.

Result: `agent2_wave21_selector_comparison_result.json`; code: `research/agent2_wave21_selector_comparison_l4.py`; successful L4 job `20261228_001517_agent2_wave21_selector_comparison` (272.46 s).

## Wave 22: Eye-quality-weighted subset selector (2026-12-28)

Tested a fixed quality-aware D-optimal score on the five uncalibrated views. Each view receives an exploratory confidence proxy from eye openness and left/right aperture agreement; the selector maximizes `logdet(0.12 I + Σ qᵢ(I−rᵢrᵢᵀ)) + Σ log(qᵢ)`. Compared 3/4-view subsets against geometry-only condition, deterministic random, and full-five policies. The Wave 18 correction was fixed across all policies. The proxy was not fitted, but it is not a calibrated detector confidence measure. Evaluation used 10,000 paired bootstrap resamples; all 2,345 off/candidate meshes had zero final flips.

On RDF-232, quality selection improved whole RMSE vs geometry-only by −0.359 mm [−0.583, −0.141] at 3 views and −0.158 [−0.281, −0.044] at 4 views. It did not significantly beat random on whole or scan at either view count: at 3 views quality minus random was +0.126 mm whole [−0.061, +0.308] and +0.118 mm scan [−0.085, +0.327]; at 4 views +0.086 mm whole [−0.009, +0.183] and +0.013 mm scan [−0.126, +0.148]. Quality selected 3/4-view predictions remained worse than full-five whole-face RMSE by +0.814/+0.302 mm (both CIs above zero); 3-view nose was +0.854 mm worse, and 4-view nose +0.442 mm worse. Locked RDF-11 intervals were wide and did not establish superiority over random. External 3DWF disfavored quality selection: versus random, surface error was +0.075 pp IOD [+0.004, +0.146] for 3 views and +0.039 [−0.002, +0.079] for 4 views; it was also worse than full-five at both counts.

The eye-quality proxy improves on geometry-only in some RDF-232 metrics but does not beat random or full-five consistently and regresses external 3DWF. No selector is promoted. Pair runtime p50/p95 was 109.40/137.31 ms on the L4 Node/Vite host, including off and candidate fusion, not browser/mobile latency.

Result: `agent2_wave22_quality_condition_selector_result.json`; code: `research/agent2_wave22_quality_condition_selector_l4.py`; successful L4 job `20261228_002321_agent2_wave22_quality_condition_selector` (367.02 s).

## Wave 23: Unweighted D-optimal subset selection (2026-12-28)

Added the unweighted D-optimal subset rule `argmax logdet(0.12 I + Σ(I−rrᵀ))` to the Wave 21/22 policy comparison, keeping Wave 18 correction fixed and retaining deterministic random, quality-weighted, geometry-condition, and full-five references. The D-optimal and geometry-condition selectors chose identical subsets for every RDF-232, RDF-11, and 3DWF identity at both 3 and 4 views; their paired metric differences were exactly zero. In this landmark-ray construction the two scores are therefore not independent selector alternatives.

On RDF-232, D-optimal minus random whole-face RMSE was +0.510 mm [+0.262, +0.769] at 3 views and +0.198 [+0.097, +0.308] at 4 views; exact scan was +0.856 mm [+0.605, +1.120] and +0.448 [+0.316, +0.588]. D-optimal was likewise worse than full five views in whole/nose/scan at both counts. Locked RDF-11 scan deltas vs random were +1.123 mm [+0.035, +2.396] at 3 views and +0.814 [+0.164, +1.596] at 4; several other locked intervals were wide. External 3DWF showed only a borderline 3-view advantage vs random (−0.072 pp IOD [−0.142, +0.002]) and no clear 4-view difference. All 3,015 off/candidate meshes had zero retained flips. No selector promotion.

Pair runtime p50/p95 was 109.47/137.66 ms on the Colab L4 Node/Vite host, including both fusion calls and not representing browser/mobile latency. The next distinct direction is the existing 30-frame synthetic sweep setting, where sequential active selection can be tested with Wave 18 correction.

Result: `agent2_wave23_doptimal_selector_result.json`; code: `research/agent2_wave23_doptimal_selector_l4.py`; successful L4 job `20261228_003219_agent2_wave23_doptimal_selector` (470.57 s).

## Wave 24: Wave 5 temporal sweep with the Wave 18 iris fallback (2026-12-28)

Replayed Wave 5’s cached synthetic 30-frame uniform, determinant, and condition-selected frame times for RDF-232 (n=232) and locked RDF-11 (n=11). The cached sweep landmarks retained only 468 points, so MediaPipe was rerun on just the selected frames to recover 478 points, including the iris contours. The first 468 points matched every cached policy/subject input exactly (maximum absolute difference 0.0 px). Fusion used Wave 5’s explicit population prior and the original 468-point mesh input; raw off-mode meshes matched all cached Wave 5 outputs exactly (max difference 0.0). Iris landmarks were used only to calculate the Wave 18 β=1 distance from the eye with greater eyelid aperture. External evaluation-only 3DWF (n=92) used its fixed five-view data and Wave 17’s default-prior replay, which matched cached B0 exactly (max difference 0.0). No external sweep policy was fabricated for 3DWF.

On RDF-232, the correction versus off-mode fusion on the same selected views improved whole/nose/exact-scan error under all three policies. Uniform deltas were −0.546 mm [−0.992, −0.106], −0.527 [−0.976, −0.089], and −0.382 [−0.715, −0.043]. Determinant-selected deltas were −0.406 [−0.778, −0.034], −0.378 [−0.750, −0.005], and −0.316 [−0.598, −0.041]. Condition-selected deltas were substantially larger: −2.476 mm [−2.895, −2.057], −2.416 [−2.820, −2.008], and −1.858 [−2.175, −1.548]. For the condition policy, `refRatio` APE changed +0.188 pp [−0.021, +0.413] and `baryRef` APE +0.032 [−0.195, +0.267], both inconclusive. The separate ratio metrics remain distinct from target ratio: condition-policy mean `tgtRatio` was 1.11183 off and 1.11372 corrected.

Direct candidate-to-candidate comparison also favored condition over uniform on RDF-232: whole −2.503 mm [−2.928, −2.088], nose −2.438 [−2.865, −2.010], scan −1.989 [−2.327, −1.653], `refRatio` APE −1.008 pp [−1.677, −0.356], and `baryRef` APE −0.617 [−1.223, −0.022]. Determinant versus uniform improved nose −0.597 mm [−0.990, −0.192] and scan −0.323 [−0.639, −0.005], but whole was inconclusive at −0.361 [−0.765, +0.035]; both ratio APEs worsened (+0.725 and +0.521 pp, with CIs above zero). This is a strong training-cohort result for condition-selected synthetic frames, not a live-video result.

Locked RDF-11 candidate-to-candidate condition versus uniform intervals crossed zero for whole (−1.912 mm [−4.716, +0.606]), nose (−1.102 [−4.042, +1.684]), scan (−1.669 [−3.869, +0.234]), `refRatio` APE (−1.768 pp [−4.772, +1.183]), and `baryRef` APE (−1.003 [−3.571, +1.641]). This small locked cohort does not establish the RDF-232 condition-policy gain. On fixed-five-view 3DWF, Wave 18’s eye fallback improved symmetric surface distance by −0.355 pp IOD [−0.395, −0.315]. All 1,642 final meshes across the three cohorts had zero flips after the B0-relative guard.

The selector trajectories remain **synthetic resamplings of fixed source photos** with scripted scale variation, blur, and eye-line occlusion; they are not captured phone video. MediaPipe ran on CPU inside the Colab runtime; L4 CUDA was used for topology/scan scoring. Paired off/candidate Node/Vite host timing was p50 137.94 ms and p95 140.08 ms, not single-candidate browser/mobile latency. No production code changed and the condition policy is not promoted pending stronger locked and real-video evidence.

The first two attempts exposed fusion-prior/input-shape parity issues; the third passed all synthetic Wave 5 parity checks and exposed a separate external-prior mismatch. Finalization reran only the 92 external five-view rows with the Wave 17 default prior and aggregated the cached sweep outputs without repeating detection. Successful finalization job: `20261228_011039_agent2_wave24_sweep_finalize` (82.33 s); selected-frame re-detection job: `20261228_010214_agent2_wave24_temporal_sweep_eye_fallback_r3` (278.60 s). Result: `agent2_wave24_temporal_sweep_eye_fallback_result.json`; scripts: `research/agent2_wave24_temporal_sweep_eye_fallback_l4.py` and `research/agent2_wave24_sweep_finalize_l4.py`.

## Wave 25: Nested temporal policy selection (2026-12-28)

Reused the exact Wave 24 fused predictions for the three frozen synthetic temporal policies (`uniform`, `det`, `cond`). On RDF-232, ran five-fold subject GroupKFold. In each training partition, a policy was eligible only when the paired 10,000-resample 95% upper confidence bound for candidate-minus-matched-off error was below zero for whole-face RMSE, nose RMSE, and exact scan distance. Among eligible policies, selection minimized training candidate whole-face RMSE; uniform was the declared fallback if none passed. Each held-out subject received only its fold's selected policy. The modal policy was then frozen and evaluated once on locked RDF-11. External 3DWF remained fixed-five and evaluation-only; its Wave 24 score is carried forward without selection or retuning.

All five RDF-232 folds selected `cond` (eligible sets: uniform+cond, det+cond, uniform+cond, uniform+cond, and cond). The 232-subject OOF candidate-minus-matched-off results were −2.476 mm whole RMSE [−2.895, −2.064], −2.415 mm nose [−2.829, −2.000], and −1.858 mm exact scan [−2.172, −1.542]. `refRatio` APE changed +0.188 pp [−0.022, +0.414] and `baryRef` APE +0.032 pp [−0.199, +0.268], so neither ratio metric showed a clear gain. The three geometric metrics reproduce Wave 24's condition-policy comparison because all held-out folds selected condition; nested selection did not add an independent confirmation of policy superiority.

Locked RDF-11 used frozen `cond` on 11 subjects. Candidate-minus-matched-off deltas were +0.797 mm whole [−0.996, +2.664], +0.531 mm nose [−1.249, +2.353], and +0.583 mm exact scan [−0.775, +1.997]. Ratio APE deltas were +0.214 pp refRatio [−0.729, +1.372] and +0.694 pp baryRef [approximately 0, +1.653]. These intervals do not establish a locked-cohort improvement and point toward higher mean candidate error. The strong RDF-232 condition-policy gains therefore did not replicate on this small locked cohort. External fixed-five 3DWF remained −0.355 pp IOD [−0.395, −0.315] vs B0, copied from Wave 24 and not used to choose a policy.

The B0-relative topology guard left zero flips across RDF-232, RDF-11, and 3DWF. Wave 25 ran on NVIDIA L4; Colab job `20261228_011750_agent2_wave25_nested_policy_selection` completed with exit 0 (54.01 s job elapsed; 32.45 s recorded analysis runtime). This is synthetic resampling of fixed photos, not captured phone video. No product code changed and no policy is promoted based on the discordant locked result.

Result: `agent2_wave25_nested_policy_selection_result.json`; code: `research/agent2_wave25_nested_policy_selection_l4.py`.

## Wave 26: Locked policy effect decomposition (2026-12-28)

Re-scored the cached Wave 24 off/candidate meshes for uniform, determinant, and condition policies on RDF-232 and locked RDF-11. This separates the correction effect within one selected view policy from the view-policy effect itself. Exact scan, whole and nose errors use the existing guarded meshes; all paired intervals use 10,000 subject resamples. No detection or fusion rerun was needed.

The Wave 18 correction improved all three geometric errors on RDF-232 under every policy. Whole/nose/scan candidate-minus-off means were −0.546/−0.527/−0.382 mm for uniform, −0.406/−0.378/−0.316 mm for determinant, and −2.476/−2.415/−1.858 mm for condition; each of those nine 95% CIs stayed below zero. On locked RDF-11, the correction instead increased mean whole/nose/scan error under every policy: +2.155/+2.362/+1.636 mm for uniform, +1.056/+0.861/+0.696 mm for determinant, and +0.797/+0.531/+0.583 mm for condition. The locked intervals were wide and crossed zero. Thus the locked mismatch follows the correction across policies; condition selection has the smallest observed regression, but is not confirmed as a safeguard.

On RDF-232 the off-mode condition policy itself was better than off-mode uniform by −0.573 mm whole [−0.864, −0.287], −0.550 mm nose [−0.876, −0.229], and −0.513 mm scan [−0.770, −0.266]. On RDF-11, off-mode condition-minus-uniform was −0.553 mm whole [−1.789, +0.796], +0.730 mm nose [−0.281, +1.638], and −0.617 mm scan [−1.818, +0.676], all inconclusive. Candidate condition-minus-uniform on RDF-11 was also inconclusive for whole/nose/scan. Policy effects therefore do not explain away the correction’s locked sign reversal.

Every guarded mesh across the three loaded cohorts retained zero flips. The diagnostic ran on NVIDIA L4; job `20261228_012242_agent2_wave26_locked_policy_diagnostic` completed with exit 0 (47.22 s elapsed; 33.11 s analysis runtime). Results remain synthetic fixed-photo resampling and are not captured-video evidence. No product change or promotion.

Result: `agent2_wave26_locked_policy_diagnostic_result.json`; code: `research/agent2_wave26_locked_policy_diagnostic_l4.py`.

## Wave 27: Random five-of-thirty selector comparator (2026-12-28)

Added a deterministic subject-seeded random frame policy over the same scripted 30-frame trajectories used by Wave 24, with Wave 18 correction fixed. A random permutation was traversed until five frames had successful MediaPipe detections; no-face frames were logged and skipped because they cannot enter five-view fusion. The first attempt exposed this issue at a random t=0 frame and failed before scoring. The revised run completed for 232 RDF-232 and 11 locked RDF-11 identities. It needed 1,229 frame attempts and rejected 14 no-face frames (1.14%). The cached uniform and condition policies were compared against the new random valid-five policy. Paired subject bootstraps used 10,000 resamples.

On RDF-232, random-minus-uniform candidate error was −1.077 mm whole [−1.482, −0.665], −0.642 mm nose [−1.032, −0.240], and −0.800 mm exact scan [−1.114, −0.479]. Condition-minus-random candidate error was a further −1.426 mm whole [−1.817, −1.036], −1.796 mm nose [−2.203, −1.376], and −1.189 mm scan [−1.490, −0.892]. Thus both random and condition beat uniform on these synthetic train subjects, and condition beat this one subject-seeded random draw on all three geometric metrics. Across the three geometric metrics, correction-minus-off for random was −1.033/−0.931/−0.737 mm whole/nose/scan, with all CIs below zero.

Locked RDF-11 condition-minus-random candidate differences were −1.956 mm whole [−4.112, +0.105], −1.121 mm nose [−2.826, +0.715], and −1.493 mm scan [−3.164, +0.100], all inconclusive. The fixed correction on random frames increased locked whole/nose/scan error by +2.581/+1.963/+1.980 mm, with all three intervals above zero. Random and uniform candidate differences were also inconclusive on RDF-11. The condition-vs-random selector advantage therefore remains unconfirmed on the locked cohort.

The topology guard left zero retained flips. L4 job `20261228_012919_agent2_wave27_random_5of30_selector_attempt2` completed in 137.58 s; finalizer `20261228_013344_agent2_wave27_selector_finalize` completed in 52.07 s. Fusion pair host timing p50/p95 was 137.49/140.06 ms, not browser/mobile latency. All results are synthetic fixed-photo resampling, not captured phone video; no policy promotion.

Result: `agent2_wave27_random_5of30_selector_result.json`; scripts: `research/agent2_wave27_random_5of30_selector_l4.py` and `research/agent2_wave27_selector_finalize_l4.py`. Random input landmarks and selected-frame metadata are retained in `agent2_wave27_random5_inputs.f32`, `agent2_wave27_random5_inputs.json`, and `agent2_wave27_random5_source_manifest.json`.

## Wave 28: Random-seed stability for temporal selection (2026-12-28)

Repeated the detector-valid random five-of-thirty policy with two independent subject-seeded permutations, keeping the original Wave 27 seed. For each cohort subject, random-policy metrics were averaged across the three random seeds before paired subject bootstrap; the Wave 5 uniform and condition selections were unchanged. The Wave 18 eye-distance correction remained fixed. New seeds rejected 8 and 13 no-face frames, respectively. This tests whether the Wave 27 selector comparison was driven by one random draw; it remains a synthetic trajectory experiment.

On RDF-232, condition-minus-three-seed-average-random candidate error was −1.516 mm whole [−1.832, −1.196], −1.738 mm nose [−2.054, −1.412], and −1.225 mm exact scan [−1.472, −0.979]. Condition beat each random seed separately on all three metrics, with every paired interval below zero. The averaged random candidate also beat uniform by −0.986 mm whole [−1.315, −0.659], −0.699 mm nose [−1.009, −0.396], and −0.765 mm scan [−1.020, −0.510]. This supports a stable synthetic RDF-232 condition-selector advantage over random selection across these seeds.

Locked RDF-11 condition-minus-random-average candidate deltas were −1.007 mm whole [−2.625, +0.738], −0.768 mm nose [−2.278, +0.996], and −0.887 mm scan [−2.162, +0.517]; none establishes superiority. Condition-minus-uniform likewise remained inconclusive. Keep the result training-side only and do not promote the selector. All guarded meshes across RDF-232, RDF-11, and fixed-five evaluation-only 3DWF had zero final flips.

L4 job `20261228_013829_agent2_wave28_random_seed_stability` completed with exit 0 in 228.90 s (209.12 s analysis runtime). New-seed fusion pair p50/p95 was 138.52/143.66 ms and 138.24/141.67 ms on the L4 Node/Vite host, not browser/mobile latency. Result: `agent2_wave28_random_seed_stability_result.json`; code: `research/agent2_wave28_random_seed_stability_l4.py`.

## Wave 29: Nested fallback-strength sweep (2026-12-28)

Evaluated iris-distance interpolation strengths β ∈ {0, 0.25, 0.5, 0.75, 1} for uniform, determinant, condition, and each of three subject-seeded random-five temporal inputs. Each policy had its own five-fold RDF-232 GroupKFold selection using training-only paired whole/nose/exact-scan upper-CI-below-zero gates; the modal fold choice was frozen per policy for RDF-11. Perspective-off fusion was the fallback if no beta passed. External 3DWF remained fixed-five and was not included in this temporal beta grid. Replay matched the cached Wave 24/27/28 perspective-off and β=1 meshes exactly for every policy (maximum absolute difference 0.0).

The beta sweep produced **bit-identical candidate meshes at every beta** across all 1,458 input rows: maximum coordinate difference between β=0 and each of β=0.25, 0.5, 0.75, and 1 was 0.0. Thus this synthetic input set contains no measurable response to the interpolation parameter; the nested beta labels cannot be interpreted as a meaningful strength comparison here. The perspective-on candidate still differs from perspective-off. Consequently β=0 was the deterministic tie choice in folds where a beta passed; determinant used the perspective-off fallback in 139/232 OOF subjects. Condition and all random seeds selected β=0 in every OOF subject. This does not demonstrate that shrinking the fallback solves the locked regression.

The selected perspective-on versus off-mode OOF deltas remained −2.476/−2.415/−1.858 mm whole/nose/scan for condition and about −1.03/−0.93/−0.74 mm for random seeds. Locked condition remained +0.797/+0.531/+0.583 mm, and random seed 0 +2.581/+1.963/+1.980 mm; all locked intervals were wide, with random seed 0 intervals above zero. The fallback-strength grid therefore did not remove the locked transfer issue. `refRatio`, `baryRef`, and `tgtRatio` remain separately reported in the result JSON.

The topology guard retained zero flips on RDF-232 and RDF-11 for every beta and off mode. Temporal 3DWF rows were absent from this grid; its fixed-five result is explicitly carried from Wave 24 rather than reported as a Wave 29 guard evaluation. L4 job `20261228_014845_agent2_wave29_nested_fallback_shrinkage` completed with exit 0 in 952.89 s (921.84 s analysis). The final result JSON was normalized to strict JSON and its empty 3DWF topology entries were marked not evaluated. Synthetic fixed-photo resampling only; no product change or promotion.

Result: `agent2_wave29_nested_fallback_shrinkage_result.json`; code: `research/agent2_wave29_nested_fallback_shrinkage_l4.py`.

## Wave 30: Public 3D face dataset metadata refresh (2026-12-28)

Queried 24 Hugging Face search terms and inspected 21 public repository metadata records on Colab L4. No payloads were downloaded; one gated repository (DAD-3DHeads) was skipped without an access attempt. Zero candidates met even the metadata screen for separate face geometry plus image/container evidence. Near-misses were the FaceScape repack archive (rights and contents not substantiated by its HF MIT tag), an out-of-scope vehicle mesh archive, an unlicensed Parquet landmark/mesh repository with no verified paired RGB schema, and 3D mask-attack videos without 3D ground truth. No source was staged or evaluated.

Result: `agent2_wave30_hf_dataset_refresh_result.json`; code: `research/agent2_wave30_hf_dataset_refresh_l4.py`.

## Wave 31: Extended public dataset metadata audit (2026-12-28)

Searched 32 additional and targeted terms, including FaceHD-100, Uniss-MDF, FaMoS/TEMPEH, REALY, HeadSpace, LYHM, registered face meshes, and mobile RGB/3D face data. The public Hugging Face API returned four repositories, all inspected; none qualified. No gated lookup, API failure, or query error occurred, and no payload was downloaded. The matches were unrelated celebrity training archives, vehicle meshes, a FaceScape repack, and face-mask attack videos.

Official-source checks found REALY access requires signing an agreement; FaMoS requires signup and license acceptance; FaceHD-100 is still marked “Coming soon”; and Uniss-MDF’s public repository has a dataset description but no payload or access/license instructions. FaceScape also requires a signed agreement and has non-commercial and publication restrictions. These were not accessed or staged. The required Colab smoke test passed on NVIDIA L4 (CUDA available, 74.1 TFLOPS BF16, all three required caches present); the Wave 31 job exited 0 in 24.01 seconds, with 13.84 seconds measured runtime. No model evaluation or improvement claim follows from this source audit.

Full source-by-source record: `docs/AGENT2_WAVE30_31_DATASET_ACCESS_AUDIT.md`. Wave 31 result: `agent2_wave31_hf_extended_access_audit_result.json`; code: `research/agent2_wave31_hf_extended_access_audit_l4.py`.

## Wave 32: Zenodo public 3D face dataset catalog audit (2026-12-28)

After correcting the current Zenodo API request syntax and anonymous page limit, the final L4 run searched 14 focused terms and inspected 39 unique records. Fifteen broad metadata leads were manually reviewed; none met the project’s identity-disjoint five-view RGB plus registered-scan criteria. No query failures or payload downloads occurred. The nearest open source is a CC BY 4.0 Zenodo sequence with 433 3DMD mesh frames and texture images from one speaker; it is temporal single-subject data, not multi-view input or a cohort for subject-level evaluation. VGGFace2 mesh data is MediaPipe-derived rather than scan truth; RealDigiFace is generated; the other leads were numeric-only, anatomy/simulation data, or unrelated. No source was staged and no model accuracy result was produced.

NoW has 20 public validation ground-truth scans but its download requires sign-in and the license is personal, non-transferable non-commercial research; UEA and Florence also require signed access agreements. They were skipped. MICA provides geometry-only registrations whose underlying subsets must be requested under source-specific terms. Full audit: `docs/AGENT2_WAVE32_ZENODO_DATASET_AUDIT.md`; result: `agent2_wave32_zenodo_public_catalog_audit_result.json`; script: `research/agent2_wave32_zenodo_public_catalog_audit_l4.py`. Successful job: `20261228_023433_agent2_wave32_zenodo_public_catalog_audit_r3` (exit 0; 26.04 s elapsed).

## Wave 33: Public GitHub dataset audit (2026-12-28)

Eight public GitHub repository-search queries returned six unique repositories. Five recursive trees were inspected; four broad candidates received source review. NeuFace provides tracking code and FLAME assets but explicitly omits source videos/images. A Kinect mesh methods repository had no paired RGB evidence or clear dataset reuse terms, and its large tree was mostly a committed Python environment. The remaining hits were unrelated mesh-quality/robot assets; one repository tree returned HTTP 409. No payload was downloaded and no model was evaluated. **No model improvement was demonstrated.** Full details: `docs/AGENT2_WAVE33_GITHUB_DATASET_AUDIT.md`.

## Wave 34: CRBP access metadata audit (2026-12-28)

On the L4, the CRBP project page, DOI redirect, and IEEE DataPort landing page returned HTTP 200. The source-site request failed DNS resolution. Since the script deliberately did not read response bodies, this establishes only landing-page reachability, not dataset download access or license compatibility. The CRBP project page reports six rendered views for 105 Bosphorus subjects and explicitly defers use to the Bosphorus source license. Keep it unqualified pending source access and rights evidence. Zero payload downloads; no model evaluation. **No model improvement was demonstrated.** Details: `docs/AGENT2_WAVE34_CRBP_ACCESS_AUDIT.md`.

## Wave 35: Figshare public face dataset audit (2026-12-28)

Eight metadata queries found 161 unique Figshare records; the top 30 article details were inspected with no API failures and no payload downloads. The closest records were a facial plastic surgery paper with no files, a DAD-3DHeads paper-only item, a single figure, and a fetal face mesh record whose source paper says ultrasound images are not public. No record establishes the required adult paired RGB and registered-scan cohort with compatible access. No model was evaluated; **no model improvement was demonstrated**. Full record: `docs/AGENT2_WAVE35_FIGSHARE_DATASET_AUDIT.md`.

## Wave 36: Direct source and rights verification (2026-12-28)

The L4 audit confirmed that DAD-3DHeads is manually gated, requires institutional email, and carries noncommercial, no-sharing and indemnity terms. It supplies single-image FLAME-style annotations rather than independent scans for its full cohort, so it is not the required five-view surface benchmark. The structured-light Figshare article has no attached files. A stronger CMU lead surfaced: 200 iPhone X moving-camera sequences across 100 subjects with Artec Eva scans for 10; its direct public data location and license remain unverified. No payloads or access requests. No model evaluation or improvement claim. Details: `docs/AGENT2_WAVE36_SOURCE_RIGHTS_AUDIT.md`.

## Wave 37: CMU cohort distribution audit (2026-12-28)

The L4 job searched GitHub for the CMU smartphone-video face geometry cohort and inspected 48 author repositories, including 11 potentially relevant repository trees and READMEs. No direct video/scan distribution path or dataset license was found. The thesis source repo contains writing and figures; the `unconstrained_face` repo is a separate photometric-stereo implementation. The cohort remains a strong technical lead (100 subjects, 200 moving-camera iPhone X sequences, 10 Artec Eva scans) but access and rights remain unverified. No payloads or contacts. No model evaluation or improvement claim. Details: `docs/AGENT2_WAVE37_CMU_DATASET_DISTRIBUTION_AUDIT.md`.

## Wave 38: CMU archival metadata search (2026-12-28)

DataCite, Zenodo and Figshare searches found no direct dataset deposit. One DataCite request returned HTTP 500; two Zenodo exact-title searches returned zero, while a broad query returned 124,325 noisy records and is not evidence of absence. Two Figshare searches returned zero. No data payloads or download URLs were fetched. Keep the CMU cohort as a promising but access-unverified lead. No model evaluation or improvement claim. Details: `docs/AGENT2_WAVE38_CMU_ARCHIVE_SEARCH.md`.


## Waves 36–38: Dataset access and source-rights audits

Wave 36 verified DAD-3DHeads is manually gated under restrictive noncommercial/no-sharing terms and is unsuitable as independent full-cohort scan truth; a structured-light Figshare record had no attached files. It identified a CMU moving-camera lead (100 people, 200 iPhone X sequences, only 10 Artec Eva scan subjects) without verified access/license. Wave 37 inspected 48 repositories on the author account and 11 relevant trees/READMEs; no dataset link or license. Wave 38 searched DataCite, Zenodo and Figshare metadata; no direct deposit, with one DataCite HTTP 500 and noisy broad Zenodo hits caveated. No payload was accessed. Reports: `docs/AGENT2_WAVE36_SOURCE_RIGHTS_AUDIT.md`, `docs/AGENT2_WAVE37_CMU_DATASET_DISTRIBUTION_AUDIT.md`, `docs/AGENT2_WAVE38_CMU_ARCHIVE_SEARCH.md`.

## Wave 39: Subject-disjoint reliability gate

On condition-policy RDF-232 OOF, a nested five-fold 68-feature Ridge gate selected correction for 183/232 subjects and beat both off fallback and always-on correction for whole/nose/exact-scan error with paired 10,000-resample CIs below zero. Frozen RDF-232 gate on locked RDF-11 selected 5/11 and had the same direction, but the cohort is small. OOF `refRatioApe` increased +0.207 [+0.009,+0.423]; `baryRefApe` was inconclusive. Zero retained flips. This is fixed-photo synthetic correction-gating evidence, not production CGF-Net improvement or real-video validation; not promoted. Report: `docs/AGENT2_WAVE39_OOF_RELIABILITY_GATE.md`.


## Wave 40: External reliability-gate transfer

Applied the condition gate frozen from RDF-232 to 92 evaluation-only 3DWF subjects. It rejected all 92 corrections, yielding B0's 11.4991% IOD. Always-on scored 11.1441% IOD; gate minus always-on was +0.3550 pp [+0.3149,+0.3947] over 10,000 paired subject resamples. This is a negative transfer result: reject gate portability while retaining the separate always-on Wave24 result as a cohort-specific observation. Zero retained topology flips. Auxiliary symmetric Chamfer/IOD, no production promotion. See `docs/AGENT2_WAVE40_3DWF_GATE_TRANSFER.md`.


## Wave 41: Gate domain-shift diagnosis

RDF-only scaler/gate gave 3DWF feature mean absolute z 8.87 and max 111.98; all 92 external subjects exceeded 3σ on at least one feature. Raw pixel log-IOD dominated (mean |z| 76–108), while the frozen gate predicted no beneficial corrections externally. This suggests a resolution-sensitive feature mismatch; causal attribution remains unproven. 3DWF labels were not used. Wave 42 tests resolution-normalized scale. See `docs/AGENT2_WAVE41_GATE_DOMAIN_SHIFT.md`.


## Wave 42: Normalized scale feature ablation

Normalizing log face IOD by image diagonal left RDF OOF and locked results essentially unchanged and did not fix transfer: 3DWF remained 0/92 selected, mean |z| 8.51, max |z| 106.18, and gate was +0.3550 pp IOD worse than always-on. Reject the feature-only fix. Wave 43 removes scale and absolute displacement magnitude features. See `docs/AGENT2_WAVE42_NORMALIZED_SCALE_GATE.md`.


## Wave 43: Scale-free gate ablation

Removing pixel-scale and mesh-displacement magnitudes reduced external feature shift and selected 84/92 3DWF subjects. It beat B0 by −0.325 pp IOD but was +0.030 pp worse than always-on [+.009,+.056]. RDF OOF gate-vs-always-on CIs crossed zero; locked RDF-11 selected all. No promotion. Wave 44 tests an RDF-only reject-option coverage/error curve. Details: `docs/AGENT2_WAVE43_SCALE_FREE_GATE.md`.


## Wave 44: Support-based reject option

RDF-only q90/q95/q99 support cutoffs rejected all 92 3DWF subjects; this flags domain shift but falls back to B0, which trails the separately evaluated always-on correction. RDF OOF q90 significantly lost to always-on; q95/q99 differences were inconclusive. Locked RDF-11 acceptance was 9/11 to 11/11. Treat as a support alarm, not an accuracy gain. Wave 45 tests robust median/MAD support. Details: `docs/AGENT2_WAVE44_SUPPORT_REJECT_GATE.md`.


## Wave 45: Robust support thresholds

Median/MAD robust support did not change external rejection: q90/q95/q99 rejected all 92 3DWF subjects; B0 fallback trailed always-on by about +0.355 pp IOD. q90 also lost to always-on in RDF OOF; higher thresholds were inconclusive. No promotion. Wave 46 aligns the training target with the external Chamfer/IOD metric. Details: `docs/AGENT2_WAVE45_MAD_SUPPORT_GATE.md`.


## Wave 46: Chamfer/IOD gate transfer

An RDF-only gate trained on normalized symmetric scan Chamfer/IOD selected 13/92 3DWF subjects. It beat B0 by −0.049 pp IOD but lost to always-on by +0.306 [+0.261,+0.352]. RDF OOF and locked RDF-11 did not establish a gate advantage. RDF and 3DWF alignment/scan protocols differ; no promotion. See `docs/AGENT2_WAVE46_CHAMFER_METRIC_GATE.md`.


## Wave 47: Gate calibration audit

RDF OOF subject-level Chamfer delta prediction had r=0.041 and 54.3% sign agreement. Frozen 3DWF transfer predicted +0.041 pp versus observed −0.355 pp, with r=−0.016 and 14.1% sign agreement. The gate does not rank per-subject benefit and reverses external mean effect. Wave 48 breaks down 3DWF correction effects by marker and subject. See `docs/AGENT2_WAVE47_CHAMFER_GATE_CALIBRATION.md`.


## Wave 48: 3DWF correction effect by marker

The always-on correction improved subject-average Chamfer/IOD for 90/92 identities. Each of five marker-specific means improved with CIs below zero; marker 5 was weakest at −0.148 pp, 57 wins/35 losses. This is nonclinical external auxiliary evidence only. Wave 49 correlates the weaker response with observable input summaries. See `docs/AGENT2_WAVE48_3DWF_MARKER_EFFECT.md`.


## Wave 50: Corrected marker grouping

Wave 50 replaces the invalid Wave 48 position-based marker table. Marker 5 has 57 subjects and a −0.084 pp IOD effect [−0.159,−0.006]; markers 8 and 9 have only 8 and 3 subjects. Subject-average result remains −0.355 pp. See `docs/AGENT2_WAVE50_MARKER_EFFECT_CORRECTED.md`.


## Wave 51: Frozen comparator evaluation

On 92 3DWF subjects correction minus saved CGF-v9 was −1.784 pp IOD [−1.978,−1.586]. Cached comparator B0 differs from Wave24 B0, and current production checkpoint identity remains unverified; this is not a controlled production improvement. Zero retained flips. See `docs/AGENT2_WAVE51_CGF_EXTERNAL_COMPARISON.md`.


## Wave 52: Comparator provenance

The two B0 inputs differ for all 92 subjects, and current configured production weights are v11.2 whereas Wave51 used saved v9 research weights. A controlled v11.2 common-input comparison remains outstanding. See `docs/AGENT2_WAVE52_BASELINE_PROVENANCE.md`.

---

## 5.1 Agent 2 Final Summary (Segment 2)

## Wave 53: Common-input configured v11.2 evaluation

Compared the actual configured v11.2 browser entry point to Wave24 correction on the same 92 3DWF five-view inputs and identical B0. After a shared B0-relative guard, correction minus v11.2 −0.2821 pp IOD [−0.3245,−0.2393], 83/92 wins; production fallback 0; zero retained flips (29 v11.2 and 20 correction pre-guard flips). This is promising external-only auxiliary metric evidence, not RDF OOF, clinical validation, or phone performance. See `docs/AGENT2_WAVE53_V112_COMMON_INPUT.md`.


## Wave 54: Descriptive RDF-11 comparison

On 11 static common-input subjects, correction minus guarded v11.2 nose error was −0.455 mm [−0.884,−0.024]; whole and exact scan intervals crossed zero. Baseline parity exact, zero model fallbacks and retained flips. Existing v11.2 development used RDF-11 validation and selection, so it is not an independent blind holdout. See `docs/AGENT2_WAVE54_RDF11_STATIC_V112.md`.


## Wave 55: v11.2 architecture OOF rerun

Saved five subject-disjoint fold checkpoints and held-out meshes. Independent B0-relative audit found 216 flips despite zero internally reported; guard repaired all. Guarded OOF improved against its cached original-view B0 on whole/nose/scan. Fold reruns are not the deployed binary and do not yet compare correction on the same views. See `docs/AGENT2_WAVE55_V112_OOF_FOLDS.md`.


## Wave 56: RDF common-base parity failed

The raw_l4 five-view replay failed geometric-cache B0 parity for 232/232 subjects (max absolute difference 0.52929 native units). No paired correction-vs-OOF metric was computed. Original cache uses earlier alternative-five and 468-landmark inputs; verify those and recover iris information before another comparison. See `docs/AGENT2_WAVE56_COMMON_VIEW_REPLAY.md`.


## Wave 57: Original baseline replay

Original 468-point baseline inputs and documented fusion settings still failed cache parity on all 232 subjects (max abs 2.55419 native units). Cause remains unproven; no iris correction or accuracy claim. See `docs/AGENT2_WAVE57_ORIGINAL_BASELINE_REPLAY.md`.


## Waves 58–59: Original baseline recovered

Historical and cache B0 matched exactly. The original landmarks had 478 points; Wave57 mistakenly truncated them to 468. Replay with all 478, historical prior and weights matched cache exactly on 232 subjects. No correction comparison yet. See `docs/AGENT2_WAVE58_59_BASELINE_RECOVERY.md`.


## Wave 60: Controlled RDF-232 comparison

Exact common historical 478-point inputs and B0: guarded iris correction performed worse than guarded v11.2-architecture OOF by +3.906 mm whole, +1.906 nose and +4.915 exact scan; all 95% paired intervals above zero. Both retained zero flips. Reject correction as a replacement; fold reruns are not deployed full-data binary and inputs are studio stills. See `docs/AGENT2_WAVE60_ORIGINAL_IRIS_VS_OOF.md`.

---
