# Agent 2 Colab L4 live leaderboard

## Completed: 3DWF auxiliary five-view surface evaluation

Bridge job `20261227_144913_agent2_3dwf_surface_models_bridge2` completed on Colab Pro NVIDIA L4 with exit code 0. Cohort: 92 evaluation-only identities, five RGB views and five native point clouds each. Metric is symmetric sampled-mesh/point-cloud distance as a percentage of source eye-point distance; 10,000 paired subject-bootstrap resamples. This is auxiliary, not the exact RDF triangle metric or clinical ratio validation.

| Model | Mean symmetric distance (% IOD) | Paired delta vs B0 [95% CI] | Retained flips |
|---|---:|---:|---:|
| B0 | 11.499 | reference | 0 |
| VGGTFace-LapBA | 11.356 | −0.143 [−0.175, −0.113] | 0 |
| CGF-v6 Full | 12.284 | +0.785 [+0.568, +1.008] | 0 |
| Wood-Prob3DMM-MV | 12.481 | +0.982 [+0.822, +1.139] | 0 |
| CGF-v8 Full | 12.704 | +1.205 [+1.036, +1.375] | 0 |
| CGF-v9 Full | 12.928 | +1.429 [+1.237, +1.617] | 0 |
| UV-GeoMLP-Fusion | 13.833 | +2.334 [+2.164, +2.495] | 0 |

L4 reported 22.03 GiB; peak CUDA allocated memory was 149.65 MiB. No model is declared a general winner. Full protocol and caveats: `AGENT2_FINAL_SUMMARY.md` and `../external_benchmarks/EXPANDED_BENCHMARK_REPORT.md`.

## Run history

| Job ID | Outcome |
|---|---|
| `20261227_144600_smoke_test` | L4/CUDA/BF16/cache smoke test passed, exit 0 |
| `20261227_144913_agent2_3dwf_surface_models_bridge2` | complete, 92 subjects, seven models, exit 0 |
| `20261227_144023_attempt1` | failed before scoring: import path |
| `20261227_144129_attempt2` | failed before scoring: NumPy 2 ndarray compatibility |
| `20261227_144344_attempt3` | failed before scoring: legacy feature helper NumPy 2 compatibility |
| `20261227_144727_agent2_3dwf_surface_models_bridge` | failed before scoring: stale Drive payload hash |

The scorer and entrypoint now contain Agent 2-local compatibility and payload hash wait fixes. Successful output: `agent2_3dwf_surface_result.json`; predictions: `agent2_3dwf_model_predictions.npz`.

## Wave 1: mirror-equivariant multi-scale TTA on 3DWF

L4 jobs `20261227_151117_agent2_w1_flip_tta_3dwf_r2`, `20261227_151935_agent2_w1_tta_fuseshape_3dwf`, and `20261227_152614_agent2_w1_tta_surface_3dwf_r2` completed. Exact production `fuseShape` was used for raw and TTA input meshes, full plus five leave-one-view-out variants (1,104 calls). All rows below are 92 paired subjects, symmetric mesh/point-cloud distance normalized by source eye-point distance. Lower is better; these results are auxiliary and nonclinical.

| Frozen model | Raw | TTA | Paired TTA − raw pp [95% CI] | Retained flips |
|---|---:|---:|---:|---:|
| B0 | 11.499 | 11.429 | −0.070 [−0.103, −0.037] | 0 |
| CGF-v6 Full | 11.965 | 11.789 | −0.176 [−0.303, −0.051] | 0 |
| CGF-v8 Full | 12.256 | 12.128 | −0.128 [−0.261, −0.0002] | 0 |
| CGF-v9 Full | 12.434 | 12.335 | −0.099 [−0.243, +0.042] | 0 |
| VGGTFace-LapBA | 11.358 | 11.302 | −0.056 [−0.087, −0.024] | 0 |

Paired subject bootstrap: 10,000 resamples. TTA B0 had 45 pre-guard flips over 26 subjects; the topology guard retained zero and mean alpha was 0.877. CGF-v6/v8 and LapBA CIs exclude zero, v9 does not. Raw 2D detector baseline-to-TTA RMS shift was 0.947 px; 373 views had all six variants, 87 had some missing variants, and 7 used baseline because no complete mirror pair was available. This pilot does not establish RDF scan RMSE, clinical ratio accuracy, or broad transfer. Exact 3DWF native target format lacks 5,023 topology and clinical anchors.

First-pass TTA was incomplete under an overly strict all-six gate; retry retained successful paired variants and achieved 460/460 baseline detections. First surface-scoring launch stopped before scoring due to a nested-module import path; retry completed. No result from those failed launches was treated as a benchmark.

## Wave 1 locked RDF-11 TTA evaluation

Jobs `20261227_153757_agent2_w1_flip_tta_rdf11_r2`, `20261227_153920_agent2_w1_tta_fuseshape_rdf11`, and `20261227_154458_agent2_w1_tta_surface_rdf11` completed on the NVIDIA L4. This is the 11-identity locked cohort, separate from RDF-232 training. MediaPipe baseline detections succeeded for 55/55 views; all six variants succeeded on 53 views and two views had incomplete augmented coverage. TTA mean baseline-to-consensus landmark RMS shift was 2.447 px. Exact production `fuseShape` generated raw and TTA full/LOO meshes (132 calls). The scorer guarded outputs against triangle flips and compared whole/nose 468-target RMSE, predicted-to-registered-5,023-triangle one-way distance, and two separately defined ratios. Deltas below are TTA minus raw; lower is better; units are mm except ratio APE (percentage points). Each interval is a paired subject bootstrap with 10,000 resamples.

| Model | Whole RMSE delta [95% CI] | Nose RMSE delta [95% CI] | Predicted-to-scan RMS delta [95% CI] | Reference-ratio APE delta [95% CI] | Barycentric-target APE delta [95% CI] |
|---|---:|---:|---:|---:|---:|
| B0 | +0.000 [−0.072, +0.072] | +0.052 [−0.052, +0.165] | −0.004 [−0.081, +0.074] | −0.462 [−1.044, +0.084] | +0.020 [−0.530, +0.625] |
| CGF-v6 | −0.176 [−0.881, +0.507] | +0.020 [−0.410, +0.412] | −0.173 [−1.065, +0.668] | −0.161 [−1.187, +0.841] | +0.039 [−0.920, +0.978] |
| CGF-v8 | −0.083 [−0.702, +0.510] | +0.052 [−0.263, +0.323] | −0.055 [−0.851, +0.621] | −0.263 [−1.151, +0.579] | +0.133 [−0.712, +0.879] |
| CGF-v9 | −0.461 [−1.397, +0.352] | −0.111 [−0.625, +0.339] | −0.599 [−1.865, +0.450] | −0.434 [−1.468, +0.566] | +0.376 [−0.675, +1.305] |
| VGGTFace-LapBA | +0.023 [−0.123, +0.169] | +0.067 [−0.115, +0.251] | −0.007 [−0.167, +0.152] | −0.575 [−1.410, +0.185] | −0.076 [−0.901, +0.699] |


Every interval crosses zero. This small locked cohort therefore does not demonstrate an accuracy gain from TTA. No model retained a triangle flip. `predTo5023TriangleRmseMm` is one-way predicted-vertex-to-scan-triangle RMS, not a symmetric surface metric. Full subject-level values and the topology audit are in `agent2_wave1_flip_tta_rdf11_surface_result.json`; frozen predictions are in the paired NPZ. The worker reports MediaPipe LiteRT/XNNPACK on CPU on the L4 host; the frozen model and dense-scan computations ran on CUDA. The first RDF-11 detector attempt failed during output aggregation due to a 92-row hardcoded buffer; the corrected manifest-sized retry is the only reported result.

## Wave 4: public dataset metadata discovery

L4 jobs `20261227_154939_agent2_w4_hf_dataset_hunter` and corrected retry `20261227_155110_agent2_w4_hf_dataset_hunter_r2` queried 16 targeted terms and audited metadata for 19 unique Hugging Face dataset repositories. No dataset payloads were downloaded. The first pass found repository IDs but encoded the namespace slash in detail URLs and got HTTP 400; the corrected retry used slash-preserving URLs and had zero metadata errors.

The audit found `WestonBond/3D-FaceShell` has public metadata (`gated=false`, `private=false`), image and 3D modalities, 304 repository files, and 150 paired PNG/PLY filename pairs. Its license metadata is absent, and the listing indicates one image and one PLY per indexed identity; it is not a five-view clinical benchmark. Do not stage or use it until its terms and source documentation are verified. `csbhr/FFHQ-UV` reports MIT metadata but its visible files are UV/latent archives, not a scan-backed five-view set. `t-martyniuk/DAD-3DHeadsDataset` is manually gated, consistent with the prior HTTP 401 access check. Other query matches include generated preference/depth datasets or collections without verified synchronized five-view RGB and registered dense clinical targets. Thus no qualifying dataset was established in this pass. Machine-readable metadata and file samples: `agent2_wave4_hf_dataset_audit.json`; discovery code: `research/agent2_wave4_dataset_hunter_l4.py`.
