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
- No Agent 1 files were changed. No deployment was done. Git push is separately requested by the user and is the remaining handoff action after selective commit preparation.
