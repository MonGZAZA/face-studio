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
