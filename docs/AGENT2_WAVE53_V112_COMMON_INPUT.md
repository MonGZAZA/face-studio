# Wave 53: Common-input v11.2 comparison on 3DWF

**Result:** The research perspective correction beat the configured v11.2 browser model on the 3DWF auxiliary surface metric for these common inputs. Job `20261228_051556_agent2_wave53_v112_common_input` completed on Colab Pro NVIDIA L4, 22.03 GB.

## Protocol

For 92 evaluation-only identities, used the same five uncalibrated RGB views and landmarks for both paths. Ran the actual production `maybeApplyCgfNetV10` entry point with the configured v11.2 binary and metadata, real RGB images for nasal crops, and perspective-off fused inputs in Node/Vite on Colab. Compared that output against the Wave24 perspective correction derived from the same inputs. The production function reported `cgf-net-v10` for all 92 (its historical engine label); zero baseline fallbacks. The baseline mesh matched the saved Wave24 perspective-off mesh exactly, maximum absolute difference 0.0. No 3DWF labels fit a model or threshold.

Both candidate outputs were subjected to the same B0-relative topology guard before scoring. Production had 29 pre-guard triangle flips and correction had 20; both had **zero retained flips**. The guard thus changes the raw production output where needed; the result is a comparison of guarded outputs, not an assertion that all unguarded production meshes were flip-free.

## Results

| Mesh | Mean symmetric Chamfer (% IOD) | Paired change vs B0 (pp IOD) |
| --- | ---: | ---: |
| B0 | 11.4991 | 0 |
| Configured v11.2, guarded | 11.4262 | −0.0729 [−0.1026, −0.0451] |
| Perspective correction, guarded | 11.1441 | −0.3550 [−0.3947, −0.3152] |

Correction minus guarded v11.2 was **−0.2821 pp IOD [−0.3245, −0.2393]**, with 83/92 subject wins and 9 losses. Intervals are 10,000 paired subject bootstrap resamples. The exact common-base check resolves Wave51's different-input comparison for this external cohort.

## Limits

The 3DWF score is auxiliary symmetric Chamfer normalized by eye-anchor distance, not exact 5,023-vertex scan distance or clinical validation. It does not establish a benefit on RDF subject-held-out folds or real phone video. Node/Vite timing on Colab is not browser/mobile latency. Neither the guard nor the correction was promoted to production. The Wave 51 comparator remains a v9 research artifact and is not superseded as an historical result.

Full metrics: `artifacts/agent2_colab_explorer/agent2_wave53_v112_common_input_result.json`. Per-subject output and audit were collected locally for reproducibility. Script: `research/agent2_wave53_v112_common_input_l4.py`.
