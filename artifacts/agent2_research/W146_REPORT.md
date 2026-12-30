# W146 report: fresh-seed null sensitivity

## Outcome

The corrected W146 run completed on the NVIDIA L4 in 503.6 seconds. It evaluated 232 RDF-232 subjects, five views, the unchanged W143 candidate, and 20 fresh nonidentity permutation nulls (seeds 20261461–20261480). There were 22 arms and zero retained triangle flips across 5,104 guarded meshes. The paired bootstrap used 10,000 resamples.

Weighted candidate minus raw:

- Exact 5,023-triangle scan RMS: **−0.18344 mm** [95% CI −0.32011, −0.05107]
- Whole error: **−0.15433 mm** [−0.23482, −0.07395]
- Nose error: **−0.21876 mm** [−0.29161, −0.14786]
- `refRatio` APE: **−0.29844 pp** [−0.59599, −0.01558]
- `baryRef` APE: **+0.13322 pp** [−0.13084, +0.37442]

Against the subject-wise mean of the fresh 20 null arms, scan RMS improved by **−0.12685 mm** [−0.24926, −0.00629], whole error by **−0.10131 mm** [−0.17479, −0.03031], nose error by **−0.17580 mm** [−0.23167, −0.11981], and `refRatio` APE by **−0.27171 pp** [−0.52616, −0.01651]. The `baryRef` contrast was **+0.04413 pp** [−0.16719, +0.25740]. Eight of 20 individual null scan contrasts had CIs entirely below zero.

The fresh null block supports the scan advantage beyond W145's particular ten permutations. The strict gate still fails because `baryRef` non-regression remains inconclusive. Keep the candidate research-only; do not promote it.

## Implementation note

The first W146 job stopped before metric scoring because Node hit `RangeError: Invalid string length` while parsing duplicated per-arm landmark payloads. The corrected runner stores each view once and only stores per-arm weight vectors; it completed the frozen protocol without changing weights, seeds, or gates. The result JSON's mean-null key was normalized from “TenNulls” to “TwentyNulls” in the local evidence copy; metric values are unchanged.

## Evidence

- Protocol: [`W146_PROTOCOL.md`](W146_PROTOCOL.md)
- Result: `artifacts/agent2_colab_explorer/agent2_w146_multi_null_weight_sensitivity_result.json`
- Progress: `artifacts/agent2_colab_explorer/agent2_w146_multi_null_weight_sensitivity_progress.json`
- Scoring job: `20261229_044350_agent2_w146_fresh_seed_null_sensitivity_retry1` (exit 0; L4)
- Implementation-only failed attempt: `20261229_044118_agent2_w146_fresh_seed_null_sensitivity` (exit 1 before scoring; no metrics)
