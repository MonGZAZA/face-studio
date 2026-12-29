# W145 report: distinct-view weights against ten permutation nulls

## Outcome

W145 completed on the NVIDIA L4 in 328.4 seconds. It scored 232 RDF-232 subjects, five views per subject, and 12 arms (raw, distinct-weighted, ten null permutations). The topology guard retained zero triangle flips across 2,784 meshes. Every contrast uses 10,000 paired subject-bootstrap resamples.

Distinct-weighted minus raw:

- Exact 5,023-triangle scan RMS: **−0.18344 mm** [95% CI −0.32011, −0.05107]
- Whole error: **−0.15433 mm** [−0.23482, −0.07395]
- Nose error: **−0.21876 mm** [−0.29161, −0.14786]
- `refRatio` APE: **−0.29844 pp** [−0.59599, −0.01558]
- `baryRef` APE: **+0.13322 pp** [−0.13084, +0.37442]

Against the subject-wise mean of the ten permuted-weight nulls, distinct weighting improved scan RMS by **−0.12783 mm** [−0.25863, −0.00023], whole error by **−0.10067 mm** [−0.18012, −0.02516], and nose error by **−0.18240 mm** [−0.24834, −0.11788]. `refRatio` was **−0.26842 pp** [−0.54186, +0.00314]; `baryRef` was **+0.07899 pp** [−0.14778, +0.30868]. The mean-null scan result is just beyond zero, while only three of the ten individual null scan contrasts had CIs entirely below zero.

The strict gate failed because the `baryRef` non-regression criterion was not established: its candidate-minus-raw CI crosses zero. This is inconclusive, not proof of a significant regression. The candidate is not promoted. The mean-null contrast supports a possible scan gain but is borderline and seed-sensitive.

## Decision and next experiment

Keep the W143 weighting rule research-only. W146 uses a fresh, preregistered set of 20 deterministic null permutations with the same frozen candidate and gates. It tests whether the narrow mean-null scan advantage persists across an independent null seed block; no candidate or threshold tuning is allowed. RDF-11 and external cohorts remain closed.

## Evidence

- Protocol: [`W145_PROTOCOL.md`](W145_PROTOCOL.md)
- Result: `artifacts/agent2_colab_explorer/agent2_w145_multi_null_weight_sensitivity_result.json`
- Progress: `artifacts/agent2_colab_explorer/agent2_w145_multi_null_weight_sensitivity_progress.json`
- Job: `20261229_042919_agent2_w145_multi_null_weight_sensitivity` (exit 0; NVIDIA L4)
- Literature/data scout: [`LITERATURE_SCOUT_W145_2026-12-29.md`](LITERATURE_SCOUT_W145_2026-12-29.md)
