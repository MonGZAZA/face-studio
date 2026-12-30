# W147 report: ratio-component attribution

## Result

W147 completed on Colab Pro NVIDIA L4 in 56.4 seconds. It scored 232 RDF-232 subjects using the unchanged W143 weighted mesh and raw fusion after the frozen B0-relative topology guard. There were zero retained flips across 464 meshes; paired bootstrap intervals use 10,000 subject resamples.

Weighted minus raw:

- Exact scan RMS: **−0.18344 mm** [95% CI −0.32074, −0.05036]
- Whole error: **−0.15433 mm** [−0.23366, −0.07545]
- Nose error: **−0.21876 mm** [−0.28977, −0.14846]
- `refRatio` APE: **−0.29844 pp** [−0.59248, −0.02034]
- `baryRef` APE: **+0.13322 pp** [−0.13076, +0.37211]
- Numerator edge length (129–358): **+0.03646 mm** [−0.06809, +0.13552]
- Denominator edge length (133–362): **+0.32737 mm** [+0.26263, +0.39216]
- Signed log-ratio residual: **−0.00773** [−0.01050, −0.00514]

The denominator edge length is the systematic geometric movement. Its mean relative error to the target moved from −2.864% under raw fusion to −2.006% under distinct weighting. The numerator change was not distinguishable from zero. The signed ratio residual improved, while absolute `baryRef` APE remained inconclusive because its paired CI crosses zero.

Across subjects, scan gain versus `baryRef` APE change had Spearman ρ **+0.0607** [bootstrap 95% CI −0.0828,+0.2001]; its permutation-null 95% interval was [−0.1289,+0.1272]. This does not show that scan gains are coupled to the ratio changes.

## Decision

W147 is diagnostic only and does not alter W143's candidate or promotion status. W148 will stratify subjects by the sign of their raw signed log-ratio residual to check whether the small absolute-APE uncertainty reflects opposite correction directions. The gate stays unchanged, and no subgroup-specific candidate will be selected.

## Evidence

- Protocol: [`W147_PROTOCOL.md`](W147_PROTOCOL.md)
- Result: `artifacts/agent2_colab_explorer/agent2_w147_ratio_component_attribution_result.json`
- Progress: `artifacts/agent2_colab_explorer/agent2_w147_ratio_component_attribution_progress.json`
- Job: `20261229_045757_agent2_w147_ratio_component_attribution` (exit 0; L4)
