# W144 report: distinct-view weighting with ratio-anchor transfer

## Outcome

The frozen gate failed. The run completed on the NVIDIA L4 using all 232 RDF-232 subjects, five views each, 10,000 paired subject-bootstrap resamples, and zero retained triangle flips across 1,160 guarded meshes.

Anchored distinct-weighted minus raw fusion:

- Exact 5,023-triangle scan RMS: **−0.1874 mm** [95% CI −0.3239, −0.0557]
- Whole error: **−0.1784 mm** [−0.2666, −0.0933]
- Nose error: **−0.2181 mm** [−0.2903, −0.1454]
- `refRatio` APE: **+0.0250 pp** [−0.2472, +0.2836]
- `baryRef` APE: **+0.1057 pp** [−0.1240, +0.3231]

Compared with W143's unanchored distinct weighting, anchor transfer improved scan RMS by only **−0.0040 mm** [−0.0067, −0.0018] and worsened `refRatio` APE by **+0.3234 pp** [+0.0929, +0.5482]. Compared with its single anchored permutation null, scan RMS was **−0.1233 mm** [−0.2753, +0.0288], an inconclusive contrast. The null contrast did improve whole and nose error but also had a significant `refRatio` change.

The strict gate failed on `refRatio` non-regression, `baryRef` non-regression, and scan superiority to the anchored permutation null. The anchor transfer is not selected or promoted. Its small scan improvement over W143 does not offset the ratio regression.

## Next action

W145 keeps the W143 weight formula unchanged and compares it with ten deterministic within-subject permutation nulls. This tests whether the W143 scan gain survives a less seed-sensitive null comparison. No anchor transfer is included. RDF-11 and external cohorts remain closed.

## Evidence

- Frozen protocol: [`W144_PROTOCOL.md`](W144_PROTOCOL.md)
- L4 result JSON: `artifacts/agent2_colab_explorer/agent2_w144_distinct_weighted_ratio_anchor_transfer_result.json`
- Progress JSON: `artifacts/agent2_colab_explorer/agent2_w144_distinct_weighted_ratio_anchor_transfer_progress.json`
- Job: `20261229_041917_agent2_w144_distinct_weighted_ratio_anchor_transfer` (exit 0; 109.104 script seconds)
- Pre-wave scout: [`LITERATURE_SCOUT_W144_2026-12-29.md`](LITERATURE_SCOUT_W144_2026-12-29.md)
