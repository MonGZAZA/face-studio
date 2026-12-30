# W141 report: input-derived cross-view landmark reliability weights

## Result

The protocol-faithful rerun completed on Colab Pro NVIDIA L4 in 98.752 seconds (232 subjects, five views each, 10,000 paired subject-bootstrap resamples). The initial job is excluded: it renormalized after clipping and produced a weight below the preregistered 0.5 floor. That invalid run is preserved separately as `agent2_w141_weight_clip_implementation_check_result.json`.

In the corrected run, weights were normalized and clipped once; observed range was 0.5–1.8805. The reliability-weighted candidate minus uniform raw fusion was:

- Exact scan RMS: +0.0318 mm [95% CI −0.0649, +0.1292]
- Whole error: +0.0395 mm [−0.0183, +0.1007]
- Nose error: +0.0833 mm [+0.0143, +0.1505]
- `refRatio` APE: +0.3613 pp [+0.0694, +0.6790]
- `baryRef` APE: +0.0958 pp [−0.1714, +0.3792]

Weighted fusion also failed to beat the deterministic permuted-weight null on scan RMS: +0.0748 mm [−0.0294, +0.1820]. All 232 subjects had five finite views; the topology guard retained zero flips across 696 meshes.

## Decision

Reject this fixed reliability-weighting rule for RDF-232 development. The result is research-only and does not change production. W142 will test the narrower measurement question of whether the frozen cross-view residual is associated with per-view exact-surface error; it will not retune or promote weights.

## Evidence

- Protocol: `artifacts/agent2_research/W141_PROTOCOL.md`
- Corrected result: `artifacts/agent2_colab_explorer/agent2_w141_input_derived_crossview_reliability_weights_result.json`
- Invalid first implementation: `artifacts/agent2_colab_explorer/agent2_w141_weight_clip_implementation_check_result.json`
- Runner: `research/agent2_w141_input_derived_crossview_reliability_weights.py`
- Corrected job: `20261229_040011_agent2_w141_input_derived_crossview_reliability_weights_retry_clipfix` (exit 0)
