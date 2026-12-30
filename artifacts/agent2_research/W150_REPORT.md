# W150 report: frozen OOF routing between raw and distinct-weighted fusion

## Result

W150 completed on Colab Pro NVIDIA L4 in 51.6 seconds on 232 RDF-232 subjects. The fixed W149 classifier routed 129 subjects to W143 distinct-weighted fusion and 103 to raw at probability threshold 0.5. The guard retained zero triangle flips across 696 meshes. Paired CIs use 10,000 subject-bootstrap resamples.

Routed minus raw:

- Exact scan RMS: **−0.08088 mm** [95% CI −0.14508, −0.02006]
- Whole error: **−0.06290 mm** [−0.10480, −0.02394]
- Nose error: **−0.10626 mm** [−0.14796, −0.06818]
- `refRatio` APE: **−0.06692 pp** [−0.22850, +0.09645]
- `baryRef` APE: **+0.04257 pp** [−0.10060, +0.19331]

The route retained a scan gain and whole/nose improvements over raw, but both ratio intervals crossed zero, so the unchanged strict gate failed. Relative to using W143 weighting for everyone, routing increased whole error by **+0.09143 mm** [+0.02244,+0.16201] and nose error by **+0.11250 mm** [+0.05050,+0.17763]. It gave up part of the weighted arm's gains and did not establish ratio non-regression.

## Decision

Do not promote the routed arm. The 0.5 rule is one development OOF result and is not locked validation. W151 will report a fixed threshold sensitivity curve at 0.50, 0.65, and 0.80, with every threshold reported and no winner selected. RDF-11 and external cohorts remain closed.

## Evidence

- Protocol: [`W150_PROTOCOL.md`](W150_PROTOCOL.md)
- Result: `artifacts/agent2_colab_explorer/agent2_w150_oof_routed_fusion_result.json`
- Progress: `artifacts/agent2_colab_explorer/agent2_w150_oof_routed_fusion_progress.json`
- Job: `20261229_051637_agent2_w150_oof_routed_fusion` (exit 0; L4)
