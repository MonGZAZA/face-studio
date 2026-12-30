# W131 report: anchor correction direction versus exact scan residual

## Execution

Colab Pro NVIDIA L4 job `20261229_031017_agent2_w131_anchor_scan_residual_direction_audit` completed with exit code 0 in 47.25 seconds (runner-reported runtime 37.51 seconds). The read-only audit used all 232 RDF-232 subjects and exact nearest points on the registered 5,023-triangle scans. It made no mesh edits or candidate selection. RDF-11 and external cohorts remained unopened.

## Results

For each anchor, the alignment cosine compares raw-minus-local displacement with the local-to-nearest-scan vector. The paired distance change is raw minus local nearest-scan distance in millimeters; positive means raw is farther from the scan.

| Vertex | Mean alignment cosine (95% CI) | Raw-minus-local distance (mm, 95% CI) | Subjects where raw is closer |
| ---: | ---: | ---: | ---: |
| 129 | −0.0065 [−0.0738,+0.0610] | +0.3851 [+0.1510,+0.6163] | 41.8% |
| 358 | −0.0084 [−0.0830,+0.0672] | +0.3866 [+0.0922,+0.6689] | 44.0% |
| 133 | −0.0301 [−0.0972,+0.0375] | −0.0291 [−0.2723,+0.2160] | 49.1% |
| 362 | −0.0367 [−0.1063,+0.0334] | +0.0962 [−0.1355,+0.3312] | 44.4% |

Pooled subject-mean alignment cosine was **−0.0204** [−0.0564,+0.0150]. Pooled raw-minus-local distance change was **+0.2097 mm** [+0.0795,+0.3397]. Raw was closer for 44.8% of anchor-subject pairs. The numerator anchors 129 and 358 were each significantly farther from the exact scan under raw than local; the denominator-anchor intervals crossed zero.

## Interpretation

The raw-minus-local anchor displacement is not aligned with the exact scan residual on average and does not reduce anchor-level scan distance. This does not contradict W125's whole-mesh scan-RMS gain by itself: the shared topology guard may spread changes beyond the four anchors. W132 will measure the guarded change footprint and exact surface-error contribution by anchor, one-ring, and remaining vertices. No candidate is selected or promoted from W131.

## Reproducibility and limits

- Protocol: [`W131_PROTOCOL.md`](W131_PROTOCOL.md).
- Runner: [`../../research/agent2_w131_anchor_scan_residual_direction_audit.py`](../../research/agent2_w131_anchor_scan_residual_direction_audit.py).
- Result: [`../agent2_colab_explorer/agent2_w131_anchor_scan_residual_direction_audit_result.json`](../agent2_colab_explorer/agent2_w131_anchor_scan_residual_direction_audit_result.json).
- Progress: [`../agent2_colab_explorer/agent2_w131_anchor_scan_residual_direction_audit_progress.json`](../agent2_colab_explorer/agent2_w131_anchor_scan_residual_direction_audit_progress.json).
- This is RDF-232 diagnostic evidence only, not external or production validation.
