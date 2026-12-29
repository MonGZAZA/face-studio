# W137 report: topology-guard minimum-Jacobian sensitivity audit

## Execution

The first W137 attempt failed before scoring because the guard batch was not flattened. A second attempt scored all thresholds but failed final contrast assembly because a paired-bootstrap call omitted its second array. Both were runner defects, not model results. The corrected Colab Pro NVIDIA L4 job `20261229_033918_agent2_w137_guard_threshold_sensitivity_final` completed with exit code 0 in 71.30 seconds (runner-reported runtime 60.31 seconds). It evaluated 232 RDF-232 subjects at fixed thresholds 0.05, 0.10, and 0.20, with 12 guard steps and zero retained flips at every threshold.

## Full-anchor minus local

| Minimum Jacobian | Scan RMS difference (mm, 95% CI) | `refRatio` APE difference (pp, 95% CI) | `baryRef` APE difference (pp, 95% CI) | Full-anchor retention |
| ---: | ---: | ---: | ---: | ---: |
| 0.05 | −0.0431 [−0.0527,−0.0344] | −1.869 [−2.592,−1.144] | +0.0865 [−0.5419,+0.7114] | 88.74% |
| 0.10 | −0.0466 [−0.0562,−0.0377] | −1.946 [−2.662,−1.227] | −0.0620 [−0.6742,+0.5765] | 87.47% |
| 0.20 | −0.0608 [−0.0749,−0.0483] | −1.978 [−2.730,−1.198] | −0.1035 [−0.7727,+0.5714] | 84.40% |

Scan and `refRatio` gains over local persisted at all three settings. The `baryRef` CIs crossed zero at all thresholds. Increasing the threshold increased the scan advantage over local while reducing mean full-anchor displacement retention. Every threshold preserved zero flips.

## Decision and limits

This sensitivity audit does not identify an alternative setting to promote; it did not include the full raw/null comparison required by the frozen gate, and `baryRef` remains inconclusive. Do not select 0.20 based on its larger scan difference. W138 will report the complete frozen gate for raw, local, full-anchor, and shuffled arms at all three thresholds. RDF-11/external cohorts remain unopened.

## Reproducibility

- Protocol: [`W137_PROTOCOL.md`](W137_PROTOCOL.md).
- Runner: [`../../research/agent2_w137_guard_threshold_sensitivity.py`](../../research/agent2_w137_guard_threshold_sensitivity.py).
- Result: [`../agent2_colab_explorer/agent2_w137_guard_threshold_sensitivity_result.json`](../agent2_colab_explorer/agent2_w137_guard_threshold_sensitivity_result.json).
- Progress: [`../agent2_colab_explorer/agent2_w137_guard_threshold_sensitivity_progress.json`](../agent2_colab_explorer/agent2_w137_guard_threshold_sensitivity_progress.json).
