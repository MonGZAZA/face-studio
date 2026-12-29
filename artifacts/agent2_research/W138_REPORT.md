# W138 report: complete strict-gate sensitivity across guard thresholds

## Execution

Colab Pro NVIDIA L4 job `20261229_034338_agent2_w138_complete_guard_gate_sensitivity` completed with exit code 0 in 91.82 seconds (runner-reported runtime 87.83 seconds). It evaluated raw, local, W125 full-anchor, and shuffled arms at minimum-Jacobian thresholds 0.05, 0.10, and 0.20, across 232 RDF-232 subjects. All comparisons use 10,000 paired subject-bootstrap resamples. Support was **1,077/1,160 (92.84%)** and all thresholds retained zero flips.

## Full-anchor versus raw

| Threshold | Exact scan RMS change (mm, 95% CI) | `refRatio` APE change (pp, 95% CI) | `baryRef` APE change (pp, 95% CI) | Gate |
| ---: | ---: | ---: | ---: | --- |
| 0.05 | −1.4042 [−1.7330,−1.0822] | −1.1940 [−1.9189,−0.4792] | +0.0311 [−0.5726,+0.6216] | failed only `baryRef` |
| 0.10 | −1.3998 [−1.7346,−1.0665] | −1.2535 [−1.9236,−0.5881] | −0.2026 [−0.7592,+0.3443] | failed only `baryRef` |
| 0.20 | −1.4419 [−1.7672,−1.1151] | −1.3993 [−2.1056,−0.6772] | −0.2531 [−0.8408,+0.3381] | failed only `baryRef` |

At every threshold, the other eight frozen gates passed, including scan gain over raw/local/shuffled, whole/nose noninferiority, `refRatio`, support, and zero flips. The `baryRef` interval crossed zero at all three settings. The full-anchor scan advantage over local ranged from −0.0431 to −0.0608 mm; the larger difference at 0.20 does not clear the gate.

## Decision

Changing the guard threshold across these three fixed values did not resolve the remaining `baryRef` uncertainty. Do not select 0.20 or promote the full-anchor candidate. Keep the original 0.10 setting for comparability. RDF-11 and all external cohorts remain unopened.

## Reproducibility and limits

- Protocol: [`W138_PROTOCOL.md`](W138_PROTOCOL.md).
- Runner: [`../../research/agent2_w138_complete_guard_gate_sensitivity.py`](../../research/agent2_w138_complete_guard_gate_sensitivity.py).
- Result: [`../agent2_colab_explorer/agent2_w138_complete_guard_gate_sensitivity_result.json`](../agent2_colab_explorer/agent2_w138_complete_guard_gate_sensitivity_result.json).
- Progress: [`../agent2_colab_explorer/agent2_w138_complete_guard_gate_sensitivity_progress.json`](../agent2_colab_explorer/agent2_w138_complete_guard_gate_sensitivity_progress.json).
- Evidence is RDF-232 synthetic fixed-photo development only; no production or external claim.
