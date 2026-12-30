# W128 report: leave-one-anchor-out attribution

## Execution

Colab Pro NVIDIA L4 job `20261229_025754_agent2_w128_anchor_leave_one_out_attribution` completed with exit code 0 in 74.78 seconds (runner-reported runtime 65.17 seconds). It evaluated 232 RDF-232 subjects and seven arms: raw, W77 local, full W125 transfer, and four leave-one-anchor-out transfers. Each leave-one-out arm copied the raw fused positions at exactly three of `[129, 358, 133, 362]`. All paired intervals use 10,000 subject-bootstrap resamples. No scan or ratio target entered the edits, no arm was selected, and RDF-11/external cohorts remained unopened.

## Leave-one-out effects versus raw

Candidate-minus-raw paired changes (95% CI):

| Omitted anchor | Exact scan RMS (mm) | `refRatio` APE (pp) | `baryRef` APE (pp) |
| --- | ---: | ---: | ---: |
| 129 | −1.3924 [−1.7213, −1.0626] | −0.9135 [−1.7521, −0.0567] | +0.4086 [−0.2776, +1.0964] |
| 358 | −1.3912 [−1.7139, −1.0637] | −1.1664 [−1.9758, −0.3668] | −0.1438 [−0.7612, +0.4921] |
| 133 | −1.3806 [−1.7038, −1.0555] | −1.8412 [−2.5805, −1.1127] | −0.1374 [−0.7754, +0.4876] |
| 362 | −1.3880 [−1.7161, −1.0549] | −0.9913 [−1.6962, −0.2719] | −0.2059 [−0.7853, +0.3832] |

Every arm improved scan RMS and `refRatio` APE versus raw. None established a `baryRef` APE improvement: all four CIs crossed zero. Omitting denominator anchor 133 produced the largest `refRatio` improvement, but it did not resolve `baryRef` uncertainty and is attribution evidence only.

Against the full W125 transfer, omission of 129, 358, 133, and 362 increased scan RMS by 0.0074, 0.0086, 0.0192, and 0.0118 mm, respectively. The strongest `refRatio` change versus full transfer was for omission of 133 (−0.5876 pp); its `baryRef` difference was +0.0652 pp with a CI crossing zero. No leave-one-out arm meets a promotion rule.

## Geometry and decision

Local-neighbor support was **1,077/1,160 (92.84%)**. The topology guard retained **zero flips across 1,624 meshes**. Mean displacement retention ranged from 87.93% to 90.16% across leave-one-out arms.

W128 is a diagnostic, not a frozen-gate candidate-selection experiment. Its result supports testing a preregistered numerator-only transfer as a new arm because both denominator-anchor omissions improved `refRatio` versus raw, with omission of 133 showing the largest `refRatio` change. The new arm must be evaluated against both ratio definitions and exact scan RMS on RDF-232; no result here clears the `baryRef` gate.

## Reproducibility and limits

- Protocol: [`W128_PROTOCOL.md`](W128_PROTOCOL.md).
- Runner: [`../../research/agent2_w128_anchor_leave_one_out_attribution.py`](../../research/agent2_w128_anchor_leave_one_out_attribution.py).
- Result: [`../agent2_colab_explorer/agent2_w128_anchor_leave_one_out_attribution_result.json`](../agent2_colab_explorer/agent2_w128_anchor_leave_one_out_attribution_result.json).
- Progress: [`../agent2_colab_explorer/agent2_w128_anchor_leave_one_out_attribution_progress.json`](../agent2_colab_explorer/agent2_w128_anchor_leave_one_out_attribution_progress.json).
- Evidence is limited to RDF-232 synthetic fixed-photo development; it is not external or production validation.
