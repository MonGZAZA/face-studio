# W126 report: `refRatio` versus `baryRef` target disagreement

## Question and execution

W125's post-fusion 3D anchor candidate significantly improved `refRatio` APE, while its `baryRef` APE CI crossed zero. W126 audited whether the two RDF-232 target ratios differ systematically and whether that per-subject disagreement tracks the candidate's paired error changes.

Colab Pro NVIDIA L4 job `20261229_024649_agent2_w126_ratio_target_disagreement_audit` exited 0 in 21.29 seconds. It used all 232 RDF-232 subjects, the geometric cache, and W125's saved subject-level output. No model was fit, no candidate was selected, and no locked/external cohort was opened.

## Results

Target disagreement is defined as `100 * (baryRefTargetRatio / refRatioTarget - 1)`. Positive values mean the target ratio used by `baryRef` is higher.

- Mean signed target disagreement: **+6.995%** (95% CI **+6.389% to +7.602%**).
- Mean absolute target disagreement: **7.186%** (95% CI **6.632% to 7.751%**).
- Median signed disagreement: +6.646%; quartiles +3.755% and +10.294%.
- `baryRef` target exceeded the `refRatio` target in 217/232 subjects; it was lower in 15.
- W125 candidate-minus-raw `refRatio` APE: −1.2535 pp [−1.9296, −0.5689].
- W125 candidate-minus-raw `baryRef` APE: −0.2026 pp [−0.7710, +0.3473].
- Absolute target disagreement had little association with W125 `refRatio` APE gain (Spearman ρ=+0.075, CI [−0.058,+0.208]) or `baryRef` APE gain (ρ=+0.060, CI [−0.074,+0.192]).

All intervals use 10,000 subject bootstrap resamples. The target definitions differ systematically, but the amount of disagreement does not explain which subjects benefit more from W125. This diagnostic therefore does not remove the preregistered `baryRef` uncertainty or justify changing W125's gate.

## Decision and limits

Keep W125 research-only under its frozen strict gate. Treat the different target definitions as a real metric distinction, not as permission to discard `baryRef`. W126 is a metric-definition audit, not a model-accuracy validation. It uses only the previously opened RDF-232 development cohort and makes no external or production claim.

## Reproducibility

- Protocol: [`W126_PROTOCOL.md`](W126_PROTOCOL.md).
- Full result: [`../agent2_colab_explorer/agent2_w126_ratio_target_disagreement_result.json`](../agent2_colab_explorer/agent2_w126_ratio_target_disagreement_result.json).
- Progress checkpoint: [`../agent2_colab_explorer/agent2_w126_ratio_target_disagreement_progress.json`](../agent2_colab_explorer/agent2_w126_ratio_target_disagreement_progress.json).
- Runner: [`../../research/agent2_w126_ratio_target_disagreement_audit.py`](../../research/agent2_w126_ratio_target_disagreement_audit.py).
