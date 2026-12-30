# W130 report: denominator-only post-fusion anchor transfer

## Execution

Colab Pro NVIDIA L4 job `20261229_030558_agent2_w130_denominator_only_anchor_transfer` completed with exit code 0 in 60.36 seconds (runner-reported runtime 56.18 seconds). The frozen candidate copied raw-fusion 3D positions only at denominator vertices `[133,362]` into the W77 local mesh. It evaluated 232 RDF-232 subjects and 10,000 paired subject-bootstrap resamples. RDF-11 and external cohorts remained unopened.

## Results

Candidate-minus-raw paired changes (95% CI):

- Whole-face RMSE: **−1.1728 mm** [−1.3978, −0.9417].
- Nose RMSE: **−0.6444 mm** [−0.8629, −0.4280].
- Exact registered 5,023-triangle scan RMS: **−1.3840 mm** [−1.7146, −1.0596].
- `refRatio` APE: **−1.1050 pp** [−1.9426, −0.2466].
- `baryRef` APE: **+0.0317 pp** [−0.6557, +0.7342].

Versus local, scan RMS improved by **0.0309 mm** [−0.0366, −0.0255], and `refRatio` APE improved by **1.7974 pp** [−2.5511, −1.0551]. Versus full W125 transfer, scan RMS regressed by **0.0158 mm** [+0.0109, +0.0215], while the ratio differences were inconclusive. Versus shuffled null, scan RMS improved by **0.8144 mm** [−1.3065, −0.3318].

Support was **1,077/1,160 slots (92.84%)**. The topology guard retained **zero flips across 1,160 meshes**. Mean displacement retention was 88.43% for the denominator-only arm.

## Decision

The frozen gate failed only on `baryRef` APE because its upper CI was +0.7342 pp. All other gates passed. Denominator-only transfer has clear scan and `refRatio` gains versus raw, but this does not demonstrate non-regression on `baryRef`; keep it research-only. No gate was changed.

## Reproducibility and limits

- Protocol: [`W130_PROTOCOL.md`](W130_PROTOCOL.md).
- Runner: [`../../research/agent2_w130_denominator_only_anchor_transfer.py`](../../research/agent2_w130_denominator_only_anchor_transfer.py).
- Result: [`../agent2_colab_explorer/agent2_w130_denominator_only_anchor_transfer_result.json`](../agent2_colab_explorer/agent2_w130_denominator_only_anchor_transfer_result.json).
- Progress: [`../agent2_colab_explorer/agent2_w130_denominator_only_anchor_transfer_progress.json`](../agent2_colab_explorer/agent2_w130_denominator_only_anchor_transfer_progress.json).
- Evidence is limited to RDF-232 synthetic fixed-photo development; no external or production claim.
