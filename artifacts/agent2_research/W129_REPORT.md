# W129 report: numerator-only post-fusion anchor transfer

## Execution

Colab Pro NVIDIA L4 job `20261229_030230_agent2_w129_numerator_only_anchor_transfer` completed with exit code 0 in 60.92 seconds (runner-reported runtime 55.55 seconds). The frozen candidate copied raw-fusion 3D positions only at numerator vertices `[129,358]` into the W77 local mesh. It evaluated all 232 RDF-232 subjects, the existing exact scan cache, and 10,000 paired subject-bootstrap resamples. RDF-11 and external cohorts remained unopened.

## Results

Candidate-minus-raw paired changes (95% CI):

- Whole-face RMSE: **−1.0249 mm** [−1.2432, −0.8101].
- Nose RMSE: **−0.7122 mm** [−0.9378, −0.4869].
- Exact registered 5,023-triangle scan RMS: **−1.3689 mm** [−1.6913, −1.0348].
- `refRatio` APE: **+1.0735 pp** [+0.3651, +1.7945].
- `baryRef` APE: **+0.7217 pp** [+0.1078, +1.3253].

Compared with local, scan RMS improved by 0.0157 mm [−0.0215, −0.0108], while `refRatio` was inconclusive (+0.3810 pp [−0.2126,+0.9978]) and `baryRef` significantly regressed (+0.8623 pp [+0.3517,+1.4012]). Compared with W125's full transfer, scan RMS regressed by 0.0309 mm [+0.0257,+0.0368], `refRatio` APE by 2.3270 pp [+1.5815,+3.1189], and `baryRef` APE by 0.9243 pp [+0.2501,+1.5905].

Support was **1,077/1,160 slots (92.84%)**. The topology guard retained **zero flips across 1,160 meshes**. Mean displacement retention was 92.65% for numerator-only transfer.

## Decision

The unchanged W125 gate failed on both ratio metrics. Although scan RMS improved versus raw and shuffled null, copying only the numerator anchors caused significant regression in both `refRatio` and `baryRef` APE. Keep the candidate research-only. This result, together with W128, supports a denominator-only control as the next fixed attribution experiment; it does not authorize changing the gate or selecting on the same data.

## Reproducibility and limits

- Protocol: [`W129_PROTOCOL.md`](W129_PROTOCOL.md).
- Runner: [`../../research/agent2_w129_numerator_only_anchor_transfer.py`](../../research/agent2_w129_numerator_only_anchor_transfer.py).
- Result: [`../agent2_colab_explorer/agent2_w129_numerator_only_anchor_transfer_result.json`](../agent2_colab_explorer/agent2_w129_numerator_only_anchor_transfer_result.json).
- Progress: [`../agent2_colab_explorer/agent2_w129_numerator_only_anchor_transfer_progress.json`](../agent2_colab_explorer/agent2_w129_numerator_only_anchor_transfer_progress.json).
- Evidence is limited to RDF-232 synthetic fixed-photo development; no external or production claim.
