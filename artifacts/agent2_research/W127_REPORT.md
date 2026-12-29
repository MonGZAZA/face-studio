# W127 report: one-ring diffusion of post-fusion anchor correction

## Execution

Colab Pro NVIDIA L4 job `20261229_025309_agent2_w127_one_ring_anchor_diffusion` completed with exit code 0 in 82.78 seconds (runner-reported runtime 78.75 seconds). The frozen intervention copied the four raw-fusion anchor positions into the W77 local mesh and applied half the mean adjacent-anchor correction to its first-ring neighbors before the existing topology guard. It evaluated 232 RDF-232 subjects, five RGB views per fusion, and 10,000 paired subject-bootstrap resamples. RDF-11 and external cohorts remained unopened.

## Results

Candidate-minus-raw paired changes (95% subject-bootstrap CI):

- Whole-face RMSE: **−1.0836 mm** [−1.3031, −0.8617].
- Nose RMSE: **−0.6552 mm** [−0.8758, −0.4341].
- Exact registered 5,023-triangle scan RMS: **−1.3709 mm** [−1.7032, −1.0504].
- `refRatio` APE: **−0.7783 pp** [−1.3730, −0.1630].
- `baryRef` APE: **−0.1783 pp** [−0.6851, +0.3193].

Against W77 local, scan RMS improved by **0.0178 mm** [−0.0260, −0.0111]. Against W125's direct anchor transfer, the diffused candidate regressed scan RMS by **0.0289 mm** [+0.0223, +0.0359], whole RMSE by **0.1036 mm** [+0.0880, +0.1202], and nose RMSE by **0.0570 mm** [+0.0297, +0.0843]. The ring diffusion therefore reduced the direct edit's effect without resolving `baryRef` uncertainty.

Support was **1,077/1,160 slots (92.84%)**. The topology guard retained **zero flips across 2,320 meshes**. Mean displacement retention was 90.81% for the diffused arm versus 87.47% for the direct W125 arm.

## Decision

The frozen gate failed only on `baryRef` APE: its upper CI was +0.3193 pp, above the required non-regression bound of zero. All other gates passed, including scan gain over raw and shuffled null, noninferiority to local, whole/nose noninferiority, `refRatio`, support, and zero flips. W127 remains research-only. Do not relax the gate or select the diffused arm over W125 based on this result.

## Reproducibility and limits

- Protocol: [`W127_PROTOCOL.md`](W127_PROTOCOL.md).
- Runner: [`../../research/agent2_w127_one_ring_anchor_diffusion.py`](../../research/agent2_w127_one_ring_anchor_diffusion.py).
- Result: [`../agent2_colab_explorer/agent2_w127_one_ring_anchor_diffusion_result.json`](../agent2_colab_explorer/agent2_w127_one_ring_anchor_diffusion_result.json).
- Progress checkpoint: [`../agent2_colab_explorer/agent2_w127_one_ring_anchor_diffusion_progress.json`](../agent2_colab_explorer/agent2_w127_one_ring_anchor_diffusion_progress.json).
- Evidence is limited to RDF-232 synthetic fixed-photo development; it is not real-world or production validation.
