# W136 report: denominator anchors with half-strength one-ring correction

## Execution

Colab Pro NVIDIA L4 job `20261229_033116_agent2_w136_denominator_anchor_ring_hybrid` completed with exit code 0 in 71.54 seconds (runner-reported runtime 60.50 seconds). It evaluated 232 RDF-232 subjects with six arms and 10,000 paired subject-bootstrap resamples. The hybrid transferred denominator anchors `[133,362]` and applied half the mean adjacent raw-minus-local correction to 24 one-ring neighbors while leaving numerator anchors local. There were zero flips across 1,392 guarded meshes; support was 92.84%.

## Results

Hybrid-minus-raw paired changes (95% CI):

- Whole-face RMSE: **−1.0798 mm** [−1.3001,−0.8616].
- Nose RMSE: **−0.6526 mm** [−0.8683,−0.4309].
- Exact scan RMS: **−1.3676 mm** [−1.6922,−1.0430].
- `refRatio` APE: **−0.5931 pp** [−1.3839,+0.1944].
- `baryRef` APE: **+0.0298 pp** [−0.6271,+0.6759].

Against local, scan RMS improved by **0.0144 mm** [−0.0218,−0.0083], while `refRatio` improved by 1.2856 pp [−2.0036,−0.5838] and `baryRef` remained inconclusive (+0.1704 pp [−0.4495,+0.8015]). Against W130 denominator-only, the ring hybrid regressed scan RMS by **0.0165 mm** [+0.0103,+0.0223].

## Decision

The frozen W125 gate failed on both ratio checks: each upper CI exceeded zero. The hybrid also performed worse than denominator-only on scan RMS. Keep research-only; do not promote or relax the gate.

## Reproducibility and limits

- Protocol: [`W136_PROTOCOL.md`](W136_PROTOCOL.md).
- Runner: [`../../research/agent2_w136_denominator_anchor_ring_hybrid.py`](../../research/agent2_w136_denominator_anchor_ring_hybrid.py).
- Result: [`../agent2_colab_explorer/agent2_w136_denominator_anchor_ring_hybrid_result.json`](../agent2_colab_explorer/agent2_w136_denominator_anchor_ring_hybrid_result.json).
- Progress: [`../agent2_colab_explorer/agent2_w136_denominator_anchor_ring_hybrid_progress.json`](../agent2_colab_explorer/agent2_w136_denominator_anchor_ring_hybrid_progress.json).
- RDF-232 synthetic fixed-photo development evidence only.
