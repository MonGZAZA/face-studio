# W79 — Three-scale landmark test-time augmentation

## Outcome

Colab Pro NVIDIA L4 job `20261228_172108_agent2_w79_multiscale_landmark_tta`, exit 0, 539.66 seconds. The run reused the RDF-232 synthetic fixed-photo archive: 232 subjects and 6,960 perturbed frames. It compared single-scale raw input, W77 local/nonlocal controls, three-scale TTA, and a deterministic subject-deranged TTA-residual null. Every reconstruction used exactly five RGB-derived views; 2,320 meshes passed through the topology guard.

Three-scale detection completed for 1,134/1,160 selected frames (97.76%), above the 95% coverage gate. For each selected RGB frame, the 0.9 and 1.1 scale predictions were inverse-mapped to original coordinates and averaged with the 1.0 prediction.

### TTA minus raw

- Whole-face RMSE: +0.0075 mm (95% paired subject-bootstrap CI [−0.0494, +0.0628]).
- Nose RMSE: −0.0044 mm (CI [−0.0702, +0.0598]).
- Exact 5,023-triangle scan RMS: +0.0138 mm (CI [−0.0795, +0.1058]); no evidence of a scan gain.
- `refRatio` APE: −0.130 pp (CI [−0.354, +0.085]); inconclusive.
- `baryRef` APE: −0.066 pp (CI [−0.269, +0.122]); inconclusive.
- `tgtRatio`: −0.0027 (CI [−0.0052, −0.0002]).

TTA scan RMS was also indistinguishable from the shuffled residual null: +0.0057 mm (CI [−0.1029, +0.1107]). The candidate did not meet the scan-improvement or noninferiority gates (whole/nose upper CIs were slightly above +0.05 mm). It was not promoted. Zero retained triangle flips. This result applies only to synthetic fixed-photo replay.

## Evidence

- Protocol: [`W79_PROTOCOL.md`](W79_PROTOCOL.md)
- Result: [`agent2_w79_multiscale_landmark_tta_result.json`](../agent2_colab_explorer/agent2_w79_multiscale_landmark_tta_result.json)
- Progress: [`agent2_w79_multiscale_landmark_tta_progress.json`](../agent2_colab_explorer/agent2_w79_multiscale_landmark_tta_progress.json)
- Script: [`agent2_w79_multiscale_landmark_tta.py`](../../scripts/agent2_research/agent2_w79_multiscale_landmark_tta.py)
