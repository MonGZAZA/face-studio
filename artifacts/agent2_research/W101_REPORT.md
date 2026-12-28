# W101 report: W3 residual controls transferred to v11.2 OOF

## Design and execution

W101 compared the W100 exact CGF-v11.2 RDF-232 OOF meshes against two fold-safe correction transfers derived from W3: the frozen matched SH9 candidate delta, and W99's train-fold mean residual without photo features. Subject IDs and geometric targets matched exactly. W3 and v11.2 used different frozen five-fold seeds; each source correction was out of fold for its subject, and all paired metrics used the same 232 identities and targets. Corrections were topology-guarded against v11.2. Three attempts occurred: the first stopped on the fold-map preflight, the second on a NumPy/Torch guard-interface error, and the third completed on L4 in 38.17 seconds. No RDF-11 or external cohort was opened.

## Results

| Candidate minus v11.2 | Whole RMSE (mm) | Nose RMSE (mm) | Exact scan RMS (mm) | `refRatio` APE (pp) | `baryRef` APE (pp) | Retained flips |
|---|---:|---:|---:|---:|---:|---:|
| W3 matched SH9 delta | −0.0143 [−0.0393, +0.0105] | **+0.1539 [+0.1013, +0.2085]** | **−0.2592 [−0.2857, −0.2326]** | −0.6481 [−0.8177, −0.4790] | +0.1149 [−0.0562, +0.2878] | 0 |
| W99 train-fold mean-only delta | **−0.0599 [−0.0906, −0.0300]** | **+0.0868 [+0.0377, +0.1369]** | **−0.3887 [−0.4164, −0.3599]** | −1.0382 [−1.2346, −0.8309] | +0.0594 [−0.1614, +0.2765] | 0 |

Values are paired subject-bootstrap mean deltas with 10,000 resamples and 95% CIs. Matched minus mean-only scan RMS was +0.1295 mm (CI [+0.1086, +0.1517]), favoring mean-only. Both candidates significantly worsened nose RMSE, so both fail the no-nose-regression gate despite scan and `refRatio` gains. The `baryRef` intervals cross zero.

## Interpretation and limits

The W3 correction deltas transfer to the v11.2 RDF-232 OOF meshes and lower exact scan RMS, but their nasal tradeoff blocks advancement. The no-photo mean-only transfer does better on scan RMS than matched SH9, consistent with W98-W99 attribution controls. This remains a development-only cross-fitted transfer; no locked/external performance or production benefit is established.

## Evidence

- [`W101_PROTOCOL.md`](W101_PROTOCOL.md)
- [`agent2_w101_transfer_w3_controls_to_v112_result.json`](../agent2_colab_explorer/agent2_w101_transfer_w3_controls_to_v112_result.json)
- [`W100_REPORT.md`](W100_REPORT.md)
- Successful bridge job: `20261228_220958_agent2_w101_transfer_w3_controls_to_v112_retry3` (exit 0, NVIDIA L4)
