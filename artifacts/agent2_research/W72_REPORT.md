# W72 — Wider yaw tolerance

## Execution

- Colab L4 job `20261228_155704_agent2_w72_wider_yaw_tolerance`, exit 0; 22.03 GiB VRAM; runner runtime 370.1 s, bridge elapsed 385.7 s.
- Same 232 RDF subjects and synthetic 30-step fixed-photo sweep (6,960 attempted frames). Every method reconstructed exactly five uniform RGB-derived views.
- Isolated change from W71: yaw tolerance 7.5° to 15° at fixed radius four, max two neighbors and distinct-source rule. Compared raw, W70, W71, W72, and count-matched nonlocal.

## Paired results

Candidate minus comparator; negative is lower error. 10,000 paired subject-bootstrap resamples.

| Endpoint | W72 − raw mean | 95% CI | W72 − W71 mean | 95% CI | W72 − nonlocal mean | 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Whole-face RMSE (mm) | −0.801 | [−0.978, −0.633] | −0.262 | [−0.391, −0.140] | −0.448 | [−0.592, −0.310] |
| Nose RMSE (mm) | −0.541 | [−0.715, −0.372] | −0.121 | [−0.247, +0.004] | −0.262 | [−0.366, −0.159] |
| Exact 5,023-surface RMS (mm) | −0.982 | [−1.237, −0.728] | −0.318 | [−0.514, −0.128] | −0.599 | [−0.813, −0.398] |
| `refRatio` APE (percentage points) | +0.119 | [−0.400, +0.636] | +0.203 | [−0.198, +0.601] | −0.096 | [−0.430, +0.237] |
| `baryRef` APE (percentage points) | −0.112 | [−0.545, +0.324] | +0.179 | [−0.164, +0.519] | −0.084 | [−0.373, +0.208] |
| Predicted `tgtRatio` | +0.00044 | [−0.00512, +0.00594] | +0.00182 | [−0.00239, +0.00608] | −0.00183 | [−0.00557, +0.00203] |

W72 absolute means: whole 14.903 mm, nose 7.614 mm, scan RMS 20.254 mm, `refRatio` APE 11.713%, `baryRef` APE 5.961%, predicted `tgtRatio` 1.13320. Both ratio APE CIs against raw cross zero.

## Decision

W72 passed scan, whole/nose, ratio and topology checks. Scan RMS improved by 0.318 mm over W71 and 0.599 mm over nonlocal. Support reached 658/1,160 slots (56.72%), up from W71's 35.34%, but remained below 90%. **Overall gate failed; not promoted.** Zero retained triangle flips across all 1,160 outputs.

This evidence comes from synthetic resampling of fixed source photographs, not live phone video. No production files changed. Full per-subject metrics: [`agent2_w72_wider_yaw_tolerance_result.json`](../../artifacts/agent2_colab_explorer/agent2_w72_wider_yaw_tolerance_result.json); progress: [`agent2_w72_wider_yaw_tolerance_progress.json`](../../artifacts/agent2_colab_explorer/agent2_wider_yaw_tolerance_progress.json).
