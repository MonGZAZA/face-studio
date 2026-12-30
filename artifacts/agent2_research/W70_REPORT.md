# W70 — Local-burst landmark consensus

## Execution

- Colab job: `20261228_153529_agent2_w70_local_burst_landmark_consensus_r5`.
- Device: NVIDIA L4, 22.03 GiB VRAM. Exit code 0; runner runtime 319.0 seconds; bridge elapsed 331.2 seconds.
- Data: 232 RDF subjects, 30 synthetic trajectory slots per subject (6,960 attempted frames), built from fixed source photographs with synthetic scale, blur, and eye-line stress. This is not live smartphone video.
- Inputs to every reconstruction: exactly five uncalibrated RGB-derived landmark views. No camera IDs, calibration, depth, or cross-subject fitting entered the method.
- Compared raw uniform five-view input, local consensus (at most two distinct-source neighbors within two steps and 7.5° yaw), and a count-matched yaw-close nonlocal control (at least four steps away).
- All 696 meshes passed the B0-relative local Jacobian guard with **zero retained triangle flips**. All paired intervals use 10,000 subject bootstrap resamples.

## Paired results

Candidate minus raw; negative values are improvements.

| Endpoint | Local − raw mean | 95% CI | Nonlocal − raw mean | 95% CI | Local − nonlocal mean | 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Whole-face RMSE (mm) | −0.385 | [−0.516, −0.260] | −0.256 | [−0.366, −0.150] | −0.129 | [−0.207, −0.063] |
| Nose RMSE (mm) | −0.319 | [−0.466, −0.180] | −0.282 | [−0.421, −0.151] | −0.038 | [−0.089, +0.016] |
| Exact registered-surface RMS (mm) | −0.420 | [−0.610, −0.244] | −0.253 | [−0.409, −0.103] | −0.167 | [−0.276, −0.071] |
| `refRatio` APE (percentage points) | −0.049 | [−0.474, +0.393] | +0.140 | [−0.262, +0.570] | −0.188 | [−0.380, −0.013] |
| `baryRef` APE (percentage points) | −0.232 | [−0.584, +0.133] | −0.029 | [−0.350, +0.307] | −0.203 | [−0.400, −0.024] |
| Predicted `tgtRatio` | −0.00031 | [−0.00462, +0.00404] | +0.00100 | [−0.00328, +0.00533] | −0.00131 | [−0.00346, +0.00086] |

Absolute means (raw / local / nonlocal): whole 15.704 / 15.319 / 15.448 mm; nose 8.155 / 7.836 / 7.873 mm; scan RMS 21.236 / 20.816 / 20.983 mm; `refRatio` APE 11.593 / 11.545 / 11.733%; `baryRef` APE 6.074 / 5.842 / 6.045%; `tgtRatio` 1.13277 / 1.13246 / 1.13377.

## Decision

Six accuracy/guard gates passed: surface RMS improved against raw and nonlocal control, whole and nose CIs met the +0.05 mm noninferiority bound, both ratio APEs had no clear regression, and retained flips were zero. The capture-support gate failed: local neighbors existed for 347/1,160 keyframe slots (29.91%), versus the required 90%; nonlocal support was 314/1,160 (27.07%). The experiment is therefore **research-gate failed and not promoted**. The conditional gains are promising, but the approach is available for too few slots under the strict temporal/yaw/source rules. No production files changed.

## Reproducibility and limits

- Full per-subject metrics and gate values: [`agent2_w70_local_burst_landmark_consensus_result.json`](../../artifacts/agent2_colab_explorer/agent2_w70_local_burst_landmark_consensus_result.json).
- Progress checkpoint: [`agent2_w70_local_burst_landmark_consensus_progress.json`](../../artifacts/agent2_colab_explorer/agent2_w70_local_burst_landmark_consensus_progress.json).
- The MediaPipe 1.5.0 Tasks dependency was bootstrapped only on Colab. The existing FaceLandmarker model was staged into the Drive bridge after SHA-256 verification (`64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`). No dataset bytes were copied onto C: or committed.
- Four setup/debug submissions stopped before a valid final metric run: `20261228_152143_...` lacked MediaPipe (0.29 s); `20261228_152455_...` called a `scripts/` path that the bridge does not sync (0.22 s); `20261228_152604_...` installed MediaPipe but lacked the staged model (65.26 s); `20261228_152832_...` completed all detections but passed NumPy arrays to a torch-only scorer (302.28 s). Each issue was corrected; only the fifth job above supplies the reported metrics.
- The local-minus-nonlocal comparisons are conditional on this synthetic fixed-photo trajectory. They do not establish live-video, phone-device, or external-cohort performance.
