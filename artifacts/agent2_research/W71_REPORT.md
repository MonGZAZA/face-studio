# W71 — Wider local temporal window

## Execution

- L4 job `20261228_154600_agent2_w71_wider_temporal_window`, exit 0; NVIDIA L4, 22.03 GiB VRAM; runner runtime 341.7 s, bridge elapsed 355.2 s.
- Same 232 RDF subjects and 6,960 synthetic trajectory frames as W70. Every method reconstructed from exactly five uniform RGB-derived views.
- Isolated change: local time radius two to four steps; yaw gap stayed 7.5°, neighbor cap stayed two, and distinct source photos remained required. Same data, detector, similarity alignment, median, reconstruction, exact scan scorer and topology guard.
- Compared raw, W70 radius-two local, W71 radius-four local, and a W71 count-matched nonlocal control at least six steps away.

## Paired results

Candidate minus raw; negative is better. All intervals are paired 10,000-resample subject bootstrap 95% CIs.

| Endpoint | W71 − raw mean | 95% CI | W71 − W70 mean | 95% CI | W71 − nonlocal mean | 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Whole-face RMSE (mm) | −0.539 | [−0.687, −0.402] | −0.154 | [−0.238, −0.081] | −0.323 | [−0.435, −0.223] |
| Nose RMSE (mm) | −0.419 | [−0.578, −0.269] | −0.100 | [−0.162, −0.044] | −0.136 | [−0.209, −0.064] |
| Exact 5,023-surface RMS (mm) | −0.664 | [−0.883, −0.466] | −0.244 | [−0.374, −0.129] | −0.449 | [−0.618, −0.297] |
| `refRatio` APE (percentage points) | −0.083 | [−0.544, +0.398] | −0.035 | [−0.218, +0.150] | −0.288 | [−0.552, −0.025] |
| `baryRef` APE (percentage points) | −0.291 | [−0.673, +0.080] | −0.060 | [−0.222, +0.091] | −0.206 | [−0.447, +0.030] |
| Predicted `tgtRatio` | −0.00138 | [−0.00603, +0.00337] | −0.00107 | [−0.00305, +0.00083] | −0.00353 | [−0.00623, −0.00084] |

Absolute means (raw / W70 / W71 / nonlocal): whole 15.704 / 15.319 / 15.165 / 15.488 mm; nose 8.155 / 7.836 / 7.736 / 7.871 mm; scan RMS 21.236 / 20.816 / 20.572 / 21.021 mm; `refRatio` APE 11.593 / 11.545 / 11.510 / 11.799%; `baryRef` APE 6.074 / 5.842 / 5.782 / 5.988%; `tgtRatio` 1.13277 / 1.13246 / 1.13139 / 1.13492.

## Decision

W71 improved exact scan RMS against raw, W70 and nonlocal, with whole/nose guardrails and ratio guardrails passing. Support rose from W70's 29.91% to 410/1,160 slots (35.34%), a +5.43 percentage-point increase; it still misses the 90% requirement. All 928 outputs retained zero triangle flips. Overall **research gate failed; no promotion**. Wider temporal reach improved this synthetic result but did not solve sparse support.

## Limits and artifacts

This remains a deterministic synthetic resampling of fixed source photographs, not real phone video. It establishes no live-capture or external-cohort result and changes no production files. Per-subject data: [`agent2_w71_wider_temporal_window_result.json`](../../artifacts/agent2_colab_explorer/agent2_w71_wider_temporal_window_result.json); progress: [`agent2_w71_wider_temporal_window_progress.json`](../../artifacts/agent2_colab_explorer/agent2_w71_wider_temporal_window_progress.json).
