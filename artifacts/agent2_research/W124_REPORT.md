# W124 report: soft ratio-anchor preservation sweep

## Question and execution

W77 local landmark consensus improved exact scan RMS but regressed `refRatio` APE. W78's full restoration of the four ratio-defining x/y landmarks kept a scan gain but further worsened both ratio errors. W124 tested 25%, 50%, and 75% restoration strengths on the same five-view RDF-232 synthetic fixed-photo trajectory.

The Colab Pro NVIDIA L4 processed all 232 subjects, generated 13 fusion arms, and produced a 147,492,707-byte fused cache. The first job (`20261229_021921_agent2_w124_soft_ratio_anchor_sweep`) exited 1 only during final summary construction because a comparison key was lowercased. Its fused predictions were retained. The key was repaired and a score-only L4 job (`20261229_023253_agent2_w124_cached_surface_scoring`) reused that cache, reran the exact-surface and topology scoring, and exited 0 in 102.51 seconds. No detector inference was repeated on the successful scoring job.

## Support and topology

- 232 subjects, five selected RGB-derived views per fusion.
- Local-neighbor support: 1,077/1,160 slots (92.84%), above the 90% gate.
- 3,016 meshes checked across raw, W70–W74, local, three blend strengths, full anchor, nonlocal, and shuffled arms.
- Retained triangle flips: **0**.
- All paired intervals below are 10,000-resample subject-bootstrap 95% CIs over 232 RDF-232 subjects.

## Candidate deltas versus raw

Distances are millimetres; ratio APE differences are percentage points. Negative values favor the candidate.

| Anchor strength | Whole RMSE | Nose RMSE | Exact 5,023-surface RMS | `refRatio` APE | `baryRef` APE |
|---:|---:|---:|---:|---:|---:|
| 25% | −1.0218 [−1.2450, −0.8064] | −0.6589 [−0.8790, −0.4425] | **−1.3688 [−1.6927, −1.0403]** | **+0.6537 [+0.0448, +1.2801]** | −0.0914 [−0.6015, +0.4152] |
| 50% | −1.0343 [−1.2510, −0.8154] | −0.7277 [−0.9465, −0.5102] | **−1.3890 [−1.7110, −1.0661]** | **+0.7689 [+0.1758, +1.3698]** | +0.1791 [−0.3178, +0.6802] |
| 75% | −1.0461 [−1.2616, −0.8298] | −0.7500 [−0.9577, −0.5366] | **−1.4012 [−1.7218, −1.0776]** | **+1.1985 [+0.5865, +1.8255]** | **+0.6767 [+0.1617, +1.2003]** |

Each blend also beat W77 local on scan RMS: −0.0157 [−0.0280, −0.0052] mm, −0.0358 [−0.0610, −0.0163] mm, and −0.0480 [−0.0940, −0.0106] mm for 25%, 50%, and 75%, respectively. All three had scan gains over raw and the shuffled residual null, and met the whole/nose bounds. The 25% blend still significantly worsened `refRatio`; 50% worsened `refRatio` more, and 75% significantly worsened both ratio APEs. **No strength passed the frozen Pareto gate.**

## Decision and limits

Reject partial ratio-anchor preservation for this configuration. Increasing anchor strength modestly improved scan RMS while making ratio errors worse; it did not resolve W78's tradeoff. Do not tune this sweep on RDF-11 or established external cohorts. Results are development-only on a synthetic resampling of fixed RDF photographs and do not establish handheld capture or real-world accuracy. No production files or weights changed.

## Reproducibility

- Frozen protocol: [`W124_PROTOCOL.md`](W124_PROTOCOL.md).
- Full paired metrics and per-subject measurements: [`../agent2_colab_explorer/agent2_w124_soft_ratio_anchor_sweep_result.json`](../agent2_colab_explorer/agent2_w124_soft_ratio_anchor_sweep_result.json).
- Progress checkpoint: [`../agent2_colab_explorer/agent2_w124_soft_ratio_anchor_sweep_progress.json`](../agent2_colab_explorer/agent2_w124_soft_ratio_anchor_sweep_progress.json).
- Generated sweep entry point: [`../../research/agent2_w124_soft_ratio_anchor_sweep.py`](../../research/agent2_w124_soft_ratio_anchor_sweep.py).
- Cache-only scorer: [`../../research/agent2_w124_score_cached_fusions.py`](../../research/agent2_w124_score_cached_fusions.py).
