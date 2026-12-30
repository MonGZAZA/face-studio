# W73 — Further yaw tolerance

## Execution

- Colab job `20261228_160815_agent2_w73_further_yaw_tolerance`, exit 0 on L4 (22.03 GiB VRAM); runner runtime 397.6 s, bridge elapsed 414.4 s.
- Same RDF-232 cohort and 30-step synthetic fixed-photo trajectories. Six outputs per subject: raw, W70, W71, W72, W73 and count-matched nonlocal. All use the same five uniform reconstructed RGB-derived views.
- Isolated candidate change from W72: yaw gap 15° to 25° at fixed temporal radius four; at most two neighbors and distinct-source requirement unchanged.

## Paired results

Candidate minus comparator; negative values mean lower error. Paired 10,000-resample subject bootstrap.

| Endpoint | W73 − raw mean | 95% CI | W73 − W72 mean | 95% CI | W73 − nonlocal mean | 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Whole-face RMSE (mm) | −0.669 | [−0.861, −0.481] | +0.132 | [+0.021, +0.247] | −0.315 | [−0.475, −0.150] |
| Nose RMSE (mm) | −0.394 | [−0.567, −0.215] | +0.146 | [+0.023, +0.273] | −0.177 | [−0.328, −0.034] |
| Exact 5,023-surface RMS (mm) | −0.838 | [−1.117, −0.558] | +0.144 | [−0.024, +0.317] | −0.401 | [−0.649, −0.148] |
| `refRatio` APE (percentage points) | +0.399 | [−0.159, +0.974] | +0.280 | [−0.113, +0.685] | +0.150 | [−0.393, +0.687] |
| `baryRef` APE (percentage points) | +0.012 | [−0.468, +0.490] | +0.125 | [−0.203, +0.452] | −0.020 | [−0.486, +0.462] |
| Predicted `tgtRatio` | +0.00434 | [−0.00186, +0.01059] | +0.00391 | [−0.00013, +0.00808] | +0.00321 | [−0.00259, +0.00903] |

Absolute W73 means: whole 15.035 mm, nose 7.761 mm, scan RMS 20.398 mm, `refRatio` APE 11.993%, `baryRef` APE 6.086%, predicted `tgtRatio` 1.13711.

## Decision

Support rose to 845/1,160 slots (72.84%) from W72's 56.72%, but remains below 90%. W73 improved scan RMS against raw and nonlocal; its scan difference from W72 was inconclusive and the point estimate was worse (+0.144 mm). Whole and nose RMSE also worsened against W72 with CIs above zero. All 1,392 meshes retained zero flips. **Overall gate failed; no promotion.** The 25° setting buys coverage at the cost of the prior candidate's accuracy.

## Scope

Synthetic resampling of fixed source photographs only, not live phone video. No production files changed. Full per-subject metrics: [`agent2_w73_further_yaw_tolerance_result.json`](../../artifacts/agent2_colab_explorer/agent2_w73_further_yaw_tolerance_result.json); progress: [`agent2_w73_further_yaw_tolerance_progress.json`](../../artifacts/agent2_colab_explorer/agent2_w73_further_yaw_tolerance_progress.json).
