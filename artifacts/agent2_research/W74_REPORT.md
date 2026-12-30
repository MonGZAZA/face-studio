# W74 — Wider temporal radius at 25° yaw

## Execution

- L4 job `20261228_161826_agent2_w74_wider_temporal_radius`, exit 0, 22.03 GiB VRAM; runner runtime 421.8 s, bridge elapsed 441.3 s.
- Same 232 RDF subjects and 6,960 synthetic fixed-photo trajectory frames. Seven outputs per subject; every reconstruction still received exactly five uniform RGB-derived views.
- Single change from W73: radius four to eight steps with 25° yaw held fixed. Distinct source and max two neighbors unchanged. Included W70–W73 baselines and a matched nonlocal control (`|dt|>=10`).

## Paired results

Candidate minus comparator; negative means lower error. Paired 10,000-resample subject bootstrap.

| Endpoint | W74 − raw mean | 95% CI | W74 − W73 mean | 95% CI | W74 − nonlocal mean | 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Whole-face RMSE (mm) | −0.806 | [−0.999, −0.608] | −0.137 | [−0.194, −0.082] | −0.434 | [−0.595, −0.276] |
| Nose RMSE (mm) | −0.510 | [−0.702, −0.313] | −0.116 | [−0.198, −0.032] | −0.304 | [−0.448, −0.162] |
| Exact 5,023-surface RMS (mm) | −1.121 | [−1.419, −0.813] | −0.283 | [−0.396, −0.177] | −0.615 | [−0.855, −0.376] |
| `refRatio` APE (percentage points) | +0.592 | [−0.025, +1.197] | +0.193 | [−0.006, +0.409] | +0.116 | [−0.452, +0.707] |
| `baryRef` APE (percentage points) | +0.101 | [−0.407, +0.625] | +0.089 | [−0.089, +0.277] | +0.040 | [−0.457, +0.550] |
| Predicted `tgtRatio` | +0.00699 | [+0.00029, +0.01384] | +0.00265 | [+0.00056, +0.00490] | +0.00296 | [−0.00285, +0.00896] |

W74 absolute means: whole 14.898 mm, nose 7.645 mm, scan RMS 20.115 mm, `refRatio` APE 12.186%, `baryRef` APE 6.175%, `tgtRatio` 1.13976. Both ratio APE comparisons vs raw cross zero.

## Decision

W74 improved scan RMS against raw and W73, and beat nonlocal by 0.615 mm. Difference from W72 was inconclusive (−0.138 mm, 95% CI [−0.335, +0.054]). Support rose only to 906/1,160 slots (78.10%), below the 90% gate. All 1,624 meshes retained zero flips. **Overall gate failed; no promotion.**

## Limits and evidence

Synthetic resampling of fixed source photos only; not live phone video. No production changes. Full per-subject metrics: [`agent2_w74_wider_temporal_radius_result.json`](../../artifacts/agent2_colab_explorer/agent2_w74_wider_temporal_radius_result.json); progress: [`agent2_w74_wider_temporal_radius_progress.json`](../../artifacts/agent2_colab_explorer/agent2_w74_wider_temporal_radius_progress.json).
