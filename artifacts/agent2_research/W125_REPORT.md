# W125 report: post-fusion 3D ratio-anchor transfer

## Question and execution

W124's pre-fusion 2D landmark anchors reduced scan RMS but failed the `refRatio` gate. W125 copied the four raw-fusion 3D positions at vertices 129, 358, 133, and 362 into the local-consensus fused mesh, then applied the existing B0-relative topology guard.

The cache-only Colab Pro NVIDIA L4 job `20261229_024101_agent2_w125_postfusion_ratio_anchor_transfer` exited 0 in 77.89 seconds. It reused the frozen W124 fused outputs and W78 support cache; no detector inference was repeated. It evaluated 232 RDF-232 subjects, each using exactly five RGB-derived views.

## Results

Local-neighbor support was 1,077/1,160 slots (92.84%). The topology guard checked 2,088 meshes and retained **zero triangle flips**. Values below are candidate minus baseline; distances are mm and ratio APE differences are percentage points. CIs are paired 10,000-resample subject-bootstrap 95% intervals.

| Endpoint | Post-fusion anchor − raw | Post-fusion anchor − W77 local |
|---|---:|---:|
| Whole RMSE | −1.1872 [−1.4110, −0.9542] | −0.1764 [−0.1995, −0.1543] |
| Nose RMSE | −0.7122 [−0.9360, −0.4887] | −0.0678 [−0.0950, −0.0396] |
| Exact 5,023-surface RMS | **−1.3998 [−1.7279, −1.0705]** | **−0.0466 [−0.0563, −0.0377]** |
| `refRatio` APE | **−1.2535 [−1.9340, −0.5786]** | **−1.9460 [−2.6996, −1.2149]** |
| `baryRef` APE | −0.2026 [−0.7588, +0.3408] | −0.0620 [−0.6884, +0.5687] |

The candidate significantly improved scan RMS, `refRatio`, whole RMSE, and nose RMSE against raw and W77 local. It also beat the shuffled residual null by 0.8302 mm scan RMS [95% CI −1.3310, −0.3572]. The point estimate for `baryRef` APE improved, but its CI crossed zero. The frozen gate requires the `baryRef` upper CI to be <=0, so **the full gate failed on `baryRef` only**. No result was promoted.

## Interpretation and limits

The post-fusion 3D constraint worked better for `refRatio` than restoring the corresponding 2D detector landmarks before fusion. It preserved a large exact-surface gain and had zero flips. The evidence does not establish non-regression for `baryRef`; do not relax the preregistered gate after seeing this result. The next development step should inspect the `refRatio`/`baryRef` target relationship and subject-level uncertainty before designing another correction.

This is a development-only synthetic fixed-photo replay. RDF-11 and established external scan cohorts remained unopened. It is not handheld-capture or production evidence. No product code or weights changed.

## Reproducibility

- Protocol: [`W125_PROTOCOL.md`](W125_PROTOCOL.md).
- Full subject-level result: [`../agent2_colab_explorer/agent2_w125_postfusion_ratio_anchor_transfer_result.json`](../agent2_colab_explorer/agent2_w125_postfusion_ratio_anchor_transfer_result.json).
- Progress checkpoint: [`../agent2_colab_explorer/agent2_w125_postfusion_ratio_anchor_transfer_progress.json`](../agent2_colab_explorer/agent2_w125_postfusion_ratio_anchor_transfer_progress.json).
- Runner: [`../../research/agent2_w125_postfusion_ratio_anchor_transfer.py`](../../research/agent2_w125_postfusion_ratio_anchor_transfer.py).
