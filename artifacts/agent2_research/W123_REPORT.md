# W123 report: closed-loop yaw-gap capture guidance

## Question

Does a sequential image-only guide that starts near frontal and requests a view from the largest currently unobserved 2D yaw interval reduce camera-azimuth blind-sector size compared with W92's fixed yaw-quantile selector?

## Execution and support

The frozen W123 policy ran on Colab Pro NVIDIA L4. FaceLandmarker processed 18,635 RGB images; 14,360 yielded valid detections. The protocol support gate passed: 776 of 777 registered frames (99.87%) had at least five detected views, across all 13 subjects. Inference took 364.31 seconds; bridge job `20261229_015628_agent2_w123_closed_loop_yaw_gap_guidance` exited 0. The paired subject bootstrap over frozen outcomes ran as L4 job `20261229_020424_agent2_w123_guidance_control_bootstrap`, exit 0.

## Results

The primary endpoint is guided minus yaw-quantile largest circular camera-azimuth gap. Positive values mean the guide leaves a larger blind sector.

| Views in prefix | Guided − quantile, degrees (95% CI) | Guided − random mean (95% CI) | Quantile − random mean (95% CI) |
|---:|---:|---:|---:|
| 2 | −5.19 [−7.08, −2.92] | +6.20 [+4.19, +8.43] | +11.39 [+9.97, +12.97] |
| 3 | −14.01 [−16.83, −10.62] | −1.71 [−4.53, +1.18] | +12.31 [+10.83, +13.64] |
| 4 | −2.21 [−5.38, +1.51] | +0.37 [−2.67, +3.66] | +2.57 [+1.26, +4.00] |
| 5 | **+20.73 [+17.20, +24.69]** | **+3.08 [+0.24, +6.25]** | **−17.65 [−19.30, −15.98]** |

All intervals are 10,000-resample paired subject-cluster bootstrap 95% CIs over 13 identities. The guide has a better gap than quantiles at the 2- and 3-view prefixes, is inconclusive at 4 views, then is significantly worse at the final five-view endpoint. At five views, fixed yaw quantiles beat random; the sequential guide is significantly worse than both comparators.

## Decision and limits

The preregistered hypothesis failed. Do not promote this yaw-gap midpoint guide or interpret the early-prefix gains as a successful five-view capture policy. The result is a fixed synchronized multi-camera selection simulation; it does not model user movement, timing, compliance, handheld phone video, reconstructed geometry, or physical-surface accuracy. Targets are fitted FLAME registrations. No production code or model weights changed, and no locked or established external scan cohort was opened.

## Reproducibility

- Protocol: [`W123_PROTOCOL.md`](W123_PROTOCOL.md).
- Frozen selector output: [`../agent2_colab_explorer/agent2_w123_closed_loop_yaw_gap_guidance_result.json`](../agent2_colab_explorer/agent2_w123_closed_loop_yaw_gap_guidance_result.json).
- Subject bootstrap controls: [`../agent2_colab_explorer/agent2_w123_guidance_control_bootstrap_result.json`](../agent2_colab_explorer/agent2_w123_guidance_control_bootstrap_result.json).
- L4 progress: [`../agent2_colab_explorer/agent2_w123_closed_loop_yaw_gap_guidance_progress.json`](../agent2_colab_explorer/agent2_w123_closed_loop_yaw_gap_guidance_progress.json).
- Selector source: [`../../research/agent2_w123_closed_loop_yaw_gap_guidance.py`](../../research/agent2_w123_closed_loop_yaw_gap_guidance.py).
- Bootstrap source: [`../../research/agent2_w123_bootstrap_control_contrasts.py`](../../research/agent2_w123_bootstrap_control_contrasts.py).
