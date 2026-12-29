# W121 — Signed-axis scan-head proxy audit

## Question and method

W121 tested whether the W118–W120 RGB/scan-box disagreement was specific to the assumed world-Z head proxy. It reused the 45 frozen HSRD meshes, XMPs, and W120's frozen RGB-only full-source detections. All six signed world-axis tails were compared, with Brown3 radial distortion applied to every scan projection. No crop, detector output, or W115 metric changed.

## Results

W120 detected faces on 21/45 source images. Across those same RGB boxes, the `+Z` tail remained closest: median center distance **581.0 px**, median IoU **0.284** over 21 comparable views. The `+X`, `-X`, `+Y`, and `-Y` median IoUs were all zero, with median center distances 1,902, 2,420, 2,266, and 1,875 px respectively. The `-Z` tail had only three comparable boxes, zero median IoU, and median distance 3,602 px.

This does not establish that the top-six-percent `+Z` vertices represent the true head surface. It only shows that among these six post hoc geometric proxies, `+Z` is the closest to the frozen RGB boxes. Brown3 left the qualitative axis ordering intact.

## Evidence and limits

- Protocol: [`W121_PROTOCOL.md`](W121_PROTOCOL.md).
- Per-axis and per-view values: [`agent2_w121_signed_axis_head_proxy_audit_result.json`](../agent2_colab_explorer/agent2_w121_signed_axis_head_proxy_audit_result.json).
- Colab job `20261229_013853_agent2_w120_w121_brown3_projection_retry1`, exit 0 on NVIDIA L4.

This is exploratory proxy forensics, not registration truth or physical surface accuracy. It is not the CGF 5,023-point metric and does not affect the separate W115 depth result.
