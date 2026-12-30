# W159 — Pixel3DMM five-view FLAME-frame consistency

## Result

The preregistered consistency gate passed on Colab Pro NVIDIA L4. All **232/232 RDF-232 development subjects** had five distinct selected source photos and all 468 finite landmark-normal samples in every view. The run used the exact W156-selected view IDs, Pixel3DMM's author checkpoint, and the frozen Face Studio crop adaptation.

| Paired contrast (candidate minus control) | Mean | 95% paired subject bootstrap CI |
|---|---:|---:|
| Matched landmark correspondence minus independent per-view landmark-index shuffle | −25.911° | [−26.408°, −25.417°] |
| Pixel3DMM minus W156 DAViD raw | −12.007° | [−12.475°, −11.540°] |
| Pixel3DMM minus W156 DAViD assumed-canonical | −39.886° | [−40.635°, −39.132°] |

Pixel3DMM mean matched cross-view disagreement was **28.441°**, compared with **54.352°** for the spatial-shuffle null. Mean within-view RMS direction dispersion was **41.630°**, above the preregistered 5° non-collapse threshold. All four frozen gates passed. Bootstrap intervals use 10,000 subject resamples.

## Execution and artifacts

- L4: NVIDIA L4, 22.03 GiB VRAM, CUDA 13.0, PyTorch 2.14.1+cu130.
- Successful bridge job: `20261229_070639_agent2_w159_pixel3dmm_five_view_normal_consistency`; exit 0; 234.54 seconds bridge runtime (215.452 seconds reported experiment runtime).
- Pixel3DMM code revision: `fcd1fa973c7715b02a8948dfc679dff53cf85924`.
- Normal checkpoint: 1,469,022,184 bytes; SHA-256 `e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da`. It stayed in Colab ephemeral storage.
- Only the 270,840-byte aggregate/per-subject result JSON was collected: [`agent2_w159_pixel3dmm_five_view_normal_consistency.json`](../agent2_colab_explorer/agent2_w159_pixel3dmm_five_view_normal_consistency.json). No checkpoint, source image, or normal map was collected.
- Runner: [`agent2_w159_pixel3dmm_five_view_normal_consistency.py`](../../research/agent2_w159_pixel3dmm_five_view_normal_consistency.py), mirrored under `scripts/agent2_research/` for the project research record.
- Protocol: [`W159_PROTOCOL.md`](W159_PROTOCOL.md).

## Interpretation boundary

This supports cross-view landmark-index consistency under the frozen input and crop protocol. It does **not** establish normal accuracy or physical-surface accuracy. The crop is a Face Studio adaptation from MediaPipe's 468-point bounding box, not Pixel3DMM's official MICA/parser crop; there is no parser mask. The W156 comparisons inherit DAViD's undocumented axis convention and are descriptive secondary contrasts, not a validated model ranking. No scan targets, RDF-11, external cohorts, mesh, or production code were used. A separate scan-scored development preregistration is required before making a surface-accuracy claim.
