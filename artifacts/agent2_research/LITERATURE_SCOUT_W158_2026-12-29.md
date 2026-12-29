# W158 literature and asset scout — face normals with an explicit coordinate frame

## Candidate screen

### Pixel3DMM — priority candidate

- Official project: [Pixel3DMM repository](https://github.com/SimonGiebenhain/pixel3dmm), [paper](https://arxiv.org/abs/2505.00615), and [author's Hugging Face checkpoint repository](https://huggingface.co/SimonGiebenhain/Pixel3dmm).
- Its README explicitly says normal predictions are in the **FLAME coordinate system**, rather than camera space. This is a plausible shared frame across independent photos and avoids inventing an image-camera axis mapping.
- Official project/model repositories state **CC BY-NC 4.0**. Suitable for this noncommercial research campaign; not suitable for production promotion without separate licensing.
- Author's Hugging Face repo contains `normals.ckpt` at about **1.47 GB** and `uv.ckpt` at about **2.25 GB**. Only the normal checkpoint is needed for W158/W159. A separate public mirror reports the normal checkpoint SHA-256 `e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da`; verify this against the author's download before using it.
- The official inference script expects a 512-square cropped RGB image and a segmentation mask; the project's full preprocessing uses face parsing and MICA. Its network can be called directly, but a bare square resize/full mask would be a runtime smoke input only, not a faithful accuracy evaluation. A multi-view experiment must freeze face crop/mask handling and preserve the RGB-only/no-extrinsics boundary.

### DSINE — explicit camera convention, lower fit

- Official README defines a right-handed `(X,Y,Z)=(right,down,front)` system and outward normals, including fronto-parallel `(0,0,1)`.
- DSINE is general-scene, and its network conditions predictions on per-pixel ray direction; repository examples include camera intrinsics. A default-intrinsics assumption would be a new method choice, so it is not the first candidate for this uncalibrated five-view protocol. Its license/weight provenance also needs an exact model-specific audit before use.

### Sapiens2 — excluded by its terms

- Sapiens2 documents camera-frame unit normals and its 0.4B normal checkpoint is 1.81 GB. However, its model license expressly prohibits use for biometric processing. Face Studio facial reconstruction/morphometrics falls within that prohibited scope; do not use these materials for this campaign.

## Colab asset probe

Job `20261229_064947_agent2_w158_pixel3dmm_asset_probe` exited 0 on NVIDIA L4. Colab `/content/workspace` had 188.5 GiB free; no Pixel3DMM model was already staged. No model was downloaded by the probe. Result: [`agent2_w158_pixel3dmm_asset_probe.json`](../agent2_colab_explorer/agent2_w158_pixel3dmm_asset_probe.json).

## Decision

Proceed with the small, checksum-verified Pixel3DMM normal-checkpoint runtime pilot on L4. Keep the 1.47 GB checkpoint on Colab ephemeral disk. If official inference dependencies or preprocessing cannot be established without gated assets, stop at that contract finding and do not score accuracy.
