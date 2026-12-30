---
license: apache-2.0
tags:
  - 3d
  - human-head
  - 3dmm
  - safetensors
  - comfyui
base_model:
  - google/gmr-v4
  - google/glr-v4
  - google/gnm-v4
---

# GNM Head models (safetensors)

Google's GNM Head v4.0 prediction models, converted from TFLite to safetensors so they run in plain PyTorch.
[ComfyUI-GNM](https://github.com/PozzettiAndrea/ComfyUI-GNM) downloads them automatically.

This is an unofficial conversion, not affiliated with or endorsed by Google. Nothing here is retrained: all credit
for the models goes to the authors of [google/GNM](https://github.com/google/GNM)
([technical report](https://arxiv.org/abs/2607.23687)).

## Files

| File | Size | What it does | Source |
| :--- | :--- | :--- | :--- |
| `gmr_head_v4_0.safetensors` | 1.87 GB | Face crop to identity, expression, joint rotations and translation | [google/gmr-v4](https://huggingface.co/google/gmr-v4), `gmr_head` |
| `glr_head_small_v4_0.safetensors` | 33 MB | Image to 729 2D face landmarks with variances | [google/glr-v4](https://huggingface.co/google/glr-v4), `glr_head_small` |
| `glr_head_large_v4_0.safetensors` | 1.59 GB | Same as above with a larger, more accurate model; about 12x slower on CPU | [google/glr-v4](https://huggingface.co/google/glr-v4), `glr_head_large` |
| `gnm_head_v4_0.npz` | 54 MB | The parametric head model: parameters to mesh | [google/gnm-v4](https://huggingface.co/google/gnm-v4), unmodified copy |

## Changes from the originals

- The three `.tflite` models are now `.safetensors`. Weights are float32, as in the originals.
- The operator graph and Google's `metadata.json` are stored as JSON in the safetensors metadata (`graph`,
  `model_metadata`). A regular `state_dict` loader is not enough to run them: use `tflite_graph.py` from ComfyUI-GNM,
  which replays the graph with torch ops.
- `gmr_head_v4_0.safetensors` holds only the `inference_with_camera_to_image` signature, which takes
  `color_image` and `camera_to_image`.
- `gnm_head_v4_0.npz` is byte-identical to Google's `v4_0/gnm_head.npz`, only renamed.

## Limitations

See Google's model cards, linked above, for intended use, out-of-scope uses and known limitations.

## License

[Apache License 2.0](LICENSE), the same as the original models. Copyright Google LLC.
