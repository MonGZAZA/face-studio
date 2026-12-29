# W155 literature and asset scout — 2026-12-29

## Skullptor (CVPR 2026)

The official project describes a cross-view normal predictor followed by inverse-rendering mesh optimization. Its method consumes sparse multi-view images **and known camera parameters**; the optimization also aligns rendered normals to the views. That camera-pose dependency does not satisfy Face Studio's five uncalibrated RGB input contract as-is. The official repository is public, but the README says its purpose-trained Skullptor model cannot be redistributed because it was trained on private data. The repository provides a DAViD-backbone inference path instead, with a stated quality limitation relative to their purpose-trained model. Its source/model license is research-only copyleft, so Skullptor code or derivatives are unsuitable for a production promotion path.

Sources: [official project page](https://ubisoft-laforge.github.io/character/skullptor/), [official repository README](https://github.com/ubisoft/ubisoft-laforge-Skullptor/blob/main/README.md), [repository license](https://github.com/ubisoft/ubisoft-laforge-Skullptor/blob/main/LICENSE.txt), [Ubisoft research summary](https://www.ubisoft.com/en-us/studio/laforge/news/6OjEwYYCVdydDvDYStOXP6/skullptor-highfidelity-3d-head-reconstruction-in-seconds).

## DAViD single-image normal model

Microsoft's official DAViD model card describes a human-centric, single-image normal predictor, trained with synthetic data, with an MIT model/runtime license. The released Base normal ONNX is listed at 428.42 MB; the Large model is listed at 1,314.13 MB. This is a practical research teacher candidate for isolated per-view normal prediction, but independent camera-space normals cannot be fused into a common 3D surface without recovering a consistent orientation/pose or learning cross-view alignment. Model size also makes the Base model a cloud-teacher candidate rather than an assumed browser asset. No model was downloaded or staged during this scout.

Sources: [DAViD official repository](https://github.com/microsoft/DAViD), [surface-normal model card](https://github.com/microsoft/DAViD/blob/main/model_cards/surface_normal_model.md), [DAViD paper](https://arxiv.org/abs/2507.15365).

## Next experiment filter

Before any DAViD/Skullptor inference, check the Face Studio research cache and Colab staging for the exact ONNX/checkpoint, record its SHA-256 and license, and inspect whether an authorized face-relative orientation signal exists under the uncalibrated five-RGB contract. If no such signal exists, run a bounded orientation/normal consistency feasibility audit before any scan-scored claim. Do not download Skullptor's custom checkpoint, do not rely on calibrated extrinsics as model input, and keep the work research-only.
