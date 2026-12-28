# W108 — Face Anything five-view L4 feasibility

## Literature basis

Face Anything (ECCV 2026) jointly predicts depth, camera rays/poses, and dense canonical face coordinates from an image sequence. It is relevant to the five-view bottleneck because canonical maps can associate facial points across views, while the network predicts poses from RGB instead of requiring supplied extrinsics. The official implementation is public, but its 15 GB checkpoint is licensed CC BY-NC 4.0 and therefore research-only. Its paper reports 19 GB peak GPU memory in its efficiency experiment on an 80 GB GPU; an L4 run must measure its own memory and may fail at the released 504-pixel resolution. Sources: [paper](https://arxiv.org/abs/2604.19702), [official code and inference options](https://github.com/kocasariumut/FaceAnything), [checkpoint](https://huggingface.co/UmutKocasari/FaceAnything).

## Hypothesis

Given exactly five uncalibrated RGB face crops selected only from image-derived head-pose estimates, Face Anything can return valid dense canonical maps and nondegenerate predicted poses jointly on Colab L4. This is a pipeline feasibility hypothesis, not an accuracy or production hypothesis.

## Input and procedure

- Use one public HSRD-100 pose as a one-identity pilot. Its photo archive contains 112 camera JPEGs and its paired LOD0/LOD2 scan archives are available under CC BY 4.0. Select five views using five quantiles of a MediaPipe Pose image-only yaw proxy; derive crop masks only from RGB. Do not read or provide XMP, camera IDs, calibration, depth, or scan data to Face Anything.
- Keep the photo archive, scan archive, checkpoint, base-model cache, five crops, and model outputs on Colab `/content/workspace` only. Do not collect any of those payloads to Windows or Drive. The scratch L4 disk has sufficient space; direct model/cache staging must not use the Drive bridge.
- Run the official model jointly on the five 504-resolution RGB crops with predicted camera poses enabled. Record Python/CUDA/package versions, checkpoint and input hashes, loading/inference status, peak allocated/reserved VRAM, runtime, output shapes, finite/valid fractions, pose determinants, and pairwise canonical-coordinate consistency.
- Report no true-surface score in this one-subject pilot. The scan has not entered inference, selection, or parameter fitting. Any later surface comparison needs a separate protocol and identity-level evaluation across the ten HSRD people; it must preserve zero-calibration inputs and keep HSRD out of all training/tuning if presented as external evaluation.

## Gates and failure conditions

Pass feasibility only if the official checkpoint loads and one joint five-view forward pass returns finite depth, predicted intrinsics/extrinsics, and canonical maps for all five frames without OOM. Otherwise report the precise failure and do not substitute independent per-frame outputs as evidence of joint five-view fusion. No model change is promoted. CC BY-NC model weights are not eligible for browser or commercial production handoff.
