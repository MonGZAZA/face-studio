# W108 — Face Anything five-view L4 feasibility

## Question and boundary

Can the public Face Anything implementation load on the configured Colab Pro L4 and jointly process exactly five uncalibrated RGB crops at its released 504-pixel input size? This is a one-identity execution feasibility check only. It does not measure surface accuracy, validate a capture policy, or authorize production use. The checkpoint is CC BY-NC 4.0 and remains research-only.

## Data and execution

The five RGB crops came from one HSRD-100 subject's 112-camera photo archive. Five were selected using image-only MediaPipe Pose yaw-proxy quantiles; XMP, camera IDs, calibration, depth, and scan data were not passed to the model. Masks were derived from RGB and supplied with the five crops. The 15,458,082,007-byte Face Anything checkpoint and all model payloads stayed in Colab `/content/workspace`; only compact JSON evidence was collected locally.

The first inference attempts exposed undeclared imports in the official runtime (`moviepy.editor`, `addict`, `pycolmap`, and `evo`). These were added to an isolated Python 3.12 Colab virtual environment. No repository production dependencies or application files were changed. The final run used Python 3.12, PyTorch 2.9.0+cu128, one NVIDIA L4 (22.03 GiB reported VRAM), the official checkpoint (SHA-256 `b563aec09dc8401d8270ed41c89e69e4c765f3806255607cae420af6d80efb1a`), and the official DA3-GIANT-1.1 backbone.

## Result

The joint five-image forward pass completed. It returned depth `(5, 504, 504)`, intrinsics `(5, 3, 3)`, extrinsics `(5, 4, 4)`, and canonical coordinates `(5, 504, 504, 3)`. Depth and canonical arrays were finite at every pixel. Predicted rotation determinants were 1.0 within about 2.4e-7, and rotation orthogonality residuals were at most 3.5e-7. Model load took 40.4 s; inference took 4.422 s. Peak allocated VRAM during inference was 9.15 GiB and peak reserved VRAM was 12.32 GiB. The L4 therefore completed this exact five-view 504-resolution pilot without OOM.

Cross-view canonical nearest-neighbor distances were variable: pairwise medians ranged from 0.0027 to 0.1407 in model coordinates (p95 0.0278 to 0.1786). These are descriptive diagnostics, not millimetre errors or evidence of accurate correspondence.

## Caveats and decision

One RGB-derived mask covered 100% of its crop, which is suspicious and requires mask-quality review. One predicted camera translation was near zero while the other four were nonzero; this deserves a coordinate/reference-frame audit before interpreting pose quality. The single identity cannot establish robustness. No scan was used in inference or scored, no triangles were produced or checked, and no 10,000-resample subject bootstrap was run. Thus the pipeline feasibility gate passed, while every accuracy, geometry, generalization, and production gate remains untested.

Next, perform a metadata-only HSRD subject-pairing and exact-file-size audit across the advertised identities. If a subject-disjoint, scan-paired protocol can be established without calibration entering inference, preregister a held-out multi-identity evaluation before opening scan geometry. Keep the current result out of the accuracy leaderboard and do not tune on RDF-11 or the already opened external cohorts.

## Evidence and reproducibility

- Colab job: `20261228_233123_agent2_w108_faceanything_five_view_pilot_retry5` (exit code 0).
- Result JSON: [`agent2_w108_faceanything_five_view_pilot_result.json`](../agent2_colab_explorer/agent2_w108_faceanything_five_view_pilot_result.json).
- Protocol: [`W108_PROTOCOL.md`](W108_PROTOCOL.md).
- Input/asset scout results: W106 and W107 JSONs under `artifacts/agent2_colab_explorer/`.
- Literature: [Face Anything paper](https://arxiv.org/abs/2604.19702), [official implementation](https://github.com/kocasariumut/FaceAnything), [checkpoint and license](https://huggingface.co/UmutKocasari/FaceAnything).
