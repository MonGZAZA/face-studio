# W95 protocol: DenseMarks multiview teacher feasibility

## Question and hypothesis

Can the released DenseMarks 512×512 canonical-embedding teacher run safely on the Colab Pro NVIDIA L4 for the Face Studio five-view workload, and do its per-pixel embeddings recover the 79 published canonical landmark anchors on held-out face images better than a shuffled-anchor control?

The hypothesis is that the canonical embedding gives a usable cross-view alignment signal while fitting batch-one inference within the 22.03 GiB L4. This is an exploratory Tier B teacher check, not a browser deployment candidate or a reconstruction-accuracy test.

## Evidence scout and license

Pozdeev, Artemov, Bhattarai and Sevastopolsky, *DenseMarks: Learning Canonical Embeddings for Human Heads Images via Point Tracks*, ICLR 2026, arXiv:2511.02830. The model card lists a public 508 MB `model.safetensors`, a 0.1B-parameter DINOv3 ViT-B/16 plus DPT model, and CC BY-NC 4.0 checkpoint terms. The GitHub implementation is MIT. The authors describe use for canonical point correspondences, tracking and multiview stereo. This experiment uses only the released inference checkpoint; it does not retrain on the external validation cohort.

## Cohort and processing

- Source: the already staged RealDenseFace-Ava256 validation split, 13 held-out identities, under `data/external_bench/realdenseface_ava256_validation/`.
- For each identity, choose three registered frame IDs at rounded 0%, 50% and 100% positions from the lexically sorted W92-valid frame list. W92's frozen image-only yaw-quantile selection supplies five distinct RGB camera images for each frame. Camera calibration and registration are not passed to the model or cropper.
- Crop from each image's detected MediaPipe 468-point bounding box, square side `1.35 × max(width,height)`, centered on that box, black padded outside the source image, and resize to 512×512. Detect the 468 points on the uncropped RGB image; map their coordinates through the same crop transform.
- Run DenseMarks one image at a time. At the 79 indices named in the publisher asset, bilinearly sample predicted canonical UVW and compare with the corresponding 79 fixed positions from the publisher asset.
- Negative control: deterministically permute the 79 target rows within each image with seed 20261295. This checks whether the published anchor correspondence carries signal; it is not a model-comparison baseline.

## Metrics and gates

Primary feasibility endpoint: per-image mean Euclidean UVW distance in the unit cube over 79 anchors. Average first over views and frames within subject; compare correctly paired anchors with the shuffled-target control by 10,000 paired subject-cluster bootstrap resamples (seed 20261295, 13 subject clusters). Also report per-subject cross-view spread of UVW at the same 79 MediaPipe landmarks, image count, detection failures, total runtime, median/p95 inference latency, peak allocated/reserved CUDA memory, GPU identity, exact checkpoint revision and code revision.

Require exactly 13 subjects and 39 frames, at least 90% of the 195 selected images to complete both MediaPipe detection and DenseMarks inference, finite outputs, and peak reserved VRAM below 21 GiB. Stop on a gated checkpoint, missing model code/assets, L4 mismatch, OOM, or failed support gate.

The 79-anchor target is a published learned canonical convention, not an independently measured 3D surface. A pass demonstrates runtime/correspondence feasibility only. It does not support a Face Studio mesh-accuracy, triangle-flip, or physical-scan claim and cannot promote a production change.

## Reproducibility and data handling

Run only via `research/colab_bridge.py` with job prefix `agent2_`. Download the 508 MB checkpoint to Colab ephemeral storage; do not collect or copy it to Windows/Drive Desktop. Collect only compact JSON result/progress files. Keep the local source and outputs within `scripts/agent2_research/` and `artifacts/agent2_research/` respectively.

Sources: [ICLR 2026 paper](https://openreview.net/forum?id=KOvRxAMBzV), [official implementation](https://github.com/diddone/densemarks), [Hugging Face model card](https://huggingface.co/diddone/densemarks).
