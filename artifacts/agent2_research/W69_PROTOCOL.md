# W69 — Depth-loss weight follow-up

## Motivation

W67's aligned RGB student reduced held-out synthetic normal angular error versus a training-identity pixel-mean predictor, but normalized-depth RMSE increased. The shuffled-target arm improved neither metric. W68 transfer is gated until both map endpoints improve, so W69 tests one targeted change before deciding whether to stop this research line.

## Hypothesis and single factor

Increasing the normalized-depth loss coefficient from 0.25 to 1.0 will improve held-out depth RMSE while preserving the normal-map gain. Only the coefficient changes. Reuse the W67 script and fixed seed/split, model, optimizer, 10-epoch schedule, aligned arm, shuffled-target control, train-identity pixel-mean comparator, and 10,000 paired subject bootstrap. Set `AGENT2_WAVE=w69` and `AGENT2_DEPTH_WEIGHT=1.0` so checkpoints and collected artifacts do not overwrite W67.

## Data and boundary

Use the already-ingested HumanStereoPreview on Colab ephemeral NVMe. Split by the same 82 training / 21 held-out synthetic identities (seed 6700); no session from a held-out identity enters fitting. Inputs are per-session 64×64 RGB crops. Physical-depth and normal maps are training/evaluation targets only; calibration is unused. This is map prediction, not a mesh or true-surface benchmark.

## Pass/fail criteria

- Aligned candidate-minus-pixel-mean 95% subject-bootstrap CI upper bound is below zero for both normal angular error and normalized-depth RMSE.
- Shuffled-target control demonstrates no improvement on either endpoint: both CI lower bounds are at least zero.
- All output metrics are finite and parameter count is at most 100,000.
- If any criterion fails, stop the HumanStereo map-pretraining line and leave W68 gated. A pass authorizes only designing the fold-isolated RDF-232 transfer study; it does not promote a model.

## Budget and execution

One Colab Pro NVIDIA L4 job, up to 10 epochs per arm, with per-epoch Drive checkpointing and collected JSON/weights/progress. No local training and no additional dataset download.
