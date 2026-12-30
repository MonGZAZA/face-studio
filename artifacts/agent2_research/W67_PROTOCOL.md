# W67 — Tiny RGB normal/depth student pretraining

## Literature scout

- *Skullptor: High Fidelity 3D Head Reconstruction in Seconds with Multi-View Normal Prediction* (Artru et al., 2026, arXiv:2602.21100) uses view-aware cross-attention for consistent sparse-view normals, then inverse-rendering optimization. Its camera-aware setup is outside Face Studio's five uncalibrated RGB input contract; only learned normal prediction is relevant here.
- *FaceLift* (ICCV 2025) uses synthetic heads and input-view reconstruction to reduce the synthetic-to-real identity gap. Its generated views and camera poses are not imported.
- *FitDiff* (WACV 2025) jointly predicts shape and normal/reflectance maps, but is a large diffusion model; it motivates map supervision, not deployment architecture.

## Question and hypothesis

Can a compact RGB-only student learn per-view normals and scale/shift-normalized depth from HumanStereoPreview and outperform a train-subject pixel-mean predictor on held-out synthetic identities? A shuffled-target student is the falsification control.

This is a bounded pretraining feasibility wave, not evidence of improved real-face reconstruction. The model accepts one RGB crop per forward pass and shares weights across exactly five views in any later integration. Depth, normals, masks, subject IDs, and calibration are training/evaluation labels or metadata only; no calibration or sensor depth enters the model.

## Data and split

- Use the already downloaded `asergiu/HumanStereoPreview` files on Colab ephemeral storage only.
- Pair left RGB, physical-depth NPZ, normal-map NPZ, and mask NPZ by exact session stem. Expect 103 synthetic identities and 1,438 complete sessions; exclude the non-subject `manifest/` folder.
- Deterministic subject-group split: 80% train identities and 20% held-out validation identities, seed 6700. No session from a held-out identity enters training. Ignore camera calibration completely.
- Crop from the foreground mask to 64x64. Normalize depth per session by a robust in-mask scale; normalize normal vectors and use masks only for losses and metrics.

## Model and comparison

- One small depthwise-separable CNN, RGB 64x64 to normal XYZ plus normalized depth maps; enforce a 100,000-parameter cap.
- Fit one model on aligned training samples and one same-architecture shuffled-target control. Train each for at most 10 epochs.
- Compare held-out subject-level mean normal angular error and normalized-depth RMSE against a pixelwise mean map fitted on training identities only.
- Use 10,000 paired subject-bootstrap resamples for candidate-minus-baseline intervals. Report the shuffled-control interval and all subject/session counts.

## Decision and budget

- Success for this wave requires both primary error intervals to favor the aligned student over the mean-map baseline, the shuffled control to fail to reproduce those gains, finite outputs, and at most 100,000 parameters. This only authorizes W68 transfer evaluation; it does not promote a Face Studio model.
- Maximum budget: one Colab Pro L4 job, 7,200 seconds, two 10-epoch training arms, per-epoch progress records, and a final small weight file. Stop before training on subject overlap, missing pairs, corrupt maps, invalid masks, or non-L4 execution. Preserve completed checkpoints/metrics and label partial execution incomplete.
- Mesh flip checks do not apply to this map-only wave. Any later mesh-producing transfer must use the campaign's exact zero-retained-flip gate.

## References

- Artru et al., 2026: https://arxiv.org/abs/2602.21100
- Lyu et al., ICCV 2025: https://openaccess.thecvf.com/content/ICCV2025/html/Lyu_FaceLift_Learning_Generalizable_Single_Image_3D_Face_Reconstruction_from_Synthetic_Heads_ICCV_2025_paper.html
- Galanakis et al., WACV 2025: https://openaccess.thecvf.com/content/WACV2025/html/Galanakis_FitDiff_Robust_Monocular_3D_Facial_Shape_and_Reflectance_Estimation_using_Diffusion_Models_WACV_2025_paper.html
