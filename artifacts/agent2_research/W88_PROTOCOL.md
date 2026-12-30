# W88 protocol: leakage-free image-quality ablation

## Why this rerun is required

A code audit found that W85/W86 `source_diverse_indices` added penalties using the known injected global-blur and eye-region-blur time slots. The nominal sequence-aware baseline therefore had direct access to synthetic stress labels. Its reconstruction comparisons cannot establish the effect of an image-only selector against an information-matched control. W88 replaces this baseline before interpreting any candidate effect.

## Prespecified design

Use the same 30-step RDF-232 synthetic source-photo trajectory and four arms: neutral baseline, sharpness-only, eye-openness-only, and the W85 combined score. For each source photo, the neutral representative is the frame whose known rescale factor is closest to 1.0; choose five source photos by the existing yaw-quantile rule. That representative and source selection may not use blur or eye-region stress labels, target scan data, identity, calibration, or outcomes. Candidate arms may choose a frame within the same five fixed source-photo IDs using the frozen W86 image-only score definitions.

Evaluate whole/nose RMSE, exact 5,023-vertex scan RMS, `refRatio` APE, `baryRef` APE, and `tgtRatio`; use paired-subject 10,000-resample bootstrap intervals and the existing zero-triangle-flip guard. Require all 232 RDF subjects and identical five source IDs across arms. No weights are fit on target metrics. Synthetic stress labels are audit-only and not selector inputs.

## Decision

No promotion from this synthetic replay. A future candidate can proceed only if the prespecified geometry and ratio gates pass, then it must be evaluated on locked RDF-11 and eligible external cohorts. Report negative and inconclusive outcomes.
