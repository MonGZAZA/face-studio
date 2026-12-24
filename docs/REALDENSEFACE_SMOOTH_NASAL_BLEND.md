# Smooth local nasal blend ablation

## Hypothesis

A smooth, spatially limited blend back toward the raw Face Studio mesh might preserve local nasal shape that a globally scan-trained shape corrector oversmooths. The mask is Gaussian in canonical template space around the alar, bridge and tip vertices. The candidate is `corrected + retention * mask * (raw - corrected)`; outside the local mask it stays equal to the scan-trained correction.

## Protocol

- 232 official RealDenseFace-Ava256 train subjects; five-fold subject-held-out coordinate-ridge predictions (ridge 10) provide all tuning predictions.
- 11 official validation subjects excluded from tuning.
- Grid: Gaussian sigma {.15, .30, .45, .60} cm and raw-mesh retention {0, .25, .5, .75, 1}.
- Scores: whole-face vertex error, mask-weighted nose error, and scan-mapped alar width, nose length, nasal height and nose depth. Candidate selection required whole-face and nose-region error within .25 mm of their best OOF value, then minimized the mean of the four measurement MAEs normalized by the no-blend correction MAEs.
- The output is a full 468-vertex triangular mesh. Ratios and four distances are computed directly from its vertices.

## Results

Train-only joint selection chose sigma .15 cm and raw-mesh retention 0.0. The geometry and nose-region selections also chose retention 0.0. Thus local reversion did not improve the supervised correction on the held-out training folds.

One small setting (sigma .15, retention .25) lowered OOF alar-width MAE from 1.714 to 1.686 mm and width-ratio MAPE from 4.597% to 4.539%, but increased nose-length MAE 0.774 to 0.778 mm, nasal-height MAE 1.688 to 1.759 mm, nose-depth MAE 1.692 to 3.362 mm and mask-weighted nasal surface error 1.966 to 2.145 mm. The joint objective rejects it.

On the 11 validation scans, selected retention 0.0 exactly reproduces the global correction: 43.031 mm whole-face surface error and 11.601% nose-width ratio MAPE. UVFaceFusion is 43.543 mm and 7.823%. The global correction therefore remains lower on the surface point estimate, while UVFaceFusion remains better on the ratio. Held-out mapped-topology component MAEs for the selected correction are 2.717 mm width, .988 mm length, 2.062 mm nasal height and 1.831 mm depth. The raw mesh has 2.619, 4.060, 2.802 and 13.324 mm respectively. So this baseline already trades a small width regression for much better length, height and depth under this mapping; the tested local blend did not improve that bundle.

## Interpretation and next method

This rejects the tested raw-to-corrected Gaussian blend. It does not reject all local nose refinements: the blend has no learned input-dependent direction and only interpolates between two existing meshes. A credible next method should predict a smooth local 3D displacement from multi-view image evidence and scan-supervised residuals, with subject-disjoint selection and separate width, length, height, depth, nose-region and whole-face validation scores. The 11-person validation remains too small for a broad superiority claim.

## Artifacts

- Runner: `research/score_realdenseface_smooth_nasal_blend.py`
- Predictions: `research-data/realdenseface-smooth-nasal-blend-predictions.json`
- Held-out score: `research-data/realdenseface-smooth-nasal-blend-surface-score.json`
- Meshes: `research-data/realdenseface-smooth-nasal-blend-meshes/subject-*.ply`
- Shared paired scorer: `research/score_realdenseface_shape_correction_surface.py`
