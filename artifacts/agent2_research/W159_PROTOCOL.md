# W159 protocol: Pixel3DMM FLAME-frame five-view consistency

## Question

On exactly five distinct RDF-232 RGB source photos per development subject, do Pixel3DMM normals documented in FLAME coordinates show lower landmark-matched cross-view angular disagreement than a within-subject spatial-correspondence null and the prior DAViD exploratory outputs?

## Frozen input and preprocessing

- Recreate W156's deterministic image-only selection: five detected distinct photos nearest evenly spaced yaw quantiles, SHA-256 tie-break; no camera metadata or scan data.
- Detect 468 MediaPipe landmarks on each original RGB. For Pixel3DMM input, center a square crop on the 468-point bounding-box center, with side length `1.8 × max(bbox width, bbox height)`. Extend beyond image borders with replicated pixels and resize to 512×512 RGB float32 `[0,1]`. This is a Face Studio crop adaptation, **not** the project's MICA/parser preprocessing; report that limitation.
- Run Pixel3DMM independently per image with the frozen checkpoint SHA from W158 and the official horizontal-flip TTA (unflip spatially and negate the first normal channel). L2-normalize output vectors before sampling. Do not apply Face Studio `sim.R`: the project documents Pixel3DMM normal predictions in FLAME coordinates.
- Sample each normal map at that image's 468 MediaPipe landmark pixels mapped through the frozen crop transform. No scan, depth, camera ID, or extrinsics enter inference, crop, selection, or scoring.

## Endpoints and controls

- Primary: each subject's mean pairwise angular disagreement across the five matched landmark-index normal sets, compared with the same five outputs after independently permuting landmark indices in each view using a deterministic within-subject seed.
- Secondary: subject-paired Pixel3DMM matched disagreement minus W156 DAViD raw and assumed-canonical disagreement on the exact same selected photo IDs.
- Use 10,000 paired subject bootstrap resamples and 95% percentile intervals. Require five successful unique photos and all 468 finite normal samples for at least 90% of subjects; report exact support.
- Report per-subject and aggregate normal-vector dispersion so a constant-output collapse cannot pass merely by having low matched disagreement. Define within-view dispersion as the RMS angular deviation of the 468 unit normals from that view's normalized mean direction; require the mean across all views/subjects to exceed **5 degrees**.

## Gate and scope

Consistency gate passes only if matched-minus-spatial-null and matched-minus-W156-assumed-canonical 95% CI upper bounds are both below zero, with support ≥90% and non-collapsed predicted direction dispersion. A pass only permits a separate, scan-scored development preregistration. No RDF-11, external cohort, scan targets, triangle-flip claim, production integration, or accuracy claim in W159.
