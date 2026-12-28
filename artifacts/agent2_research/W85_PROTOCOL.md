# W85 protocol — image-only within-photo quality selection

## Hypothesis

The current per-source representative rule uses known synthetic sequence positions to penalize predesignated blur and eye-line frames. A real capture tool cannot use those positions. Replacing that rule with a quality score computed only from each RGB image and its detected face landmarks may preserve or improve reconstruction while selecting the same five source photos.

## Design

- Freeze the 232-subject yaw-quantile source-ID set from the existing selector. For each of those five source IDs, compare the current sequence-aware representative with an image-only representative chosen among that source's detected trajectory instances.
- Use the fixed score `robust_z(log(face-crop Laplacian variance)) + 0.5 * robust_z(mean left/right eye openness)`. The face crop is the detected 468-landmark box with 10% padding; eye openness is the mean of the left/right lid-gap-to-eye-width ratios. Robust z uses the within-subject median and `1.4826 * MAD` over detected trajectory instances, falling back to standard deviation if MAD is degenerate. Do not use trajectory index, injected-stress labels, subject ID, scan targets, or camera calibration in the score. The whole captured burst is available at selection time; frame time is audit-only.
- Run the same five-view fusion, target metrics, exact 5,023-surface RMS, 10,000 paired subject-bootstrap CIs, `refRatio`, `baryRef`, and `tgtRatio` reporting. Audit all selected source IDs and yaw values, selection-score components, and zero retained triangle flips.
- Compare the image-only frame representative with the sequence-aware representative while holding source-photo IDs constant. This isolates representative-frame quality from which five source photos were selected. Report score failure cases and missed detections; no production promotion without locked/external validation.

## Literature and boundary

General 3D view-selection work treats image quality and viewpoint coverage as complementary, and cross-view IQA has been proposed for general reconstruction ([QCS-VGGT](https://www.mdpi.com/2079-9292/15/23/5727), [Active View Selector](https://arxiv.org/abs/2506.19844)). W85 tests a narrower face-specific, uncalibrated within-photo quality question; those papers do not validate this score. The dataset remains synthetic fixed-photo trajectory replay, not real phone capture.

## Compute

All detector and mesh work runs on the Colab Pro NVIDIA L4 through `research/colab_bridge.py`. Code remains under `scripts/agent2_research/`, reports under `artifacts/agent2_research/`, and there are no production edits.
