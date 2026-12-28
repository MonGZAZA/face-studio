# W84 protocol — repeated random distinct-source selector sensitivity

## Question

Does the W83 scan-RMS advantage for one random distinct-source draw over yaw-quantile selection persist across independently seeded random draws? W83's single random set per subject does not quantify selector seed variability. Recent view-selection work treats quality and coverage as complementary signals, but those results are not face-specific validation and do not provide camera calibration for this benchmark. W84 therefore measures the selector null directly on the existing RDF-232 archive. Related work includes [Active View Selector](https://arxiv.org/abs/2506.19844), which uses cross-view image-quality assessment for general 3D reconstruction, and [QCS-VGGT](https://www.mdpi.com/2079-9292/15/23/5727), which frames image choice around quality and coverage; neither establishes a face-specific result for this uncalibrated setting.

## Design

- Keep the same 232 subjects, fixed-photo trajectory, MediaPipe detector, cleanest-per-source representative, fusion, target scans, and exact surface scorer.
- Keep the W83 yaw-quantile raw arm. Create five random arms with per-subject seeds `SEED + subject*211 + draw*7919`, draws 0 through 4; sample five source IDs without replacement after one clean representative per source. Do not use scan targets, source IDs, or calibration as reconstruction inputs.
- Report yaw minus each random draw, yaw minus the per-subject mean across five random draws, all five arm absolute metrics, selector source IDs/yaws, within-subject seed spread, and paired subject-bootstrap 95% CIs (10,000 resamples).
- Check five unique source photos in every random arm and zero retained triangle flips for every mesh. This is a seed-sensitivity characterization, not a model-promotion gate. A repeated selector effect must be confirmed on locked RDF-11 and external cohorts before any model claim.

## Compute and boundary

Colab Pro NVIDIA L4 via `research/colab_bridge.py`; GPU, detector, fusion, scan scoring and bootstrap run remotely. Synthetic fixed-photo trajectory replay only; no real phone capture inference and no production edits.
