# W153 protocol: submodular five-view yaw coverage

## Question and hypothesis

Does a greedy monotone submodular facility-location selector over image-only 2D yaw estimates reduce the five-view camera-azimuth blind sector compared with W92's fixed yaw quantiles, W123's sequential largest-gap policy, and random selection?

The falsifiable hypothesis is that facility-location's diminishing-return coverage objective yields a smaller mean maximum circular azimuth gap than W92's quantile selector on the previously frozen RealDenseFace-Ava256 validation slice. This is a selector-coverage study only; it does not claim better reconstruction accuracy or phone-capture performance.

## Frozen selector

For each synchronized frame, run the existing MediaPipe FaceLandmarker on RGB images and compute the same clipped 2D yaw proxy used by W92/W123. Define the facility-location objective for selected set `S` over all detected candidates `C` as:

`F(S) = sum(i in C) q_i * max(j in S) exp(-abs(yaw_i - yaw_j) / 20 degrees)`, where `q_i` is the per-frame log-Laplacian sharpness rank linearly mapped from the 5th–95th percentile range into `[0.5, 1.0]`.

Starting from the empty set, greedily add the candidate with the largest marginal gain until five distinct images are selected. The 20-degree kernel scale is fixed before evaluation. Resolve ties by RGB SHA-256. Camera IDs, camera extrinsics, registered geometry, frame targets, and subject identity are excluded from selection.

## Comparators and evaluation

Compare the frozen facility-location selector with (1) W92's fixed 5/27.5/50/72.5/95 yaw quantiles, (2) W123's frontal-anchor then largest-uncovered-yaw-interval policy, and (3) ten without-replacement random five-view draws with fixed seeds 20261530–20261539. Only after choices are frozen, join the registered frame pose and camera extrinsics and calculate the largest circular azimuth gap for prefixes K=2,3,4,5.

Primary estimand: per-subject average five-view gap, facility-location minus W92 quantile. Report paired subject-cluster bootstrap 95% CIs with 10,000 resamples over 13 identities. Also report all K-prefix contrasts against quantile, W123, and random mean. Gate input support at 90% of 777 registered frames with at least five detections. Require at least five distinct selected images per scored frame and finite angles.

## Decision rule and boundaries

Evidence supports the selector only on this fixed synchronized multi-camera, fitted-FLAME dataset if the primary CI's upper bound is below zero and the selector beats the random mean. Comparisons to W123 and the prefix family are exploratory. No model fitting, threshold tuning, scan-surface accuracy claim, production promotion, or inference from the fitted FLAME surface as physical truth is allowed. A failed or inconclusive interval is reported as such.

## Compute and reproducibility

Run on Colab Pro NVIDIA L4 through `research/colab_bridge.py`, one job, 600-second timeout, with the result and progress JSON collected. Use the already staged 13 RealDenseFace subject TARs and existing face-landmarker asset; do not download or copy dataset payloads. Keep the RDF-11 and established external physical-scan cohorts closed.
