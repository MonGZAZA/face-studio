# W123 protocol: closed-loop yaw-gap capture guidance

## Question and hypothesis

Can a sequential, image-only capture guide that asks for a view beyond the largest currently observed 2D face-yaw gap reduce final camera-azimuth blind-sector size versus W92's fixed yaw-quantile selector? The hypothesis is that prompting for the largest uncovered yaw interval yields more useful incremental views than selecting five quantiles all at once.

## Data and boundary

Use only the already staged 13-subject RealDenseFace-Ava256 validation slice and its synchronized registered frames. Run FaceLandmarker on the RGBs. This is a fixed multi-camera simulation of a capture sequence, not handheld-video evidence, and its registered FLAME targets are not physical scans. Do not open RDF-11 or any established external scan cohort. No production code or model weights change.

## Frozen image-only policy

For each frame with at least five detected views:

1. Select the detected view with yaw nearest zero as the frontal anchor; ties use RGB SHA-256.
2. Until five distinct views are selected, find the largest interval between adjacent selected yaw values, including the two outer intervals to the minimum and maximum yaw available among detected candidates. Request the midpoint of that interval and choose the unused detected view nearest that target yaw; ties use RGB SHA-256.
3. Use only 2D landmark yaw and RGB hashes for selection. Do not read camera IDs, calibration, registered geometry, or subject identity to choose views.

This models a guide that observes each accepted view and recommends the next yaw target. It does not claim to model motion, timing, user compliance, or a phone's live camera stream.

## Comparators and evaluation

Compare the frozen guide with W92's five yaw-quantile selector and ten fixed-seed random five-view draws. After all selections are frozen, join calibration and compute the largest circular azimuth gap for prefixes of 2, 3, 4, and 5 views. Primary endpoint: five-view guided minus yaw-quantile gap in degrees (negative favors the guide). Secondary endpoints: guided minus quantile gap at each prefix and both policies versus the random-draw mean. Report frame and subject support, paired subject-cluster bootstrap 95% CIs from 10,000 resamples, all 13 subject means, and any failed/missing detections.

## Gates and interpretation

Require at least 90% of registered frames to have five detected views. If the gate fails, report support only and do not interpret selector efficacy. A negative primary CI supports only a lower blind-sector angle in this fixed synchronized rig. It is not evidence of better reconstructed surfaces or a production capture improvement. No policy promotion is allowed from this experiment.

## Compute and provenance

Run inference and bootstrap only on the Colab Pro NVIDIA L4 through `research/colab_bridge.py`. Collect result and progress JSON. Record code/data hashes, worker GPU, runtime, and bridge exit code in the report and campaign state.
