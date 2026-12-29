# W154 protocol: geometry-linked quality-weighted five-frame selection

## Question and hypothesis

Does the frozen W153 quality-weighted facility-location selector improve exact registered 5,023-vertex scan-surface reconstruction error over W70's uniform five-frame selection on RDF-232 development subjects when both use the same Face Studio fusion path?

The selector is fixed from W153: per-subject frame candidate yaw from MediaPipe, Laplacian sharpness rank mapped to `[0.5,1.0]`, similarity `exp(-abs(yaw_i-yaw_j)/20 degrees)`, greedy weighted facility-location, and RGB-hash tie breaking. No parameter is fitted or selected on RDF-232 outcomes.

## Data and selection boundary

Use the existing 232-subject RDF-232 30-slot synthetic fixed-photo sweep, geometric cache, and exact scan cache already staged for W70. Reuse the W70 transforms, detector, FusionShape path, topology guard, and metric implementations. The new candidate set is the 30 detected RGB-derived slots; selection sees only RGB-derived yaw, face-region sharpness, and deterministic hashes. Camera IDs, scan coordinates, target meshes, and metrics are evaluator-only.

Compare quality-weighted facility-location with W70 uniform time-quantile selection. Add a falsification arm that permutes quality weights within subject using a frozen deterministic seed, then runs the identical facility selector; yaw candidates and the five-view count remain fixed. The primary selector must beat both uniform and this shuffled-quality null on scan RMS. Retain W70 local-consensus and count-matched nonlocal arms as secondary context controls, using the same source rows for their baseline references. Do not inspect or tune on W153's 13-subject RealDenseFace validation outcomes for this development test.

## Endpoints and gates

Primary: paired subject mean candidate-minus-uniform exact continuous scan RMS over the registered 5,023-vertex/triangle target. Report 10,000 paired subject-bootstrap 95% CIs. Guardrails: whole-face and nose RMSE (noninferiority margin +0.05 mm), `refRatio` and `baryRef` APE separately, predicted `tgtRatio`, finite output, and exactly zero retained triangle flips. Report all 232 subjects and view/trajectory support. Include W70's uniform, local, and nonlocal results with consistent scorer provenance. Score the facility selector and shuffled-quality null through the same scorer. Candidate support is detected slots divided by 232×30.

A positive result requires facility-minus-uniform and facility-minus-shuffled-quality scan CI upper bounds below zero; whole/nose guardrails within +0.05 mm; no clear regression in either ratio endpoint; zero retained flips across all 1,160 meshes; and at least 90% candidate-slot detection support. This is a development-only synthetic fixed-photo stress result, not handheld video evidence. No production changes or external cohort access.

## Execution

Run all image detection, fusion, topology, scan scoring, and bootstrap work on Colab Pro NVIDIA L4 through `research/colab_bridge.py`. Use only existing staged data and assets; do not download data. Collect result and progress JSON. Preserve the exact W153 selector implementation and report any implementation deviation before interpreting outcomes.
