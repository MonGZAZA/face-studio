# W156 protocol: landmark-pose canonicalization of five-view DAViD normals

## Question

For exactly five distinct RDF-232 development RGB photographs, does rotating per-image DAViD normal samples into Face Studio's canonical face frame with the per-view rotations estimated from RGB landmarks reduce cross-view angular disagreement compared with camera-frame normals and a within-subject shuffled-rotation control?

## Frozen method

- Use one fixed deterministic image-only five-view set per subject: estimate face yaw from MediaPipe landmarks, choose five unique photographs nearest evenly spaced yaw quantiles, and break ties by source-image SHA-256. Require at least five successful detections and report support. Do not pass camera IDs or extrinsics to the selector or fusion.
- Predict DAViD Base normals independently for each selected image using its official 512×512 BGR float32 `[0,1]` preprocessing.
- Feed normalized MediaPipe landmarks (the `ViewObservation` API contract) for those five images to Face Studio `fuseShape`. Use only the resulting landmark-derived `alignments[].sim.R`; no camera metadata enters.
- At the 468 corresponding landmark pixels, sample the predicted normal vectors. The DAViD model card specifies tensor shape and input format but does not document channel-axis convention. For this exploratory test, freeze the explicit assumption that channels are x-right/y-down/z-toward and convert to Face Studio's x-right/y-up/z-away observation coordinates with `diag(1,-1,-1)`. Compare (a) unrotated converted camera-frame vectors, (b) vectors mapped by the corresponding canonical-to-camera rotation's transpose, and (c) a deterministic within-subject permutation of those rotations. Restrict each pair to landmarks with positive per-view visibility weights and valid in-image normal samples.
- Primary endpoint: subject-mean pairwise angular disagreement (degrees), canonicalized minus shuffled-rotation control. Secondary: canonicalized minus raw camera-frame disagreement. Use 10,000 paired subject bootstrap resamples; require at least 90% subject support with all five images detected and valid.

## Hypothesis and failure conditions

The landmark-derived rotations reduce cross-view angular disagreement versus both controls, with the primary paired 95% CI upper bound below zero. A pass is conditional on the stated, currently undocumented DAViD axis convention and cannot establish normal accuracy. The orientation hypothesis fails if the interval crosses zero, the visibility/support gate fails, or the shuffled control performs as well as the matching rotations. Any follow-up scan-scored test must independently verify axis convention before use.

## Scope boundary

This is a normal-frame consistency test, not a reconstruction-accuracy test. No scan coordinates, fitted targets, camera extrinsics, RDF-11, or external cohorts are used. Even a pass only permits a separately preregistered scan-scored development experiment. Model bytes remain on Colab ephemeral disk; collect metrics and protocol artifacts only.
