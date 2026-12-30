# W157 — official DAViD normal-axis contract audit

## Finding

The official Microsoft sources inspected do **not** establish a unique normal coordinate transform for Face Studio. The [surface-normal model card](https://github.com/microsoft/DAViD/blob/main/model_cards/surface_normal_model.md) documents BGR float32 `[0,1]` input, output shape `(1,3,512,512)`, and evaluation datasets/metrics, but does not define positive X/Y/Z, handedness, or front-facing sign. The official [`SurfaceNormalEstimator`](https://github.com/microsoft/DAViD/blob/main/runtime/surface_normal_estimator.py) transposes and normalizes the three output channels, then composites them to the source image; it does not relabel or transform the axes. The shared official [`PixelwiseEstimator`](https://github.com/microsoft/DAViD/blob/main/runtime/pixelwise_estimator.py) likewise runs and returns the channels without coordinate conversion.

## Decision

W157 fails the contract gate. W156's `diag(1,-1,-1)` conversion remains an exploratory assumption. Its negative consistency result must not be explained away by trying alternate sign/permutation mappings on the same RDF-232 subjects. Do not use DAViD normals in reconstruction or start scan scoring until an independent source or ground-truth contract establishes the mapping.

## Next action

Scout a different normal/depth teacher whose released documentation explicitly states its camera-frame convention and whose model/license can be used in the current research context. Keep payloads on Colab and audit model bytes before any evaluation.
