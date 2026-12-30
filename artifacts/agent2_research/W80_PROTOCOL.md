# W80 protocol: flip-equivariant landmark TTA

## Question

Can one horizontal-flipped FaceLandmarker pass per selected RGB view improve five-view geometry while preserving ratios and mesh topology?

## Preflight gate

Before the full sweep, derive a single 468-index mirror permutation and require a bijection, exact involution, and exact preservation of all 898 triangles. The initial permutation was derived from the mean RDF-232 face template. A follow-up L4 audit against MediaPipe's canonical face OBJ confirmed it is exactly identical to the canonical permutation (468 vertices, 898 triangles, zero differing indices). If any check had failed, flip TTA would have been invalid; x-coordinate inversion alone is not a semantic remap.

## Evaluation

- Keep the existing RDF-232 subject-disjoint development cohort and fixed-photo 30-frame resampling.
- Use exactly the same five selected uncalibrated RGB views for raw and flip-TTA arms.
- For each selected view, run the original and horizontal-flipped detector. Undo image-space x reflection, remap indices with the verified involution, and average the two 468-point outputs.
- Compare raw, existing W77 local correction, count-matched nonlocal correction, flip-TTA, and subject-deranged flip-TTA residual control.
- Score whole-face and nose vertex errors, exact registered 5,023-triangle surface RMS, and `refRatio`, `baryRef`, and `tgtRatio` separately.
- Use 10,000 paired subject bootstrap resamples and report 95% confidence intervals. Record detector coverage and zero triangle flips for every evaluated mesh.

## Promotion gate

Require at least 95% selected-view flip detection coverage; scan improvement against raw, nonlocal, and shuffled controls with paired 95% CIs below zero; whole-face and nose noninferiority upper bounds no greater than +0.05 mm; no ratio regression; and zero triangle flips. Failure means no promotion and no production edits.

## Execution boundary

All detector, rendering, topology, and bootstrap work runs through `research/colab_bridge.py` on the NVIDIA L4. No production files are modified.

## Result

Completed on the NVIDIA L4, job `20261228_173801_agent2_w80_flip_equivariant_landmark_tta` (exit 0; 517.17 s script runtime). Flip inference succeeded on 1,147/1,160 selected frames (98.88%). Across 232 RDF subjects and 10,000 paired subject-bootstrap resamples, flip TTA minus raw was −0.0340 mm whole-face (95% CI [−0.0953,+0.0256]), −0.0707 mm nose ([−0.1441,+0.0022]), and −0.0549 mm exact scan RMS ([−0.1508,+0.0394]). The scan interval includes zero. Flip TTA was worse than the count-matched nonlocal control by +0.9269 mm scan RMS ([+0.7150,+1.1441]) and worse than the shuffled residual null by +0.0829 mm ([−0.0486,+0.2223]). `refRatio` and `baryRef` APE differences versus raw were +0.0842 pp (CI [−0.1794,+0.3330]) and −0.0788 pp ([−0.3220,+0.1547]). The topology guard retained zero flips over all 2,320 meshes. Gate failed on scan gain; no promotion. Synthetic fixed-photo trajectory replay only, not real phone video.

Canonical audit job `20261228_174909_agent2_w80_canonical_mirror_audit` (exit 0) parsed the official [MediaPipe canonical face model](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj), verified 468 vertices/898 triangles, and found the exact same permutation as W80's RDF-mean-derived map. Result: [`agent2_w80_canonical_mirror_audit_result.json`](../agent2_colab_explorer/agent2_w80_canonical_mirror_audit_result.json). Main result: [`agent2_w80_flip_equivariant_landmark_tta_result.json`](../agent2_colab_explorer/agent2_w80_flip_equivariant_landmark_tta_result.json).
