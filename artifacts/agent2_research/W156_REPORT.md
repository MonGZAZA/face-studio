# W156 — DAViD normal pose consistency result

## Result

The five-view consistency test completed on all 232 RDF-232 development identities on Colab Pro NVIDIA L4. Each identity had five detected, distinct source photographs; every selected view supplied all 468 sampled landmark normals. The Face Studio fusion call used normalized MediaPipe landmarks with original image dimensions.

Under the preregistered exploratory axis assumption (DAViD x-right/y-down/z-toward, converted to Face Studio x-right/y-up/z-away by `diag(1,-1,-1)`), the result was opposite the hypothesis:

- Raw camera-frame mean pairwise disagreement: **40.448°**.
- Landmark-pose canonicalized: **68.327°**.
- Deterministically shuffled-rotation control: **59.171°**.
- Canonicalized minus shuffled: **+9.155°**, paired subject bootstrap 95% CI **[+8.512°, +9.790°]**.
- Canonicalized minus raw: **+27.879°**, paired subject bootstrap 95% CI **[+27.309°, +28.443°]**.

Both 10,000-resample intervals indicate greater disagreement after applying the tested rotation mapping. W156 therefore **fails** under the declared convention. No scan target or locked/external cohort was accessed, and this is not a reconstruction-accuracy result.

## Interpretation limit

Microsoft's DAViD model card specifies BGR float32 `[0,1]` input and a `(1,3,512,512)` output, but does not document the output normal channel axes. The transform used here is an explicit assumption, not a verified compatibility contract. The negative result means the current DAViD-to-Face-Studio rotation path must not be used. It does not show whether the cause is an incorrect axis convention, another frame mismatch, or genuinely unhelpful normals. Do not post-hoc search sign/axis choices on these same 232 subjects and present the selected mapping as validation.

## Runtime and storage

- Job: `20261229_063955_agent2_w156_david_pose_canonical_normal_consistency`; exit 0; **171.23 seconds** bridge time, **153.405 seconds** runner time.
- Runtime: ONNX Runtime GPU 1.30.0; CUDA provider active with CPU fallback listed; NVIDIA L4, 22.03 GiB.
- DAViD Base stayed in Colab's ephemeral workspace. The collected local artifact is the 177 KB metrics JSON; no model or image payload was copied to the Windows repo.

## Next research step

Do a source-level DAViD output-coordinate audit using the official estimator and visualization code, then design a convention check independent of this RDF-232 outcome. Any future scan-scored evaluation requires that convention to be established first and must be separately preregistered.

## Evidence

- Protocol and axis assumption: [`W156_PROTOCOL.md`](W156_PROTOCOL.md)
- Per-subject results and bootstrap intervals: [`agent2_w156_david_pose_canonical_normal_consistency.json`](../agent2_colab_explorer/agent2_w156_david_pose_canonical_normal_consistency.json)
- Runner: [`agent2_w156_david_pose_canonical_normal_consistency.py`](../../research/agent2_w156_david_pose_canonical_normal_consistency.py)
