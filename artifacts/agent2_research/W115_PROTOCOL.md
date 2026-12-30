# W115 — Face Anything multi-view depth vs independent-view and shuffled-identity controls

## Research basis and scope

Face Anything predicts depth and canonical face coordinates jointly and reports metric depth RMSE/AbsRel in its paper. Its released five-image L4 forward pass was feasible in W108, while W114's one-identity HSRD pilot showed large absolute depth bias and inconsistent gains from joint context. W115 asks whether the joint five-view path improves direct metric depth accuracy over the same model run independently per view on a frozen, identity-disjoint subset of HSRD. The paper's NeRSemble/Ava-256 evidence does not answer this physical-scan transfer question. Holo360D was also found in the current literature scout, but it is a panoramic scene dataset with non-commercial terms rather than a face-surface cohort, so it is not staged.

## Frozen identity and pose selection

- Exclude identity `HSR0040` from this follow-up because it was used for the W108/W113/W114 single-identity pilot. No result from that identity enters W115 statistics.
- For each of the other nine HSRD identities, choose one pose deterministically: among its records with `pose_type == "Standing"`, select the lexicographically smallest `pose_id`. Do not choose by reconstruction results, scan geometry, or camera calibration.
- From that pose's 112 RGB JPEGs, run MediaPipe Pose on RGB only. Keep detections satisfying the frozen W107 gates (`abs(yawProxy) <= 2`, nose visibility >= .2, eye visibility >= .12, head box >= 120 px); select five nearest to evenly spaced yaw-proxy quantiles with head-box area as the fixed tie-break. Build crops and foreground masks from RGB only. Do not read XMP until all five inputs and their hashes are fixed.
- The dataset card states CC BY 4.0. Every `pose_meta.json` also carries a `license: Commercial` metadata field; record this discrepancy and do not redistribute imagery or meshes. This remains internal research.

## Arms and endpoints

1. **Independent-view baseline:** released Face Anything weights, each of the five RGB crops run one at a time (`per_frame=True`, `monocular=True`).
2. **Joint five-view candidate:** same checkpoint, exact five crops and masks, one joint forward pass (`per_frame=False`, predicted poses retained).
3. **Identity-shuffled support null:** keep the target identity's first selected crop as the anchor and replace the other four views with the same selected-view slots from the next identity in sorted ID order. Score only the target anchor against its own scan. This tests whether inconsistent cross-identity support can spuriously help.

Primary endpoint: per-identity pooled pixel depth RMSE in metres over the five selected crops, using the paired LOD2 scan rasterized into the crop with the exact/locked RealityCapture XMP pose, intrinsics, and stated lens-distortion model **only in the evaluator**. For Brown3, use the first three `DistortionCoeficients` as radial k1/k2/k3 and verify the remaining three entries are zero. Secondary endpoints: AbsRel and signed bias. Use no fitted scale, translation, threshold, or calibration on HSRD. Bootstrap paired subject-level differences with 10,000 resamples and a fixed seed; report all nine subject values and 95% percentile CIs. The identity-shuffled null is summarized on the anchor view against the independent-view anchor.

## Integrity gates and limits

- Verify exactly five RGB crop hashes per identity and no XMP/calibration/scan payload reaches any Face Anything inference call.
- Interpret the frozen manifest's `sourceResolution` as `[width, height]` when forming evaluator intrinsics. Confirm scan raster support independently against the frozen W115 manifests before computing cohort metrics.
- Verify one paired photo archive and LOD2 scan exist for each identity/pose; source archives, model weights, and intermediate images stay on Colab scratch. Collect compact JSON only.
- Report scan raster support and evaluate only pixels with finite target depth, Face Anything validity, and the RGB-derived crop mask. Do not repair low support after seeing results.
- HSRD LOD2 is a 5,002-vertex/9,996-face body mesh, not Face Studio's 5,023-point face target. This is a separate metric-depth study, not a direct CGF leaderboard row. No triangle-flip claim applies to depth output. No HSRD-based tuning or production promotion is allowed.
- The W114 pilot already showed a large scale/depth bias on the excluded identity. W115 is confirmatory only for the other nine identities; it will not fit or apply a correction.

## Literature links

[Face Anything paper](https://arxiv.org/abs/2604.19702), [HSRD-100 card/article](https://huggingface.co/blog/IvoDRL/hsrd-100), [RealityScan XMP coordinate-system help](https://www.rshelp.capturingreality.com/en-US/tools/xmpalign.htm), [RealityScan distortion models](https://www.rshelp.capturingreality.com/en-US/appbasics/settings_distortion_models.htm).
