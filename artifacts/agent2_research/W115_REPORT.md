# W115 — Face Anything metric depth on nine held-out HSRD identities

## Question

Does Face Anything's joint five-view depth path improve direct metric depth over the same released model run independently on each view? Does replacing four support views with another identity produce an apparent gain? W115 was fixed before evaluation. HSR0040, used in W108 and W114, was excluded from all confirmatory statistics.

## Cohort and frozen inputs

For each of the other nine HSRD identities, W115 chose the lexicographically first `pose_id` whose public metadata says `pose_type == Standing`. The identities and poses were HSR0015/009, HSR0023/046, HSR0027/004, HSR0028/016, HSR0042/003, HSR0081/010, HSR0102/019, HSR0112/007, and HSR0161/007.

Each selected pose supplies 112 RGB camera images. The W107 MediaPipe Pose image-only gates were applied (`abs(yawProxy) <= 2`, nose visibility >= 0.2, eye visibility >= 0.12, and head-box dimension >= 120 px). Five distinct views were selected by the same evenly spaced min-to-max yaw-proxy slots and nearest-yaw/larger-box tie-break used in W107. The five RGB crop hashes were frozen before any XMP member was read. Model inference received only those crops and RGB-derived masks. Same-camera XMP and LOD2 mesh data were opened later by the evaluator only.

All nine identities had a paired photo archive and LOD2 scan in the W109 audit. Each prepared LOD2 mesh had about 5,000 vertices and 10,000 faces. The HSRD card says CC BY 4.0 while all nine selected `pose_meta.json` files say `license: Commercial`; this unresolved metadata conflict is recorded. No imagery, meshes, checkpoint, or large model payload was copied back to Windows.

## Arms and score

1. **Independent:** five separate monocular, per-frame predictions from the released Face Anything checkpoint.
2. **Joint:** one five-view prediction with the released joint path.
3. **Shuffled-support control:** target view 0 plus views 1–4 from the next identity in sorted order; score the target anchor against its own scan.

The primary score is each identity's pooled-pixel depth RMSE in metres against a scan-depth raster made with that camera's locked RealityCapture XMP. XMP and scan are evaluator-only; no scale, translation, mask threshold, or calibration was fit to HSRD. AbsRel and signed depth bias are secondary measures. Paired differences use 10,000 identity resamples and a fixed seed.

## Results

| Identity / pose | Supported views | Joint RMSE m | Independent RMSE m | Joint AbsRel | Independent AbsRel | Joint minus independent RMSE m |
|---|---:|---:|---:|---:|---:|---:|
| HSR0015 / 009 | 5/5 | 1.4325 | 1.2519 | 0.6271 | 0.5488 | +0.1806 |
| HSR0023 / 046 | 5/5 | 1.2274 | 1.1351 | 0.5701 | 0.5173 | +0.0923 |
| HSR0027 / 004 | 4/5 | 1.2422 | 1.1550 | 0.5647 | 0.5327 | +0.0872 |
| HSR0028 / 016 | 5/5 | 1.2164 | 1.2230 | 0.5444 | 0.5470 | -0.0065 |
| HSR0042 / 003 | 5/5 | 1.4199 | 1.3713 | 0.5968 | 0.5760 | +0.0485 |
| HSR0081 / 010 | 5/5 | 1.5174 | 1.4444 | 0.6182 | 0.5879 | +0.0730 |
| HSR0102 / 019 | 2/5 | 1.4166 | 1.3589 | 0.5963 | 0.5771 | +0.0577 |
| HSR0112 / 007 | 3/5 | 1.4536 | 1.2987 | 0.6331 | 0.5650 | +0.1549 |
| HSR0161 / 007 | 1/5 | 0.6405 | 0.6185 | 0.3967 | 0.3829 | +0.0220 |

The final evaluator applies the XMP Brown3 radial distortion to scan projections. All 45 views declare `brown3`; the first three coefficients are k1/k2/k3 and the remaining three are zero. RGB inference and frozen inputs were unchanged. Joint inference had higher RMSE on 8/9 subjects. Mean paired joint-minus-independent RMSE was **+0.0788 m** (95% percentile CI **[+0.0429, +0.1158]**). Mean paired AbsRel difference was **+0.0347** (CI **[+0.0189, +0.0512]**). Mean signed depth bias was negative for both paths in every identity, consistent with underestimation. This is a cross-domain metric-depth result, not face-surface reconstruction accuracy.

The shuffled anchor minus independent anchor RMSE difference was +0.0376 m (n=7; 95% CI [-0.0485, +0.0979]); its AbsRel difference was +0.0216 (n=7; CI [-0.0193, +0.0531]). Two anchor views lacked scan support. The null is inconclusive and does not demonstrate a benefit from identity-consistent support.

W116 confirmed zero scan-raster support in 10/45 frozen views. HSR0102 had 2/5 supported views, HSR0112 3/5, and HSR0161 1/5; no view was replaced. The other six identities had 4/5 or 5/5 support. In each zero-support view, mesh vertices projected into the original source frame but none fell inside the frozen crop. The per-identity endpoint therefore uses uneven view support, and HSR0161's score is based on one view only. This materially limits the cohort result; see [`W116_REPORT.md`](W116_REPORT.md).

## Execution and boundaries

The final evaluation ran on a Google Colab Pro NVIDIA L4 (22.03 GiB reported VRAM), using the 15,458,082,007-byte Face Anything checkpoint (SHA-256 `b563aec09dc8401d8270ed41c89e69e4c765f3806255607cae420af6d80efb1a`, CC BY-NC 4.0). Peak allocated/reserved VRAM was 9.15/13.03 GiB. The released checkpoint remains research-only. Earlier evaluator passes caught an XMP `Position` attribute variant and a source-resolution order bug; W122 then showed that omitting Brown3 changed raster support in 33/45 views. The evaluator now parses both XMP pose forms, uses `[width, height]`, and applies Brown3 only to evaluator scan projection. The authoritative run is `20261229_012142_agent2_w115_faceanything_hsrd9_eval_retry4_brown3`, exit 0. Earlier W115 scores are superseded. W116 support counts are being rerun with Brown3.

This is **not** the project's 5,023-point CGF scan RMS, does not enter the CGF leaderboard, and did not inspect triangle flips. It provides no production recommendation. HSRD was not used to fit or tune a correction. The cited model paper's metric-depth results on NeRSemble and Ava-256 do not establish transfer accuracy on these HSRD scans. [Face Anything paper](https://arxiv.org/abs/2604.19702); [HSRD-100 dataset card/article](https://huggingface.co/blog/IvoDRL/hsrd-100); [RealityScan XMP alignment documentation](https://www.rshelp.capturingreality.com/en-US/tools/xmpalign.htm).

## Evidence

- Protocol: [`W115_PROTOCOL.md`](W115_PROTOCOL.md).
- Preparation summary: [`agent2_w115_prepare_hsrd9_result.json`](../agent2_colab_explorer/agent2_w115_prepare_hsrd9_result.json).
- Evaluation results, per-subject/per-view metrics, bootstrap CIs, hashes, and VRAM: [`agent2_w115_faceanything_hsrd9_eval_result.json`](../agent2_colab_explorer/agent2_w115_faceanything_hsrd9_eval_result.json).
- Colab preparation job `20261229_002046_agent2_w115_prepare_hsrd9`, exit 0.
- Authoritative Brown3 Colab evaluation job `20261229_012142_agent2_w115_faceanything_hsrd9_eval_retry4_brown3`, exit 0.
- Earlier runs omitted Brown3 and are superseded. Earlier retry1 also had a width/height order bug; the first attempt stopped on XMP attribute formatting.

## Next research action

Brown3 correction is complete for W115–W117. Next, rerun the W118–W121 scan-side diagnostic geometry with Brown3 while keeping RGB detections and all frozen W115 inputs unchanged. Keep all metrics separate from the CGF 5,023-point benchmark.
