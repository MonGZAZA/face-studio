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
| HSR0015 / 009 | 5/5 | 1.4425 | 1.2616 | 0.6284 | 0.5506 | +0.1809 |
| HSR0023 / 046 | 5/5 | 1.2857 | 1.1885 | 0.5895 | 0.5415 | +0.0972 |
| HSR0027 / 004 | 4/5 | 1.2423 | 1.1551 | 0.5647 | 0.5327 | +0.0872 |
| HSR0028 / 016 | 5/5 | 1.2277 | 1.2350 | 0.5462 | 0.5496 | -0.0074 |
| HSR0042 / 003 | 5/5 | 1.4176 | 1.3704 | 0.5961 | 0.5758 | +0.0472 |
| HSR0081 / 010 | 5/5 | 1.5159 | 1.4394 | 0.6210 | 0.5884 | +0.0765 |
| HSR0102 / 019 | 2/5 | 1.4168 | 1.3590 | 0.5963 | 0.5771 | +0.0578 |
| HSR0112 / 007 | 3/5 | 1.4536 | 1.2988 | 0.6331 | 0.5650 | +0.1549 |
| HSR0161 / 007 | 1/5 | 0.6405 | 0.6185 | 0.3967 | 0.3829 | +0.0220 |

Joint inference had higher RMSE on 8/9 subjects. Mean paired joint-minus-independent RMSE was **+0.0796 m** (95% percentile CI **[+0.0431, +0.1165]**). Mean paired AbsRel difference was **+0.0343** (CI **[+0.0187, +0.0506]**). Both intervals indicate worse joint depth on this cohort. Mean signed depth bias was negative for both paths in every identity, consistent with underestimation. This is a cross-domain metric-depth result, not face-surface reconstruction accuracy.

The shuffled anchor minus independent anchor RMSE difference was +0.0376 m (n=7; 95% CI [-0.0485, +0.0979]); its AbsRel difference was +0.0216 (n=7; CI [-0.0193, +0.0531]). Two anchor views lacked scan support. The null is inconclusive and does not demonstrate a benefit from identity-consistent support.

W116 confirmed zero scan-raster support in 10/45 frozen views. HSR0102 had 2/5 supported views, HSR0112 3/5, and HSR0161 1/5; no view was replaced. The other six identities had 4/5 or 5/5 support. In each zero-support view, mesh vertices projected into the original source frame but none fell inside the frozen crop. The per-identity endpoint therefore uses uneven view support, and HSR0161's score is based on one view only. This materially limits the cohort result; see [`W116_REPORT.md`](W116_REPORT.md).

## Execution and boundaries

The final evaluation ran on a Google Colab Pro NVIDIA L4 (22.03 GiB reported VRAM), using the 15,458,082,007-byte Face Anything checkpoint (SHA-256 `b563aec09dc8401d8270ed41c89e69e4c765f3806255607cae420af6d80efb1a`, CC BY-NC 4.0). Peak allocated/reserved VRAM was 9.15/13.02 GiB. The released checkpoint remains research-only. Initial evaluator passes caught an XMP `Position` attribute variant and a source-resolution order bug. The evaluator was corrected to parse both XMP forms and use manifest resolution as `[width, height]`; the same frozen inputs were rerun. Only retry2 is valid. W116 independently audited all view support.

This is **not** the project's 5,023-point CGF scan RMS, does not enter the CGF leaderboard, and did not inspect triangle flips. It provides no production recommendation. HSRD was not used to fit or tune a correction. The cited model paper's metric-depth results on NeRSemble and Ava-256 do not establish transfer accuracy on these HSRD scans. [Face Anything paper](https://arxiv.org/abs/2604.19702); [HSRD-100 dataset card/article](https://huggingface.co/blog/IvoDRL/hsrd-100); [RealityScan XMP alignment documentation](https://www.rshelp.capturingreality.com/en-US/tools/xmpalign.htm).

## Evidence

- Protocol: [`W115_PROTOCOL.md`](W115_PROTOCOL.md).
- Preparation summary: [`agent2_w115_prepare_hsrd9_result.json`](../agent2_colab_explorer/agent2_w115_prepare_hsrd9_result.json).
- Evaluation results, per-subject/per-view metrics, bootstrap CIs, hashes, and VRAM: [`agent2_w115_faceanything_hsrd9_eval_result.json`](../agent2_colab_explorer/agent2_w115_faceanything_hsrd9_eval_result.json).
- Colab preparation job `20261229_002046_agent2_w115_prepare_hsrd9`, exit 0.
- Corrected Colab evaluation job `20261229_004709_agent2_w115_faceanything_hsrd9_eval_retry2`, exit 0.
- Earlier retry1 completed with a width/height order bug; its JSON was overwritten and its metrics are invalid. Initial attempt `20261229_003128_agent2_w115_faceanything_hsrd9_eval` stopped on XMP attribute formatting.

## Next research action

W116 completed the evaluator-only audit. Next investigate the source of the 10 crop/mesh nonintersections without changing the frozen evaluation or selecting replacements. Keep all metrics separate from the CGF 5,023-point benchmark.
