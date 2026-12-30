# W116 — Frozen-view HSRD projection and raster support audit

## Question and method

W116 investigated why some W115 views had no scan-depth pixels. It audited the same 45 frozen view records, verified each crop/mask/XMP hash against its preparation manifest, and used the locked XMP plus paired LOD2 mesh only in an evaluator-side projection. It did not run Face Anything or alter any crop, mask, camera, or view selection. Source dimensions were interpreted in manifest order `[width, height]`. The authoritative rerun applies the Brown3 radial coefficients stored in XMP, matching corrected W115.

For each view it counted positive-depth mesh vertices, vertices inside the original source image, vertices inside the frozen crop, crop vertices falling in the RGB-derived mask, z-buffered scan pixels, and scan pixels overlapping the RGB mask.

## Results

There was **zero scan-raster support in 10/45 views** under Brown3, the same count as the earlier zero-distortion audit. In every zero-support view, hundreds to thousands of mesh vertices projected inside the original camera frame, but **zero vertices fell inside the frozen head crop**. The RGB mask did not cause the zero support. The audit alone cannot determine whether the RGB crop center is inaccurate or the scan/camera registration is inconsistent for those points.

| Identity / pose | Views with scan support |
|---|---:|
| HSR0015 / 009 | 5/5 |
| HSR0023 / 046 | 5/5 |
| HSR0027 / 004 | 4/5 |
| HSR0028 / 016 | 5/5 |
| HSR0042 / 003 | 5/5 |
| HSR0081 / 010 | 5/5 |
| HSR0102 / 019 | 2/5 |
| HSR0112 / 007 | 3/5 |
| HSR0161 / 007 | 1/5 |

The three unsupported HSR0112 views are slots 0 (`B09`), 2 (`D05`), and 4 (`D03`). Its shuffled-anchor control therefore has zero score pixels. HSR0102 also has only two supported views, and HSR0161 only one. W115 retained the frozen view set and pooled only pixels that passed its fixed evaluator mask. The identity bootstrap treats each subject equally, but the per-subject point estimates use uneven numbers of supported views; read the W115 result with this limitation.

Across all views, the positive-depth vertex fraction was 1.0; the number projected into the source frame ranged from 868 to 4,999; frozen-crop vertex count ranged from 0 to 1,642; scan raster support ranged from 0 to 254,016 pixels. Where raster pixels existed, their RGB-mask overlap fraction ranged from 0 to 1. These wide ranges show that source-frame registration alone does not guarantee a usable face-crop target.

## W115 correction and interpretation

W122 later found that all 45 XMPs specify Brown3 and that omitting it changed raster pixel counts in 33 views. W116 was rerun with Brown3. The ten zero-support views and identity support counts in the table were unchanged. W115 was also rerun with Brown3 on the same frozen inputs; the authoritative mean joint-minus-independent RMSE is +0.0788 m (95% CI [+0.0429,+0.1158]), with joint worse on 8/9 identities. The shuffled-anchor result remains inconclusive (n=7; two anchor views lack raster support).

This does not repair or validate HSRD registration, does not justify replacing unsupported views, and is not the CGF 5,023-point metric. W116 is a support diagnostic only.

## Evidence

- Preregistered audit: [`W116_PROTOCOL.md`](W116_PROTOCOL.md).
- Per-view counts and hashes: [`agent2_w116_hsrd_registration_support_forensics_result.json`](../agent2_colab_explorer/agent2_w116_hsrd_registration_support_forensics_result.json).
- Corrected W115 values: [`agent2_w115_faceanything_hsrd9_eval_result.json`](../agent2_colab_explorer/agent2_w115_faceanything_hsrd9_eval_result.json).
- Brown3 Colab job `20261229_012931_agent2_w116_brown3_support_audit`, exit 0.
- Authoritative Brown3 W115 Colab job `20261229_012142_agent2_w115_faceanything_hsrd9_eval_retry4_brown3`, exit 0.
