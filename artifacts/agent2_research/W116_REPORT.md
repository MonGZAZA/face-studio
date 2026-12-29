# W116 — Frozen-view HSRD projection and raster support audit

## Question and method

W116 investigated why some W115 views had no scan-depth pixels. It audited the same 45 frozen view records, verified each crop/mask/XMP hash against its preparation manifest, and used the locked XMP plus paired LOD2 mesh only in an evaluator-side projection. It did not run Face Anything or alter any crop, mask, camera, or view selection. Source dimensions were interpreted in manifest order `[width, height]`.

For each view it counted positive-depth mesh vertices, vertices inside the original source image, vertices inside the frozen crop, crop vertices falling in the RGB-derived mask, z-buffered scan pixels, and scan pixels overlapping the RGB mask.

## Results

There was **zero scan-raster support in 10/45 views**. In every zero-support view, hundreds to thousands of mesh vertices projected inside the original camera frame, but **zero vertices fell inside the frozen head crop**. This localizes those gaps to the crop-to-registered-mesh intersection; the RGB mask did not cause the zero support. The audit alone cannot determine whether the RGB crop center is inaccurate or the scan/camera registration is inconsistent for those points.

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

Across all views, the positive-depth vertex fraction was 1.0; the number projected into the source frame ranged from 868 to 5,000; frozen-crop vertex count ranged from 0 to 1,556; scan raster support ranged from 0 to 254,016 pixels. Where raster pixels existed, their RGB-mask overlap fraction ranged from 0 to 1. These wide ranges show that source-frame registration alone does not guarantee a usable face-crop target.

## W115 correction and interpretation

During this audit, a code review found that the first W115 evaluator version read manifest `[width, height]` as `[height, width]`. That version's result was invalid and has been overwritten. W115 was rerun on the same frozen inputs with corrected source dimensions; the corrected result is the one recorded in [`W115_REPORT.md`](W115_REPORT.md) and the current W115 JSON. The corrected mean joint-minus-independent RMSE is +0.0796 m (95% CI [+0.0431,+0.1165]), with joint worse on 8/9 identities. The corrected shuffled-anchor result is inconclusive (n=7; two anchor views lack raster support).

This does not repair or validate HSRD registration, does not justify replacing unsupported views, and is not the CGF 5,023-point metric. W116 is a support diagnostic only.

## Evidence

- Preregistered audit: [`W116_PROTOCOL.md`](W116_PROTOCOL.md).
- Per-view counts and hashes: [`agent2_w116_hsrd_registration_support_forensics_result.json`](../agent2_colab_explorer/agent2_w116_hsrd_registration_support_forensics_result.json).
- Corrected W115 values: [`agent2_w115_faceanything_hsrd9_eval_result.json`](../agent2_colab_explorer/agent2_w115_faceanything_hsrd9_eval_result.json).
- Colab job `20261229_004438_agent2_w116_hsrd_registration_support_forensics_retry1`, exit 0.
- Corrected W115 Colab job `20261229_004709_agent2_w115_faceanything_hsrd9_eval_retry2`, exit 0.
