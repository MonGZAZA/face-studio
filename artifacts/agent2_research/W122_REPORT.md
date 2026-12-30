# W122 — RealityCapture Brown3 distortion audit

## Question and method

W122 checked whether the W115 evaluator's zero-distortion projection matched the lens model recorded in the 45 selected HSRD XMP sidecars. It verified frozen RGB, mask, and XMP hashes, parsed each sidecar's distortion model and six coefficients, and compared scan projections/raster supports with distortion disabled and with Brown3 applied. Model inference and RGB crops were unchanged.

## Results

All **45/45 views specify Brown3**. The first three coefficients are radial k1/k2/k3; all remaining coefficients are exactly zero. Brown3 changed the raster pixel count in **33/45 views**. The median raster-count difference was 23 pixels. Across common projected positive-depth vertices, the median of the per-view median displacements was **1.51 px**, while its 95th percentile was **847.15 px**. The large upper tail shows that the effect is strongly view-dependent. Zero-support count remained **10/45** under both models.

This exposed a scorer implementation issue: prior W115 scores used zero distortion and are superseded. W115 was rerun with Brown3 on the exact same frozen RGB inputs. Joint-minus-independent RMSE is now +0.07884 m (95% subject-bootstrap CI [+0.04292,+0.11584]); AbsRel difference is +0.03473 [+0.01894,+0.05119]. Joint remains worse on 8/9 identities. See [`W115_REPORT.md`](W115_REPORT.md).

W116 was also rerun with Brown3 and confirmed the same ten unsupported views and same per-identity view-support counts. W117–W121 have now all been rerun with Brown3. W117's nearest-mesh gap and bbox overlap changed; W118–W121 qualitative scan-box findings stayed similar. RGB-only detector counts and boxes did not depend on Brown3.

## Evidence and limits

- Prespecified audit: [`W122_PROTOCOL.md`](W122_PROTOCOL.md).
- Per-view model, coefficients, displacements and raster counts: [`agent2_w122_brown3_distortion_audit_result.json`](../agent2_colab_explorer/agent2_w122_brown3_distortion_audit_result.json).
- Corrected W115 evaluator output: [`agent2_w115_faceanything_hsrd9_eval_result.json`](../agent2_colab_explorer/agent2_w115_faceanything_hsrd9_eval_result.json).
- Corrected W116 support output: [`agent2_w116_hsrd_registration_support_forensics_result.json`](../agent2_colab_explorer/agent2_w116_hsrd_registration_support_forensics_result.json).
- Corrected W117–W121 projection diagnostics: [`W117_REPORT.md`](W117_REPORT.md), [`W118_REPORT.md`](W118_REPORT.md), [`W119_REPORT.md`](W119_REPORT.md), [`W120_REPORT.md`](W120_REPORT.md), and [`W121_REPORT.md`](W121_REPORT.md).

Brown3 is used only for evaluator-side scan projection. No model input, camera pose, crop, mask, or selected view changed. This audit is not CGF 5,023-point surface accuracy and does not validate HSRD registration as ground truth.
