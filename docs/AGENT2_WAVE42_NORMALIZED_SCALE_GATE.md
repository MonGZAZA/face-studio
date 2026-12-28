# Wave 42: Image-diagonal-normalized scale feature

**Result:** the single-feature normalization did not repair external transfer. **Job:** `20261228_032734_agent2_wave42_normalized_scale_gate` (exit 0), Colab NVIDIA L4, 22.03 GB. The gate kept the same 68-feature Ridge form and replaced only `log(iodPixels)` with `log(iodPixels / hypot(imageWidth,imageHeight))`. Five subject-disjoint RDF-232 folds selected alpha 1.0; thresholds and scaler were fit on RDF subjects only. RDF-11 and 3DWF remained evaluation-only.

## Results

The normalized feature preserved RDF-232 OOF selection at 183/232 (78.9%) and essentially reproduced Wave 39: gate-vs-off whole/nose/exact-scan −2.871/−2.784/−2.145 mm, with all 10,000 paired subject-bootstrap CIs below zero. The gate-vs-always-on geometric deltas were −0.395 [−0.561,−0.250], −0.369 [−0.541,−0.220], and −0.287 [−0.406,−0.183] mm. Locked RDF-11 selected 5/11, with the same small-cohort direction as Wave 39.

External 3DWF still selected **0/92** subjects. Frozen predicted candidate-minus-off deltas averaged +10.493/+7.728/+6.811 mm for whole/nose/exact-scan. Gated surface score equaled B0; gate minus always-on remained +0.3550 pp IOD [ +0.3149, +0.3949 ], favoring always-on. Mean absolute standardized feature value fell only from 8.87 to 8.51; maximum remained 106.18, and all 92 subjects still had at least one feature beyond 3 standard deviations. The log-scale normalization alone is insufficient.

Ratio tradeoffs persist: RDF OOF `refRatioApe` worsened +0.207 pp [+0.010,+0.429], while `baryRefApe` remained inconclusive. Zero retained triangle flips. The external metric is auxiliary symmetric Chamfer/IOD, not exact registered-scan distance.

## Conclusion and next experiment

Reject the single-feature normalization as a transfer fix. Wave 43 will ablate scale and absolute mesh-displacement magnitude features while retaining only shape ratios and normalized depth/shape summaries, then repeat the same RDF OOF, locked RDF-11 and zero-shot 3DWF evaluation. This is a new RDF-only challenger; 3DWF will not tune or fit it.

Script: `research/agent2_wave42_normalized_scale_gate_l4.py`. Result: `artifacts/agent2_colab_explorer/agent2_wave42_normalized_scale_gate_result.json`.
