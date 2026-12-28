# W88 report: leakage-free image-quality ablation

## Execution and gates

W88 completed on the Colab Pro NVIDIA L4 (22.03 GiB) in 462.11 seconds; the Python result reports 430.295 seconds. It covered 232 RDF subjects with 10,000 paired-subject bootstrap resamples per contrast. All subjects used the same five distinct source photos across all four arms, and all 928 output meshes had zero retained triangle flips. The neutral representative baseline used scale closeness only; the injected stress-slot labels and reconstruction targets did not enter selection.

This is a synthetic fixed-photo replay. It does not establish real phone-video capture quality or justify a production change.

## Paired candidate-minus-neutral-baseline results

| Arm | Whole RMSE | Nose RMSE | 5,023-vertex scan RMS | refRatio APE | baryRef APE | tgtRatio |
|---|---:|---:|---:|---:|---:|---:|
| Sharpness only | +0.0626 mm [+0.0205, +0.1076] | +0.0717 mm [+0.0197, +0.1266] | +0.0700 mm [+0.0056, +0.1412] | +0.0739 pp [-0.2191, +0.3511] | +0.1221 pp [-0.1551, +0.3852] | +0.0012 ratio [-0.0019, +0.0042] |
| Eye openness only | +0.0581 mm [-0.0068, +0.1232] | +0.0718 mm [+0.0062, +0.1398] | +0.0493 mm [-0.0597, +0.1594] | -0.6711 pp [-0.9761, -0.3961] | -0.3575 pp [-0.6597, -0.0834] | -0.0060 ratio [-0.0092, -0.0029] |
| Combined | +0.0634 mm [+0.0127, +0.1133] | +0.0817 mm [+0.0247, +0.1402] | +0.0595 mm [-0.0216, +0.1425] | +0.0479 pp [-0.1808, +0.2791] | +0.1216 pp [-0.1083, +0.3407] | +0.0009 ratio [-0.0015, +0.0034] |

## Interpretation

Sharpness-only worsened whole, nose, and scan RMS with all three CIs above zero. Eye-openness-only significantly worsened nose RMSE; its whole and scan intervals crossed zero. It improved refRatio and baryRef APE (both CIs below zero) and reduced tgtRatio, while geometry did not improve. The combined score significantly worsened whole and nose RMSE; its scan interval crossed zero. None meets a geometry-wide promotion gate.

W88 supersedes the W85/W86 exploratory comparison for a label-blind baseline, but remains synthetic-only. The eye-openness ratio signal is a candidate for an independently locked validation only if suitable real five-view inputs are available; it is not a production win.

## Evidence

Collected result: [`../agent2_colab_explorer/agent2_w88_leakage_free_image_quality_ablation_result.json`](../agent2_colab_explorer/agent2_w88_leakage_free_image_quality_ablation_result.json). L4 job: `20261228_195136_agent2_w88_leakage_free_image_quality_ablation`.
