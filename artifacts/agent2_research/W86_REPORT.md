# W86 report: image-only score component ablation

## Protocol and execution

W86 compared sequence-aware selection with sharpness-only, eye-openness-only, and the combined image-only score, holding each subject's five source-photo IDs fixed. The L4 run completed with exit code 0 in 459.52 seconds. It covered 232 RDF subjects, used 10,000 paired-subject bootstrap resamples, and recorded zero triangle flips across 928 meshes. This is a synthetic fixed-photo replay, not evidence of real capture or production improvement.

## Paired candidate-minus-sequence-aware results

| Arm | Whole RMSE | Nose RMSE | 5,023-vertex scan RMS | refRatio APE | baryRef APE |
|---|---:|---:|---:|---:|---:|
| Sharpness only | +0.0610 mm ( [+0.0193, +0.1051] ) | +0.0554 mm ( [+0.0054, +0.1080] ) | +0.0661 mm ( [+0.0018, +0.1408] ) | +0.0076 pp ( [-0.2797, +0.2848] ) | +0.0926 pp ( [-0.1791, +0.3477] ) |
| Eye openness only | +0.0630 mm ( [-0.0006, +0.1273] ) | +0.0572 mm ( [-0.0082, +0.1262] ) | +0.0576 mm ( [-0.0506, +0.1682] ) | -0.7375 pp ( [-1.0433, -0.4575] ) | -0.3925 pp ( [-0.6899, -0.1202] ) |
| Combined | +0.0592 mm ( [+0.0126, +0.1069] ) | +0.0602 mm ( [+0.0051, +0.1167] ) | +0.0521 mm ( [-0.0291, +0.1327] ) | -0.0348 pp ( [-0.2578, +0.1796] ) | +0.0740 pp ( [-0.1500, +0.2834] ) |

## Interpretation

Sharpness-only significantly worsened whole, nose, and scan RMS; its scan CI was entirely above zero. The combined score also significantly worsened whole and nose RMSE, while its scan interval crossed zero. Eye-openness-only had inconclusive whole/nose/scan changes, but improved both ratio APE measures with CIs below zero. This component therefore has a useful ratio-calibration signal in this synthetic cohort, but it does not meet the geometry-wide promotion gate. No arm is promoted. Keep the result exploratory and require locked RDF-11 plus external validation before any production consideration.

## Evidence

Raw collected result: [`../agent2_colab_explorer/agent2_w86_image_only_score_component_ablation_result.json`](../agent2_colab_explorer/agent2_w86_image_only_score_component_ablation_result.json). L4 job: `20261228_193616_agent2_w86_image_only_score_component_ablation`.

## Retrospective baseline-validity audit

W87 code inspection found that the source-diverse baseline used known synthetic blur/eye-region stress-slot labels as representative-selection penalties. This is label leakage. The candidate-vs-baseline geometry deltas above are therefore exploratory only and do not estimate the effect against a neutral, information-matched selector. See [`W87_REPORT.md`](W87_REPORT.md); W88 reruns the comparison with a stress-label-blind baseline.
