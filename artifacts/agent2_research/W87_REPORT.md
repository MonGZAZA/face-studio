# W87 report: synthetic stress audit and leakage finding

## Execution

The audit ran on the Colab Pro NVIDIA L4 using the frozen W86 per-subject selected-frame indices. It covered 232 subjects, three image-only arms, 10,000 paired-subject bootstrap resamples, and used no reconstruction targets or new model inference.

## Finding

This audit is **not a valid comparison of selector quality**. Inspection of W85/W86 `source_diverse_indices` showed that the baseline explicitly penalized time slots labeled as synthetic global blur (`5, 6, 17, 18, 26`) and eye-region blur (`10, 11, 24`). Thus the baseline was given the answer to the synthetic quality challenge. It selected zero global-blur frames and 19 eye-region-blur frames among 1,160 selected slots. The image-only arms selected more labeled blur slots (sharpness 46, eye-openness 304, combined 53 of 1,160), but these differences are confounded by the label-aware baseline and must not be interpreted as selector-performance estimates.

The result is useful as a forensic finding: W85/W86 baseline selection was not stress-label-blind, despite claims that the quality selector did not use injected labels. Their fixed source IDs and geometry outcomes remain exploratory; those comparisons do not support an image-only-versus-neutral-baseline claim. No arm is promoted.

## Corrective action

W88 reruns the four-arm geometry ablation with a neutral-scale baseline. Source representatives are chosen only by closeness of the known rescale factor to 1.0, and the five source photos are selected by yaw quantiles. Synthetic blur labels, target geometry, identity, and calibration are excluded from selection. See [`W88_PROTOCOL.md`](W88_PROTOCOL.md).

## Evidence

Raw W87 result: [`../agent2_colab_explorer/agent2_w87_selection_stress_audit_result.json`](../agent2_colab_explorer/agent2_w87_selection_stress_audit_result.json). W85/W86 source code: `scripts/agent2_research/agent2_w85_image_only_within_source_quality_selection.py` and `scripts/agent2_research/agent2_w86_image_only_score_component_ablation.py`.
