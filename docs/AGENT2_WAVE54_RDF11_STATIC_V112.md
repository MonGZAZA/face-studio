# Wave 54: Descriptive static RDF-11 v11.2 comparison

Job `20261228_051938_agent2_wave54_rdf11_static_v112` completed on NVIDIA L4. Both methods used the same five static RDF-11 images and landmarks and the same perspective-off base, with exact base parity (max absolute difference 0). The configured browser v11.2 entry point returned its model result for all 11 subjects, with zero baseline fallbacks. Both outputs received the same B0-relative topology guard: v11.2 had 10 pre-guard flips, correction had 11, and both had zero retained flips. No model fitting or threshold selection occurred in this experiment.

| Metric | Correction minus guarded v11.2 | 95% paired subject bootstrap CI |
| --- | ---: | --- |
| whole | -0.0997 | [-0.6178, 0.3727] |
| nose | -0.4549 | [-0.8841, -0.0244] |
| exactScanMm | -0.1771 | [-0.6789, 0.3266] |
| refRatioApe | -0.3026 | [-1.3875, 0.6901] |
| baryRefApe | 0.5261 | [-0.3266, 1.4753] |
| tgtRatio | -0.0027 | [-0.0145, 0.0075] |

Whole, nose, and exact scan errors are millimeters; `refRatioApe` and `baryRefApe` are absolute percentage error differences, and `tgtRatio` is a raw ratio difference. Ten thousand paired subject resamples per metric.

The nose interval was below zero; whole, exact scan, and all listed ratio intervals crossed zero. These 11 subjects are small and **not an independent blind holdout for the existing production v11.2 model**: `research/V11_2_FINAL_AUDIT_LOG.md` documents historical RDF-11 validation and selection in that model's development. This is descriptive static-photo behavior, not a synthetic sweep, new RDF-232 out-of-fold result, clinical validation, or real phone performance. No production promotion.

The full record is `artifacts/agent2_colab_explorer/agent2_wave54_rdf11_static_v112_result.json`; source `research/agent2_wave54_rdf11_static_v112_l4.py`. Per-subject meshes and audit were collected locally.
