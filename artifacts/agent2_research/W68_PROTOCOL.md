# W68 — Synthetic geometry feature transfer to real RDF-232 residuals

## Gate

Run only if W67 improves both held-out synthetic map metrics over the training-identity mean baseline, the shuffled-label control does not reproduce that result, and the saved student remains under the 100,000-parameter cap.

## Hypothesis

Initializing the existing compact five-view residual student with the W67 shared RGB geometry encoder improves RDF-232 subject-disjoint OOF scan RMS over the identical randomly initialized student, without worsening whole/nose RMSE, ratio endpoints, or topology. The baseline must reproduce the prior DINO-distilled 64x64 student protocol and weights before comparing initialization.

## Protocol

- Five RGB views only at model input. Each RGB view is encoded independently with shared W67 weights; no calibration, synthetic identity, depth sensor, or camera ID reaches inference.
- Five-fold GroupKFold on RDF-232. For each outer fold, fit the correction head and any normalization only on outer-train subjects. Compare scratch and W67-initialized arms on identical folds, seeds, inputs, and training schedule. Include a shuffled W67 weight-layer control.
- Keep RDF-11 locked until OOF model and thresholds are frozen. Evaluate external cohorts zero-shot.
- Primary endpoint: 5,023-vertex continuous scan RMS; guardrails: 468-point whole and nose RMSE, `tipSlope`, `alarSlope`, `refRatio`, `baryRef`, and `tgtRatio` as available. Use 10,000 paired subject bootstrap resamples and exactly zero retained triangle flips.

## Stop and promotion rules

Stop on failed W67 gate, baseline parity or split mismatch, any retained flip, or failed whole/nose guardrail. Promotion requires the prespecified paired OOF scan-RMS CI to exclude zero in the improving direction, no unacceptable guardrail regression, and no comparable gain from the shuffled-weight control. Browser promotion additionally requires a measured package under 10 MB and under 95 ms; otherwise research-only.
