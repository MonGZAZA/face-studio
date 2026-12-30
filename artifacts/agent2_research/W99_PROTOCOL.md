# W99 protocol: photometric residual versus a mean-only correction

**Status: completed.** See [`W99_REPORT.md`](W99_REPORT.md) for the L4 result and interpretation.

## Question

Can a fold-training-set mean surface residual, with no RGB or SH9 input, reproduce the W3 scan-RMS gain? This tests whether a simple systematic correction explains W3 and W98 instead of subject-specific photometric information.

## Frozen procedure

- Use the same RDF-232 five-fold OOF raw v9 predictions, scan targets, exact W3 matched candidate, and W3 fold settings. Do not read RDF-11 or external cohorts.
- In each outer fold, compute `mean(target - raw)` over training identities only, broadcast it to held-out identities, and apply W3's frozen gamma=1, screened beta=0.05, 0.15 cm per-vertex cap, and zero-flip topology guard. Never average held-out residuals into the correction.
- Score raw, the saved W3 matched candidate, and this mean-only correction using whole-face RMSE, nose RMSE, exact prediction-to-5,023-triangle scan RMS, `refRatio` APE, and `baryRef` APE. Use 10,000 paired subject-bootstrap resamples (seed 20261299).

## Decision

If mean-only minus raw scan RMS has a 95% CI wholly below zero and matched minus mean-only includes zero, the evidence favors a cohort-level systematic residual over a demonstrated subject-specific photo-feature benefit. If matched beats mean-only with CI upper bound below zero, retain the hypothesis that matched photo features add signal. Zero retained flips are required for either interpretation. This remains RDF-232 OOF with a fold-retrained v9 baseline, so it cannot establish an improvement over current v11.2 or support promotion.

Run on Colab Pro NVIDIA L4 using an `agent2_` job. Collect only compact JSON. No images, training checkpoints, or external data are staged.
