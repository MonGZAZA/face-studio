# W138 protocol: complete strict-gate sensitivity across guard thresholds

## Question

W137 found stable full-anchor improvements versus local at minimum-Jacobian thresholds 0.05, 0.10, and 0.20, but did not include raw and shuffled controls in its sensitivity table. W138 applies the entire frozen W125 strict gate at each of those same fixed thresholds.

## Frozen arms and settings

For every RDF-232 subject, evaluate raw, W77 local, W125 full-anchor, and the existing subject-shuffled null. Apply the same local-Jacobian topology guard with 12 steps at thresholds `{0.05,0.10,0.20}`. No other algorithm or setting changes. Threshold 0.10 is the original W125 condition. Report every threshold; no threshold selection.

## Evaluation and gate

At each threshold, report whole/nose RMSE, exact scan RMS, `refRatio` APE, `baryRef` APE, guard retention, and flips for all arms. Apply the original W125 gates to full-anchor versus raw/local/shuffled: scan gain over raw; scan noninferiority to local within +0.05 mm; whole/nose noninferiority to raw within +0.05 mm; no regression in either ratio APE versus raw; scan gain over shuffled; at least 90% support; zero flips. Use 10,000 paired subject-bootstrap resamples. The table is a sensitivity diagnostic only; even a pass does not authorize choosing a threshold or opening locked/external cohorts.

## Execution and boundaries

Run on Colab Pro NVIDIA L4 through `research/colab_bridge.py`, using cached RDF-232 fusions, support, geometry, and scan files. No downloads, production edits, or external validation.
