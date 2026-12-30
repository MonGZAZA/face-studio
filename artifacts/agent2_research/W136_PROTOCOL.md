# W136 protocol: denominator anchors with half-strength one-ring correction

## Question and hypothesis

W135 found that full-anchor guard displacement is more scan-directed than magnitude-matched random controls at one-ring and remaining vertices, but less scan-directed at the anchors. W136 tests a fixed hybrid that preserves the denominator-anchor transfer from W130, leaves numerator anchors at W77 local positions, and applies half of the average raw-minus-local correction to the one-ring neighbors.

## Frozen intervention

For each RDF-232 subject, start from W77 local fused geometry. Copy raw fused positions only at `[133,362]`. For each non-anchor vertex sharing a triangle with one or more of `[129,358,133,362]`, add `0.5 × mean(raw-local delta)` over its adjacent anchors. Leave numerator anchors `[129,358]` local and all other vertices unchanged. Apply the existing B0-relative local-Jacobian topology guard. No scan/target enters construction; no strength sweep.

## Evaluation and gate

Compare with raw, W77 local, W130 denominator-only, W125 full-anchor, and shuffled null. Report whole/nose RMSE, exact registered 5,023-triangle scan RMS, both ratio APEs, `tgtRatio`, support, guard retention, and flips. Use paired 10,000-resample subject-bootstrap CIs over all 232 subjects. Apply the unchanged W125 strict gate: scan gain over raw, noninferiority to local within +0.05 mm, whole/nose noninferiority to raw within +0.05 mm, no regression in either ratio APE, scan gain over shuffled null, at least 90% support, and zero retained flips.

## Boundaries and execution

One fixed development-only candidate. RDF-11 and external cohorts remain unopened. Run on Colab Pro NVIDIA L4 through `research/colab_bridge.py`; no downloads or production changes.
