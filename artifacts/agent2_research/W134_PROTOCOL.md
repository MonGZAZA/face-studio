# W134 protocol: magnitude-matched random anchor-direction null

## Question

W133 found that the unguarded W125 anchor edit did not improve exact scan RMS, while the topology guard produced a small full-anchor advantage over guarded local. W134 tests whether the direction of the raw-minus-local anchor correction matters, by comparing it with fixed random directions that preserve each subject's four anchor displacement magnitudes before the same guard.

## Frozen arms

For each RDF-232 subject, construct the W125 full-anchor edit and ten null edits from the W77 local mesh. For each null seed `20261340` through `20261349`, replace each of the four raw-minus-local anchor vectors with an independently seeded isotropic random 3D direction of exactly the same Euclidean magnitude. All non-anchor input vertices remain local. Apply the same B0-relative local-Jacobian topology guard to local, full-anchor, and all ten null arms. No scan or target enters perturbation construction.

## Evaluation

Compute exact registered scan RMS for all arms. Report each null seed, their per-subject mean null RMS, paired subject-bootstrap CIs for full-anchor minus local, full-anchor minus mean null, and each null minus local. Report topology flips and guard displacement. Require zero retained flips for all guarded arms. This is a fixed null diagnostic; do not select a seed or promote an arm.

## Boundaries and execution

Use only RDF-232 development scans and cached fusions. RDF-11 and external cohorts remain unopened. Run exclusively on Colab Pro NVIDIA L4 through `research/colab_bridge.py`; no downloads or production changes.
