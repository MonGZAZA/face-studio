# W129 protocol: numerator-only post-fusion anchor transfer

## Question and hypothesis

W128's four leave-one-anchor-out arms all retained scan and `refRatio` gains versus raw, but none resolved `baryRef` uncertainty. Omitting denominator anchor 133 produced the largest `refRatio` improvement. W129 tests one fixed numerator-only transfer to determine whether copying vertices 129 and 358 while leaving denominator vertices 133 and 362 local retains the surface gain with a different ratio-error profile.

## Frozen intervention

For each RDF-232 subject, start from the W77 local fused mesh and copy raw-fusion 3D positions only at vertices `[129,358]`. Leave every other vertex, including `[133,362]`, at its W77 local value. Do not use scans or ratio targets to construct the arm, fit a strength, or select settings. Apply the same B0-relative local-Jacobian topology guard.

## Evaluation and gate

Compare with raw, W77 local, W125 full four-anchor transfer, and the existing subject-shuffled null. Report whole/nose RMSE, exact registered 5,023-triangle scan RMS, `refRatio` APE, `baryRef` APE, `tgtRatio`, support, guard retention, and flips. Use paired 10,000-resample subject-bootstrap CIs over all 232 RDF-232 subjects. Apply the unchanged W125 strict gate: scan gain over raw; scan noninferiority to local within +0.05 mm; whole/nose noninferiority to raw within +0.05 mm; no `refRatio` or `baryRef` APE regression versus raw; scan gain over shuffled null; at least 90% support; and zero retained flips. No post-result gate changes.

## Claim boundary and execution

One fixed development-only synthetic fixed-photo candidate. No model selection, RDF-11, external cohort, or production change. Run only on Colab Pro NVIDIA L4 through `research/colab_bridge.py`, reusing W124 fusion, W78 support, and existing geometry/scan caches.
