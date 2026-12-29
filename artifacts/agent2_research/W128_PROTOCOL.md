# W128 protocol: leave-one-anchor-out transfer attribution

## Question

W125 direct transfer and W127 one-ring diffusion both improved scan RMS and `refRatio` APE versus raw, while neither cleared the strict `baryRef` non-regression gate. W127 also regressed against W125. W128 measures whether one of the four transferred 3D anchors dominates those metric changes.

## Frozen arms and intervention

Use the W124 RDF-232 five-view fusion cache. Starting from each W77 local mesh, construct four leave-one-out arms. Each arm copies raw fused positions at exactly three indices from `[129, 358, 133, 362]` and leaves the named fourth index at its W77 local position. Include local, raw, and the complete four-anchor W125 transfer as fixed references. Apply the same B0-relative local-Jacobian topology guard to every arm. Do not use scan or ratio targets in construction, fit weights, or select an anchor based on results.

## Evaluation

On all 232 RDF-232 subjects, report whole/nose RMSE, exact registered 5,023-triangle scan RMS, `refRatio` APE, `baryRef` APE, `tgtRatio`, guard displacement retention, and flips. Compare each leave-one-out arm with raw, local, and complete W125 transfer using paired 10,000-resample subject bootstrap CIs. Report all four arms as attribution diagnostics; no arm selection or promotion is authorized by this experiment. Require cache/subject-order integrity and zero retained flips for valid geometry reporting. RDF-11 and external cohorts stay unopened.

## Claim boundary and execution

Development-only synthetic fixed-photo evidence. Run exclusively on Colab Pro NVIDIA L4 through `research/colab_bridge.py`, reusing the staged fusion, support, geometry, and scan caches. No new data downloads or production changes.
