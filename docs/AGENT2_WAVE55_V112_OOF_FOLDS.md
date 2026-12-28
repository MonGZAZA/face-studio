# Wave 55: Subject-disjoint v11.2 architecture rerun and topology audit

The original v11.2 development script generated RDF-232 OOF predictions in memory but saved only a full-data checkpoint. An isolated Agent 2 copy reran five subject-grouped folds on Colab L4, saving five research checkpoints and held-out meshes. Independent audit confirmed every one of 232 RDF subjects appears in exactly one held-out fold and no subject appears in that fold's RDF training group. These reruns reproduce the architecture/training approach; they are not the deployed full-data browser binary.

The model internally reported zero stage-relative flips, but independent comparison against each subject's cached B0 found **216 triangle flips across 80 subjects** (fold counts 41, 43, 60, 51, 21). Those unguarded meshes are not valid final outputs under the project rule. A B0-relative local Jacobian guard reduced retained flips to **zero**; average candidate displacement retention was 96.47%.

## Guarded OOF versus same cached original-view B0

| Metric | B0 mean | Guarded OOF mean | OOF minus B0 | Paired 95% CI |
| --- | ---: | ---: | ---: | --- |
| whole | 10.5461 | 5.8354 | -4.7107 | [-4.9071, -4.5148] |
| nose | 4.4130 | 2.1887 | -2.2243 | [-2.3608, -2.0895] |
| exactScanMm | 10.9709 | 5.0572 | -5.9137 | [-6.1167, -5.7107] |
| refRatioApe | 12.1210 | 9.8019 | -2.3191 | [-2.7712, -1.8533] |
| baryRefApe | 5.4573 | 4.5173 | -0.9401 | [-1.4084, -0.4750] |
| tgtRatio | 1.1422 | 1.1080 | -0.0342 | [-0.0381, -0.0303] |

Whole, nose, and exact-scan errors are millimeters. Reference ratio and barycentric reference entries are absolute percentage error; target ratio is unitless. Each CI uses 10,000 paired subject bootstrap resamples. The guarded OOF model improves over its B0 on all three geometric metrics and on both error ratios in this protocol. The native cached inputs are not the Wave24 synthetic sweep; **this is not yet a paired comparison of the perspective correction against v11.2** and is not a result for the deployed full-data binary.

Jobs: `20261228_052220_agent2_wave55_v112_fold_retrain`, `20261228_052708_agent2_wave55_fold_integrity`, and `20261228_052818_agent2_wave55_guarded_oof_metrics`. Full JSON results are in `artifacts/agent2_colab_explorer/`; five fold checkpoints, raw and guarded OOF meshes were collected under `agent2_wave55_v112_folds/` and remain local research artifacts.
