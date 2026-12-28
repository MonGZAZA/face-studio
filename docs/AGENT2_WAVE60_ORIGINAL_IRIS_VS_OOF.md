# Wave 60: Original-view iris correction versus v11.2 architecture OOF

**Result: reject the correction as a replacement for the guarded v11.2-architecture OOF model on RDF-232.** Job `20261228_053827_agent2_wave60_original_iris_vs_oof` completed on Colab L4, using historical 478-point views, first-view weight 1.5, Thai profile prior, and the same exact perspective-off B0. The maximum B0 parity difference was 0.0. Compared iris eye-fallback correction to Wave55 guarded subject-disjoint v11.2-architecture fold predictions over 232 subjects. Both are referenced to the same B0; 10,000 paired subject bootstrap samples per metric.

| Metric | OOF v11.2 mean | Correction mean | Correction minus OOF | 95% CI |
| --- | ---: | ---: | ---: | --- |
| whole | 5.8354 | 9.7413 | 3.9059 | [3.7092, 4.1040] |
| nose | 2.1887 | 4.0951 | 1.9063 | [1.8037, 2.0082] |
| exactScanMm | 5.0572 | 9.9721 | 4.9149 | [4.7068, 5.1274] |
| refRatioApe | 9.8019 | 11.1322 | 1.3304 | [0.9074, 1.7657] |
| baryRefApe | 4.5173 | 5.1005 | 0.5833 | [0.1835, 0.9890] |
| tgtRatio | 1.1080 | 1.1280 | 0.0200 | [0.0159, 0.0242] |

Whole, nose, and exact-scan errors are in mm. `refRatioApe` and `baryRefApe` are absolute percentage errors; `tgtRatio` is a unitless raw ratio, so its positive difference is not itself an error conclusion. All five error metrics had intervals above zero, favoring the guarded OOF model. The correction had 80 pre-guard flips and zero retained; saved OOF outputs were independently rechecked at zero B0-relative flips.

The OOF models are reruns of the v11.2 architecture trained with subject-disjoint folds, not the actual deployed full-data binary. The input is original studio still photography rather than real phone video. Wave53's 3DWF result remains a distinct external cohort observation, but cannot override this negative RDF-232 result for promotion. The paired comparison did not train or tune on external evaluation subjects. Full result: `artifacts/agent2_colab_explorer/agent2_wave60_original_iris_vs_oof_result.json`; script: `research/agent2_wave60_original_iris_vs_oof_l4.py`.
