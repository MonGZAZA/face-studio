# W143 report: upweighting cross-view-distinct landmark observations

## Result

Completed on Colab Pro NVIDIA L4 in 99.83 seconds. The 232-subject RDF-232 run used 10,000 paired subject-bootstrap resamples and retained zero triangle flips across 696 guarded meshes. Fixed weights ranged from 0.5 to 2.0.

Distinct-weighted minus uniform raw fusion:

- Exact scan RMS: −0.1834 mm [95% CI −0.3192, −0.0524]
- Whole error: −0.1543 mm [−0.2373, −0.0747]
- Nose error: −0.2188 mm [−0.2915, −0.1461]
- `refRatio` APE: −0.2984 pp [−0.5916, −0.0157]
- `baryRef` APE: +0.1332 pp [−0.1270, +0.3747]

Distinct weighting did not significantly beat the permuted-weight null on scan RMS: −0.1220 mm [−0.2718, +0.0290]. The strict gate therefore failed on `baryRef` non-regression and null superiority, despite improvements over uniform in scan, whole, nose, and `refRatio`.

## Decision

Keep this as a development-only signal, not a promoted candidate. A narrowly scoped next test may combine the fixed distinct-view weights with W125's frozen four-anchor post-fusion transfer, with the same null, exact scan metric, strict ratios, bootstrap, and topology gate. No RDF-11 or external cohort has been opened.

## Evidence

- Protocol: `artifacts/agent2_research/W143_PROTOCOL.md`
- Result: `artifacts/agent2_colab_explorer/agent2_w143_upweight_crossview_distinct_views_result.json`
- Runner: `research/agent2_w143_upweight_crossview_distinct_views.py`
- Job: `20261229_040919_agent2_w143_upweight_crossview_distinct_views` (exit 0)
