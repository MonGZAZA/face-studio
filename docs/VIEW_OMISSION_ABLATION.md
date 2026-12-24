# Five-view reconstruction: single-view omission ablation

## Question

Does dropping one of the five capture views make the existing `fuseShape`
reconstruction more accurate for the alar-width / inner-eye-distance ratio?
This is a diagnostic ablation of the current fusion method, not a new trained
reconstruction model.

## Protocol

Replay the frozen five-view landmark inputs and compute the ratio from
`fuseShape` with all views, then with each view omitted in turn. Compare each
prediction with the existing Face Studio five-view photo-settings baseline.
The Pan Shot final (n=9) and fresh (n=6) captures are disjoint and are pooled
only for the combined n=15 summary. Four Multiface cohorts are separately
pooled (n=8); these capture identities are independent of Pan Shot. Bootstrap
intervals resample subjects. Pan Shot also has scan-reference intervals, so a
second sensitivity analysis samples within each subject's reference interval.
Multiface references have no corresponding uncertainty intervals.

No omission was selected using these results. The yaw labels below identify
the omitted capture slot, with offsets `[0, +22.5, -22.5, +45, -45]` degrees.
The all-five result is included as a replay check.

## Results

Delta is MAPE change in percentage points against the Face Studio baseline;
negative is better. `CI` is the subject-bootstrap 95% interval. For Pan Shot,
the final column is the 95% scan-reference-interval sensitivity interval for
the paired change.

| Omitted view | Pan Shot n=15 delta | Subject CI | Scan-ref CI | Multiface n=8 delta | Subject CI |
|---|---:|---:|---:|---:|---:|
| None (all five) | +0.063 | [-0.437, +0.569] | [-0.446, +0.432] | -1.797 | [-3.841, +0.481] |
| 0 (frontal) | -0.990 | [-1.460, -0.470] | [-0.806, +0.498] | -0.667 | [-3.515, +1.960] |
| 1 (+22.5°) | -0.080 | [-0.658, +0.526] | [-0.606, +0.507] | -2.261 | [-5.023, +0.725] |
| 2 (-22.5°) | +0.275 | [-0.460, +1.026] | [-0.574, +0.737] | -2.799 | [-5.558, +0.369] |
| 3 (+45°) | +1.039 | [+0.209, +1.777] | [-0.588, +1.058] | -1.741 | [-3.239, +0.066] |
| 4 (-45°) | +0.301 | [-0.222, +0.827] | [-0.442, +0.538] | -1.363 | [-2.866, +0.389] |

The pooled Pan Shot midpoint result favors omitting the frontal slot, but that
gain disappears within the scan-reference sensitivity interval. Cohort
behavior is inconsistent: in the fresh Pan Shot group (n=6), omitting the
frontal view changes MAPE by -0.352 pp, while omitting +45° changes it by
+1.490 pp. In final Pan Shot (n=9), those changes are -1.416 pp and +0.739 pp,
respectively. Multiface pooled midpoint MAPE improves for every omission, but
all subject intervals include zero and the four constituent cohorts disagree
on which slot helps. These results do not support a universal view-drop rule.

## Interpretation and next step

This ablation indicates that view quality and capture cohort can affect the
current ratio estimate. It does not establish that high-yaw views are always
harmful or that omission improves anatomical accuracy: the reference labels
are small-cohort estimates, the Multiface interval uncertainty is unavailable,
and the existing fusion output is a proxy geometry. Keep the production
five-view method unchanged. A useful follow-up is a predeclared, training-only
view reliability rule based on landmark confidence/visibility, tested against
all-five fusion on subject-disjoint phone captures with scan interval-aware
scoring. The rule must be frozen before evaluating held-out subjects.

## Reproduction

```powershell
$env:FACE_STUDIO_PAN_VIEW_OMISSION_EVAL = '1'
npm exec vitest run src/research/panShotViewOmission.run.test.ts
```

Machine-readable per-subject predictions and summaries are in
`research-data/view-omission-ablation.json`.
