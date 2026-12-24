# Symmetric outer-view weight ablation

## Question and protocol

The earlier omission test treated each view as either fully present or absent.
This follow-up varies the information weight of the two ±45° view slots
together while keeping the existing frontal weight (1.5) and the ±22.5°
weights (1) fixed. The tested outer-view multipliers are 0, 0.25, 0.5, 0.75,
and 1. A multiplier of 1 is the current five-view setup; 0 drops both outer
views. Each subject is processed independently with the frozen `fuseShape`
implementation.

The score is the paired MAPE change against the existing Face Studio
five-view, photo-settings result. Negative is better. Subject-bootstrap
intervals resample participants. Pan Shot also has scan-reference intervals,
so results include an interval-sampling sensitivity range. Multiface reference
labels do not have available intervals. All five multipliers are reported;
none was selected as a production setting.

## Results

| Outer-view multiplier | Pan Shot n=15 delta | Subject CI | Scan-ref CI | Multiface n=8 delta | Subject CI |
|---:|---:|---:|---:|---:|---:|
| 0 | +1.033 | [+0.20, +1.77] | [-0.59, +1.06] | -1.322 | [-2.53, +0.09] |
| 0.25 | +0.693 | [+0.01, +1.34] | [-0.51, +0.79] | -1.436 | [-2.77, +0.15] |
| 0.5 | +0.425 | [-0.16, +0.98] | [-0.45, +0.60] | -1.571 | [-3.15, +0.27] |
| 0.75 | +0.227 | [-0.30, +0.75] | [-0.44, +0.48] | -1.693 | [-3.53, +0.42] |
| 1 (current) | +0.063 | [-0.42, +0.56] | [-0.43, +0.43] | -1.797 | [-3.87, +0.50] |

Pan Shot shows a monotonic trend in this grid: reducing both ±45° weights
increases MAPE relative to the current setting. The subject-bootstrap interval
for multiplier 0 and 0.25 excludes zero, while each Pan Shot scan-reference
sensitivity interval crosses zero. Multiface points in the opposite direction
on the midpoint score, but every subject interval crosses zero and this cohort
contains only eight subjects. The two cohorts therefore do not support a
reliable universal outer-view weight adjustment.

This result also argues against treating high-yaw capture as automatically
harmful based on the RTMPose proxy audit: the proxy alignment audit describes
landmark-detection difficulty, while this end-to-end ablation measures the
effect of those views on the actual ratio pipeline. They are distinct signals.

## Conclusion

Keep the current five-view weights. The evidence is cohort-dependent and
reference-sensitive. A future reliability model should use per-view evidence
such as landmark visibility and landmark uncertainty, then be selected only on
training subjects and evaluated on a new, held-out phone/scan cohort. Yaw alone
is not validated as a view-quality score.

## Reproduction

```powershell
$env:FACE_STUDIO_YAW_WEIGHT_EVAL = '1'
npm exec vitest run src/research/viewYawWeightAblation.run.test.ts
```

Per-subject predictions and all cohort summaries are in
`research-data/view-yaw-weight-ablation.json`.
