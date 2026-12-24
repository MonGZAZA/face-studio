# Interval-aware Pan Shot cross-capture adaptation

## Question

Can one cohort-wide scalar, fitted on a prior Pan Shot capture set, adapt the
frozen 3DWF-on-UV ratio candidate to a separate Pan Shot capture set?

## Protocol

The base candidate is the frozen UVFaceFusion-native local alar warp from
`3DWF_UV_INPUT_PANSHOT_TRANSFER.md`. Its predictor and RealDenseFace
calibration were fixed before either Pan Shot cohort was scored.

For each transfer direction, I selected one multiplicative scalar using only
the source cohort. The objective minimized mean expected APE assuming each
annotated source ratio was uniformly distributed over its published interval.
I then applied the scalar to the other cohort and evaluated against its
reference midpoints and full intervals. Neither target cohort was used to fit
the scalar. Repeating this in the reverse direction measures whether the
adaptation is stable across these two capture groups.

## Results

| Calibration source → held-out cohort | Scalar | Candidate MAPE | Face Studio MAPE | Candidate minus Face Studio at midpoints |
|---|---:|---:|---:|---:|
| Final → fresh (n=6) | 1.387 | 12.37% | 13.91% | -1.54 pp; subject-bootstrap CI [-12.38, +9.17], exact sign-flip p=0.813 |
| Fresh → final (n=9) | 1.323 | 9.05% | 16.34% | -7.29 pp; CI [-12.81, -0.65], exact sign-flip p=0.063 |

The fresh-to-final midpoint result is promising: seven of nine subjects favor
the adapted candidate. But reference-interval sampling gives -2.06 points
with a 95% interval of [-9.07, +6.55], and every subject's comparison is
interval-dependent. A joint bootstrap over source and target subjects also
crosses zero ([-12.78, +1.88] pp), despite 95.2% of its replicates favoring
the candidate. Final-to-fresh transfer is inconclusive by both midpoint and
interval analyses.

Against UVFaceFusion, the adapted result improves the final cohort midpoint
estimate by 18.87 points (8/9 subjects) and the fresh cohort by 12.08 points
(5/6 subjects). Both interval-sampled uncertainty ranges cross zero. The
candidate's RMS vertex displacement from native UVFaceFusion was 0.0061 to
0.0072 inter-eye widths across the two tests; all exported meshes passed the
recorded topology checks. These are ratio-focused adjustments. Pan Shot has
no independent metric scan surface with which to verify the changed nasal
shape.

## Interpretation

The direction-dependent point estimates show that source-cohort calibration
can produce a useful transfer hypothesis, especially from fresh to final.
They do not establish a reliable accuracy improvement over Face Studio because
the source cohort is small, the target references are broad, and the reverse
transfer does not reproduce a clear win. This is a research-only adaptation
that requires a labeled prior phone cohort; it is not a zero-shot improvement
and has not been integrated into production.

A separate frozen-transfer check applied both Pan Shot scalars to the
3dMDLab scan cohort. They raised ratio MAPE to 45.59% and 38.82% versus
8.36% for the same unscaled candidate, while changing surface scores only
minimally. This shows that the Pan Shot scalar is capture-specific and does
not transfer to the available registered-scan cohort. See
[`PANSHOT_SCALAR_TRANSFER_3DMDLAB_SCAN_CHECK.md`](PANSHOT_SCALAR_TRANSFER_3DMDLAB_SCAN_CHECK.md).

## Reproduction

```powershell
python research/evaluate_3dwf_uv_ratio_interval_crosscapture_adaptation.py
```

Per-subject scores, joint source/target bootstrap output, topology checks, and
candidate meshes are in
`research-data/3dwf-uv-ratio-interval-crosscapture-adaptation.json` and
`research-data/3dwf-uv-ratio-interval-crosscapture-meshes/`.
