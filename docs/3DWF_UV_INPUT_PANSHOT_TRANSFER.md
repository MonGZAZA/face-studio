# 3DWF ratio correction on UVFaceFusion input: Pan Shot transfer

## Purpose

I tested whether the scan-trained 3DWF ratio corrector could improve a phone
photo estimate when its input is UVFaceFusion's native mesh. This avoids
requiring saved Face Studio vertex arrays for the Pan Shot captures and keeps
the correction local to the alar region of the UV mesh.

## Frozen method and split

The 3DWF input-mesh predictor was trained on 3DWF only. Each UVFaceFusion mesh
was mapped to Face Studio's 468-point template using the fixed canonical
surface projection. A log-affine calibrator and a log-space blend weight were
then selected from five-fold subject-disjoint predictions on the 232
RealDenseFace training scans. The selected mapping had OOF ratio MAPE 4.86%
and blend alpha 0.95. A local UV topology width warp (`sigma=0.04` eye widths)
realized that target on the native UVFaceFusion mesh.

Pan Shot labels were not used for model fitting, calibration, or method
selection. The final and fresh cohorts are scored separately against the
midpoints and full intervals of their triangulated/annotated ratio references.

## Results

| Cohort | Subjects | Face Studio midpoint MAPE | UVFaceFusion midpoint MAPE | Candidate midpoint MAPE |
|---|---:|---:|---:|---:|
| Pan Shot final | 9 | 16.34% | 27.91% | 25.82% |
| Pan Shot fresh | 6 | 13.91% | 24.45% | 22.44% |

Against UVFaceFusion, the candidate reduced midpoint MAPE by 2.09 points on
Pan Shot final (subject-bootstrap 95% CI [-2.48, -1.69], 9/9 subjects lower)
and 2.01 points on Pan Shot fresh (CI [-2.63, -1.19], 6/6 lower). However,
reference-interval sampling gave -0.91 points (95% interval [-1.82, +0.44])
and -0.87 points ([-1.84, +0.74]) respectively. No subject was a guaranteed
win or loss over its full allowed reference interval; all 15 comparisons were
interval-dependent.

The candidate remained worse than Face Studio at the reference midpoints by
9.48 points on Pan Shot final (95% CI [+7.56, +11.28]) and 8.53 points on
Pan Shot fresh (CI [+4.58, +12.41]). Thus it improves the weaker UVFaceFusion
ratio estimate on these two cohorts but does not improve on the app baseline.
The outputs passed the recorded topology checks. Mean RMS mesh displacement
from native UVFaceFusion was only about 0.00045 inter-eye widths, so this is a
ratio-focused local adjustment rather than a broad mesh reconstruction gain.

## Decision

This is a frozen, cross-domain ratio transfer result with a consistent
midpoint gain over UVFaceFusion and no confirmed gain over Face Studio. The
Pan Shot ratio references are interval-valued and not independent metric
scans; interval-sensitive comparisons do not establish a reliable
improvement. The method remains research-only and is not integrated into
production.

## Reproduction

```powershell
python research/evaluate_3dwf_uv_input_ratio_transfer_panshot.py
```

Per-subject outputs, interval analyses, and candidate meshes are in
`research-data/3dwf-uv-input-ratio-panshot-transfer.json` and
`research-data/3dwf-uv-input-ratio-panshot-meshes/`.
