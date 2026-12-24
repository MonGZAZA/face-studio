# Frozen calibrated 3DWF ratio transfer to 3dMDLab

## Question

Does a 3DWF ratio predictor, calibrated only on RealDenseFace training scans,
transfer better to the 3dMDLab scan cohort when its estimate is blended with
native UVFaceFusion and applied through the existing local alar warp?

## Frozen protocol

The predictor was trained on 3DWF. The calibrator and blend weight came from
five-fold subject-disjoint out-of-fold predictions on the 232-subject
RealDenseFace-Ava256 training split. The selected calibrator was log-affine
(`slope=1.13381`, `intercept=-0.10743`) and the UV/3DWF log-space blend weight
was 0.35. The local warp support was also frozen from RealDenseFace training
(`sigma=0.04` eye widths). No 3dMDLab scan labels were used for fitting,
selection, or prediction.

For each 3dMDLab subject, the calibrated 3DWF ratio is blended with that
subject's native UVFaceFusion ratio, then the target is applied to the native
UVFaceFusion mesh. The output mesh is checked for degenerate triangles,
orientation flips, and extreme area changes. Surface scores use the existing
seven-point non-nasal alignment and the project-defined sampled Chamfer masks.

## Results

| Method | Ratio MAPE | Nose surface (% IWD) | Central-face surface (% IWD) |
|---|---:|---:|---:|
| Face Studio | 6.824% | 8.146 | 21.010 |
| Native UVFaceFusion | 9.202% | 7.476 | 18.018 |
| Uncalibrated 3DWF ratio + native UV warp | 7.920% | 7.478 | 18.019 |
| **RealDenseFace-calibrated 3DWF + native UV warp** | **7.145%** | **7.478** | **18.019** |

Against UVFaceFusion, candidate ratio error changed by -2.057 percentage
points, but only two of four subjects improved; the subject-bootstrap 95%
interval was [-5.241, +1.127] points and the exact sign-flip p-value was 0.50.
The calibration also did not reliably improve on the uncalibrated transfer:
the difference was -0.775 points (95% interval [-3.561, +1.772]).

Against Face Studio, candidate ratio error changed by +0.320 points (95%
interval [-3.427, +4.349], two of four subjects improved). Its surface error
was lower by 0.668 %IWD on the nose and 2.991 %IWD on the central face; all
four subjects favored the candidate on both surface measures. Those surface
differences compare distinct reconstruction methods and remain exploratory at
four independent people. The candidate's surface scores were effectively
unchanged from native UVFaceFusion. All four candidate meshes passed the
recorded topology and area checks.

## Interpretation

Training-only calibration lowered the external ratio point estimate relative
to uncalibrated 3DWF transfer while preserving the native UVFaceFusion surface
to measurement precision. This is a useful Pareto candidate for further
validation. It does **not** demonstrate better phone-photo accuracy or a
reliable ratio gain: the cohort contains only four independent people, the
ratio result is uncertain, and Face Studio's ratio point estimate is slightly
better. It is research-only and has not been integrated into production.

## Reproduction

```powershell
python research/evaluate_3dwf_realdense_calibrated_ratio_native_uv_3dmdlab.py
```

Machine-readable per-scan results and exported meshes are in
`research-data/3dwf-realdense-calibrated-native-uv-3dmdlab.json` and
`research-data/3dwf-realdense-calibrated-native-uv-3dmdlab-meshes/`.
